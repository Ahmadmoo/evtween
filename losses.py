import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def ig_logs(x, k):
    # inverse Gaussian with mean 1 and shape k (float64 for stability):
    # log pdf, log survival, and log survival of the stationary first wait (pixel state unknown at the window start)
    x, k = x.double().clamp(min=1e-6), k.double()
    s = (k / x).sqrt()
    la, lb = torch.special.log_ndtr(-s * (x - 1)), torch.special.log_ndtr(-s * (x + 1))
    q = -torch.expm1(2 * k + lb - la)
    logpdf = 0.5 * (k.log() - math.log(2 * math.pi) - 3 * x.log()) - k * (x - 1) ** 2 / (2 * x)
    logsf = la + q.clamp(min=1e-300).log()
    logsf_eq = la + (2 - (1 + x) * q).clamp(min=1e-300).log()
    return logpdf.float(), logsf.float(), logsf_eq.float()


MIX = 16  # how far back (in events) the likelihood looks for a pixel's last crossing (loss.mix)
XT_BINS = 64  # time bins of the x-t / y-t loss (the tau grid summed in groups)
PMSE_SLICES = 16  # loss.pmse: the gap cut into 16 time slices (4 x-t bins each)
EVENT_TERMS = ("nll", "xt", "emd_time", "emd_space", "look", "pmse")  # the event losses, on both paths


def path_grid(model, s, steps=128):
    # the raw path L on the tau grid and what the pixels see (the taut path in the tube): (B, steps + 1, H*W) each
    B = s["y0"].shape[0]
    taus = torch.linspace(0, 1, steps + 1, device=s["y0"].device)
    frame = lambda t: model.render(s, t.expand(B))[0][:, 0]
    grad = torch.is_grad_enabled()  # recompute renders in backward: memory stays flat as the grid gets finer
    Lr = torch.stack([checkpoint(frame, t, use_reentrant=False) if grad else frame(t) for t in taus], 1).flatten(2)
    return Lr, model.paths(Lr, s)


def residual_grid(model, s, Lr, dt):
    # residual events (ON, OFF) the model expects on each grid step, (B, 2, steps, H*W), from the raw path
    steps = Lr.shape[1] - 1
    return model.residual_rate(s, (Lr[:, 1:] - Lr[:, :-1]) * steps, dt) / steps


def _blur(v, ax, sig):
    # Gaussian blur of v (B, C, T, H, W) along axis ax (2: t, 3: y, 4: x), one sigma per sample (B,), zeros outside
    B, C = v.shape[:2]
    r = int(math.ceil(3 * float(sig.max())))
    if r == 0:
        return v
    x = torch.arange(-r, r + 1, device=v.device, dtype=v.dtype)
    k = torch.exp(-0.5 * (x / sig[:, None].clamp(min=1e-3)) ** 2)
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(C, 0)
    shape, pad = [B * C, 1, 1, 1, 1], [0, 0, 0]
    shape[ax], pad[ax - 2] = 2 * r + 1, r
    return F.conv3d(v.reshape(1, B * C, *v.shape[2:]), k.view(shape), padding=tuple(pad), groups=B * C).view_as(v)


def refractory(model, s):
    # v9.23: the sensor's refractory period (s) per sample (model.refractory, from sensor.refractory_period_s), or None
    R = getattr(model, "refractory", None)
    if not R or max(R) <= 0:
        return None
    return torch.tensor(R, device=s["y0"].device, dtype=torch.float32)[s["ds"]]


def dead(model, s, m, dt):
    # v9.23: the refractory period in the expected events. A pixel that fires is blind for R (any polarity), so of the events
    # it would make at rate r it keeps r / (1 + r R) (non-paralyzable dead time): normal rates barely change, bursts are cut
    # as the sampler cuts them. m: expected events per grid step, (B, 2 pol, steps, H*W); dt: gap length (s) per sample
    R = refractory(model, s)
    if R is None or dt is None:
        return m
    h = torch.as_tensor(dt, device=m.device, dtype=m.dtype).reshape(-1) / m.shape[2]  # s per grid step
    return m / (1 + m.sum(1, keepdim=True) * (R / h).view(-1, 1, 1, 1))


def counts(model, s, ev, Lg, Rg, dt=None):
    # the ON / OFF events the model expects (crossings of the taut path: rise / C_on, fall / C_off; slope and background
    # events Rg) and the real ones, per x-t bin and pixel: (B, 2, T, H, W) each. v9.23: with dt, through the sensor's
    # refractory period (dead), per grid step
    b, pix, tau, pol = ev
    B, _, H, W = s["y0"].shape
    steps = Lg.shape[1] - 1
    T = XT_BINS if steps % XT_BINS == 0 else steps
    C = model.sensor(s["ds"])[0]
    dL = Lg[:, 1:] - Lg[:, :-1]                                                   # (B, steps, H*W)
    m = torch.stack([F.relu(dL) / C[:, :1, None], F.relu(-dL) / C[:, 1:, None]], 1) + Rg   # (B, 2, steps, H*W)
    m = dead(model, s, m, dt).view(B, 2, T, steps // T, H * W).sum(3).view(B, 2, T, H, W)
    key = ((b * 2 + (pol < 0).long()) * T + (tau * T).long().clamp(0, T - 1)) * H * W + pix
    g = torch.zeros(B * 2 * T * H * W, device=m.device, dtype=m.dtype).index_add_(0, key, torch.ones_like(tau, dtype=m.dtype))
    return m, g.view_as(m)


def xt_loss(model, s, ev, dt, Lg, Rg, blur=(2.0, 2.0)):
    # x-t / y-t loss: the ON / OFF events the model expects against the real events (counts), both cut into x-t slices
    # (one per row, blurred in x and t) and y-t slices (one per column, blurred in y and t), compared slice by slice with
    # the generalized KL of counts (0 when equal). The blur (px, ms) compares the curves, not single events: which pixel
    # fires when inside a curve is the sensor's randomness
    def run(Lg, Rg):
        m, g = counts(model, s, ev, Lg, Rg, dt)
        B, _, T, H, W = m.shape
        st = blur[1] * 1e-3 / dt * T  # time blur in bins, per sample
        px = torch.full_like(st, float(blur[0]))
        mt, gt = _blur(m, 2, st), _blur(g, 2, st)
        out = 0
        for ax in (4, 3):  # x-t slices: blur along x; y-t slices: blur along y
            mb, gb = _blur(mt, ax, px), _blur(gt, ax, px)
            out = out + (mb - gb + torch.xlogy(gb, gb) - gb * mb.clamp(min=1e-12).log()).sum() / 2
        return out / (B * H * W)

    return checkpoint(run, Lg, Rg, use_reentrant=False) if torch.is_grad_enabled() else run(Lg, Rg)


def _w1(m, g, ax):
    # 1-d earth mover's distance along axis ax between the shapes of m and g (each scaled to mass 1), times the real mass.
    # m first gets a flat floor of 10% of the larger mass: its shape is defined where it predicts nothing, and predicting
    # fewer events than the real ones never lowers the loss
    M, G = m.sum(ax, keepdim=True), g.sum(ax, keepdim=True)
    m = m + 0.1 * torch.maximum(M, G) / m.shape[ax]
    d = (m / m.sum(ax, keepdim=True).clamp(min=1e-12) - g / G.clamp(min=1e-12)).cumsum(ax).abs().sum(ax, keepdim=True)
    return G * d


def shape_loss(model, s, ev, dt, Lg, Rg):
    # where the events are, not how many (the counts are the likelihood's and the x-t loss's job): the expected and the
    # real events, each scaled to mass 1, per real event. Returns (time, space, look):
    # - earth mover's distance, per polarity: time = along t per pixel (ms); space = along x (per row) and y (per column)
    #   of the whole gap's counts (px), which a timing error doesn't change. The likelihood pays to cover every place an
    #   event might be (a cloud); this pays for how far the events are off, so one sharp line in the middle costs less
    # - look (v9.1): the whole gap's ON and OFF images (one mass for both, so the ON share counts), blurred at 1, 2, 4 px,
    #   L1 apart (0..2 per sample). Where the model is unsure the L1 favours no events, so the images get clean edges and
    #   empty background; the blur makes a 1-2 px shift cheap
    def run(Lg, Rg):
        m, g = counts(model, s, ev, Lg, Rg, dt)
        ms = (dt * 1e3 / m.shape[2]).view(-1, 1, 1, 1, 1)  # ms per x-t bin
        M, G, n = m.sum(2, keepdim=True), g.sum(2, keepdim=True), g.sum().clamp(min=1)
        Mn = M / M.sum((1, 3, 4), keepdim=True).clamp(min=1e-12)  # one mass per sample for ON and OFF together
        Gn, ng = G / G.sum((1, 3, 4), keepdim=True).clamp(min=1e-12), G.sum((1, 2, 3, 4))
        look = 0
        for px in (1.0, 2.0, 4.0):
            sig = torch.full_like(dt, px)
            look = look + (_blur(_blur(Mn, 3, sig), 4, sig) - _blur(_blur(Gn, 3, sig), 4, sig)).abs().sum((1, 2, 3, 4)) / 3
        return torch.stack([(_w1(m, g, 2) * ms).sum() / n, (_w1(M, G, 3).sum() + _w1(M, G, 4).sum()) / n,
                            (look * ng).sum() / n])

    return tuple(checkpoint(run, Lg, Rg, use_reentrant=False) if torch.is_grad_enabled() else run(Lg, Rg))


def pmse_loss(model, s, ev, dt, Lg, Rg):
    # PMSE of a sampled event stream, as its expected value E[(N - G)^2] = (E[N] - G)^2 + Var[N], N and G the mean counts
    # of the 2 x 2 x 2 and 4 x 4 x 4 blocks (time slices x px) of each polarity. Crossings and slope events fire on
    # schedule (a count off by one at most: variance ~0); background events are Poisson (variance = mean count), so random
    # events cost more than scheduled ones. Relative to the mean square of the real blocks, mean of the two block sizes
    def run(Lg, Rg):
        m, g = counts(model, s, ev, Lg, Rg, dt)
        B, _, T, H, W = m.shape
        n = math.gcd(PMSE_SLICES, T)
        m, g = (x.view(B, 2, n, T // n, H, W).sum(3) for x in (m, g))
        v = (s["nu"] * dt.view(-1, 1, 1, 1) / n)[:, :, None].expand_as(m)  # background events per cell
        out = 0
        for k in (2, 4):
            M, G, V = (F.avg_pool3d(x, k) for x in (m, g, v))
            out = out + ((M - G) ** 2 + V / k ** 3).sum() / (G ** 2).sum().clamp(min=1e-6) / 2
        return out

    return checkpoint(run, Lg, Rg, use_reentrant=False) if torch.is_grad_enabled() else run(Lg, Rg)


def event_nll(model, s, ev, dt, steps=128, mix=MIX, grids=None):
    # point-process NLL of the real event times per pixel, same sensor model as physics.Simulator. Two kinds of events:
    # Crossings of the taut path in the frame-noise tube (model.paths): after every crossing the pixel draws thresholds
    # X_on*C_on, X_off*C_off with X ~ IG(1, k) and takes a reference ref = L; ON fires when the running max of (L - ref)/C_on
    # reaches X_on (OFF: running max of (ref - L)/C_off); the first wait of each pixel starts from the stationary state.
    # Residual events (model.residual_rate: kappa x the raw path's slope, plus the background nu) come on top at their own
    # rate and leave the pixel's state alone. Which events were crossings is unknown: a forward pass over each pixel's
    # events sums over it (the last crossing is among the `mix` events before, or there was none since the gap started).
    # Every pixel pays for the residual events it expects.
    # grids: (Lr, Lg, Rg) from path_grid and residual_grid (computed here if not given)
    b, pix, tau, pol = ev
    B, _, H, W = s["y0"].shape
    taus = torch.linspace(0, 1, steps + 1, device=tau.device)
    if grids is None:
        Lr, Lg = path_grid(model, s, steps)
        grids = Lr, Lg, residual_grid(model, s, Lr, dt)
    _, Lg, Rg = grids
    C, K = model.sensor(s["ds"])  # per sample (each dataset has its own sensor)
    Kp = K[:, None].expand(B, H * W)  # threshold spread per pixel
    c, k = C[b], Kp[b, pix][:, None]  # per event

    key = b * H * W + pix
    first = torch.ones_like(key, dtype=torch.bool)
    first[1:] = key[1:] != key[:-1]
    last = torch.ones_like(first)
    last[:-1] = key[1:] != key[:-1]
    seen = torch.zeros(B * H * W, dtype=torch.bool, device=key.device)
    seen[key] = True
    own = (pol < 0).long()[:, None]
    L0 = Lg[:, 0]  # pixels without events: no crossing over the whole path
    whole = (torch.stack([Lg.amax(1) - L0, L0 - Lg.amin(1)], 1) / C[:, :, None]).transpose(1, 2).reshape(-1, 2)
    still = ig_logs(whole, Kp.reshape(-1)[:, None])[2].sum(1)
    # candidates for the last crossing before each event: the q-th event before it (q <= rank), or none since the gap
    # started (always allowed, so every event sequence has an explanation)
    gs = torch.arange(len(tau), device=tau.device)
    gq = lambda x, q: x[(gs - q).clamp(min=0)]  # value at the q-th event before (same pixel when q <= rank)
    gstart = torch.where(first, gs, 0).cummax(0).values
    rank = gs - gstart
    mix = min(mix, int(rank.max()) if len(rank) else 0)  # no pixel has more events before: no further candidates
    cand = [gq(tau, q) for q in range(1, mix + 1)]
    order = torch.argsort(rank, stable=True)
    nrank = torch.bincount(rank)
    pos = torch.empty_like(order)
    pos[order] = gs - torch.repeat_interleave(nrank.cumsum(0) - nrank, nrank)
    groups, inv = torch.split(order, nrank.tolist()), torch.argsort(order)
    lidx = last.nonzero()[:, 0]

    def pixel_ll(Lg, Rg):
        # log-likelihood per pixel
        def at(t):
            j = (t * steps).clamp(0, steps - 1e-4)
            j0, w = j.long(), j - j.floor()
            return Lg[b, j0, pix] * (1 - w) + Lg[b, j0 + 1, pix] * w

        def reach(lo, hi, ref):  # running max / min of +-(L - ref)/C over the grid points strictly inside (lo, hi)
            with torch.no_grad():  # only to find where the max / min sits; the value is gathered with gradient
                row, inner = Lg[b, :, pix], (taus > lo[:, None]) & (taus < hi[:, None])
                imax = torch.where(inner, row, -math.inf).argmax(1)
                imin = torch.where(inner, row, math.inf).argmin(1)
                has = inner.any(1)
            top = torch.where(has, Lg[b, imax, pix], ref).maximum(ref)
            bot = torch.where(has, Lg[b, imin, pix], ref).minimum(ref)
            return torch.stack([top - ref, ref - bot], 1) / c

        j = (tau * steps).floor().clamp(0, steps - 1).long()  # grid step of each event
        Li, Di = at(tau), (Lg[b, j + 1, pix] - Lg[b, j, pix]) * steps * (tau < 1)

        def crossing(wake, first, before=None):
            # log density of a crossing at tau (own polarity) since the last crossing at `wake` (first: stationary start),
            # and the log survival of both thresholds up to tau (before: (top, bottom) of L since the wake, if known)
            Lp = at(wake)
            if before is None:
                before = reach(wake, tau, Lp)
            else:
                before = torch.stack([before[0].maximum(Lp) - Lp, Lp - before[1].minimum(Lp)], 1) / c
            now = torch.stack([Li - Lp, Lp - Li], 1) / c
            M = torch.maximum(before, now)
            # signal only at a new max (a wider gate biases c low when k is small)
            rate = torch.stack([F.relu(Di), F.relu(-Di)], 1) / c * torch.sigmoid((now - before) / 1e-3)
            logpdf, logsf, logsf_eq = ig_logs(M, k)
            log_h = torch.where(first[:, None], logsf - logsf_eq, logpdf - logsf)
            log_s = torch.where(first[:, None], logsf_eq, logsf)
            return (rate.clamp(min=1e-12).log() + log_h).gather(1, own)[:, 0], log_s.sum(1)

        tail = ig_logs(reach(tau, torch.full_like(tau, 1 + 0.5 / steps), Li), k)[1].sum(1)  # to the end of the path
        log_o = (Rg[b, own[:, 0], j, pix] * steps).log()  # residual events of this polarity per unit tau (no reset)
        O = log_o.double().cumsum(0)  # sums of residual events between two of a pixel's events: differences of this (float64)
        Ob = O - log_o
        signal, log_s = crossing(torch.zeros_like(tau), torch.ones_like(first))
        terms = [signal + log_s + (Ob - Ob[gstart]).float()]  # crossing here, none before it in the gap (residuals between)
        # top / bottom of L since candidate q: the stretches between consecutive events from it up to this one, found once
        # per event and combined (where they sit: no gradient)
        with torch.no_grad():
            row, tp = Lg[b, :, pix], gq(tau, 1)

            def stretch(lo):  # value and grid index of the top and bottom of L strictly inside (lo, tau)
                inside = (taus > lo[:, None]) & (taus < tau[:, None])
                hi_i = torch.where(inside, row, -math.inf).argmax(1)
                lo_i = torch.where(inside, row, math.inf).argmin(1)
                has = inside.any(1)
                return (torch.where(has, row.gather(1, hi_i[:, None])[:, 0], -math.inf), hi_i,
                        torch.where(has, row.gather(1, lo_i[:, None])[:, 0], math.inf), lo_i)

            full = stretch(tp)
            hv, hi_, lv, li_ = torch.full_like(tau, -math.inf), torch.zeros_like(gs), torch.full_like(tau, math.inf), torch.zeros_like(gs)
        no = torch.zeros_like(first)
        for q, wk in enumerate(cand, 1):
            with torch.no_grad():  # add the stretch ending at the (q-1)-th event before
                u = gq(full[0], q - 1) > hv
                hv, hi_ = torch.where(u, gq(full[0], q - 1), hv), torch.where(u, gq(full[1], q - 1), hi_)
                u = gq(full[2], q - 1) < lv
                lv, li_ = torch.where(u, gq(full[2], q - 1), lv), torch.where(u, gq(full[3], q - 1), li_)
            top = torch.where(torch.isfinite(hv), Lg[b, hi_, pix], -math.inf)
            bot = torch.where(torch.isfinite(lv), Lg[b, li_, pix], math.inf)
            signal, log_s = crossing(wk, no, (top, bot))
            terms.append(signal + log_s + (Ob - gq(O, q)).float())
        beta = []  # log p(events of the pixel up to this one, this one a crossing), by rank
        for r, idx in enumerate(groups):
            beta.append(torch.logsumexp(torch.stack([terms[0][idx]] + [terms[q][idx] + beta[r - q][pos[idx - q]]
                                                                         for q in range(1, min(mix, r) + 1)]), 0))
        beta = torch.cat(beta)[inv]
        fin = [torch.where(rank[lidx] >= q, beta[(lidx - q).clamp(min=0)] + (O[lidx] - O[(lidx - q).clamp(min=0)]).float()
                           + tail[(lidx - q).clamp(min=0)], -math.inf) for q in range(mix)]
        fin.append((O[lidx] - Ob[gstart[lidx]]).float() + still[key[lidx]])  # no crossing at all in the gap
        ll = torch.zeros(B * H * W, device=tau.device).index_add(0, key[lidx], torch.logsumexp(torch.stack(fin), 0))
        return torch.where(seen, ll, still)

    ll = checkpoint(pixel_ll, Lg, Rg, use_reentrant=False) if torch.is_grad_enabled() else pixel_ll(Lg, Rg)
    return -(ll.sum() - Rg.sum() + dead_windows(model, s, ev, dt, Rg)) / (B * H * W)


def dead_windows(model, s, ev, dt, Rg):
    # v9.23: the residual events (Poisson, both polarities) the pixels cannot fire in the refractory period after each of
    # their real events: they leave the expected-count term of the likelihood (exact for a Poisson process with a
    # non-paralyzable dead time). Each window ends at R, the pixel's next event or the end of the gap
    R = refractory(model, s)
    b, pix, tau, pol = ev
    if R is None or dt is None or len(tau) == 0:
        return Rg.new_zeros(())
    B, _, steps, P = Rg.shape
    cum = F.pad(Rg.sum(1).cumsum(1), (0, 0, 1, 0))                                # (B, steps + 1, P): residual events up to each grid point
    nxt = torch.ones_like(tau)
    same = (b[1:] == b[:-1]) & (pix[1:] == pix[:-1])
    nxt[:-1] = torch.where(same, tau[1:], nxt[:-1])
    w = (R / torch.as_tensor(dt, device=tau.device, dtype=tau.dtype).reshape(-1))[b]  # R in units of the gap
    end = torch.minimum(tau + w, nxt).clamp(max=1.0)

    def at(t):  # residual events from the gap start to t, linear inside a grid step
        j = (t * steps).clamp(0, steps - 1e-4)
        j0, f = j.long(), j - j.floor()
        return cum[b, j0, pix] * (1 - f) + cum[b, j0 + 1, pix] * f

    return (at(end) - at(tau)).clamp(min=0).sum()


def photo_loss(model, s, mid, mid_tau):
    if mid.shape[1] == 0:
        return mid.new_zeros(())
    err = [(model.render(s, mid_tau[:, j])[0] - torch.log(model.bright(mid[:, j], s["ds"], s["cfa"]) + model.eps)).abs().mean()
           for j in range(mid.shape[1])]
    return sum(err) / len(err)


def kl_loss(q, p, free, npx):
    # KL(note writer || guesser) of the note's Gaussians (mean and log spread per number), per pixel like the likelihood
    # (with nll at weight 1 together they are the ELBO). Free bits: a number's KL, as a batch mean, costs nothing below
    # `free` nats, so the note is not shut off early
    (mq, lq), (mp, lp) = q.chunk(2, 1), p.chunk(2, 1)
    kl = lp - lq + ((2 * lq).exp() + (mq - mp) ** 2) / (2 * (2 * lp).exp()) - 0.5
    return kl.mean(0).clamp(min=free).sum() / npx


def event_terms(model, s, ev, dt, w):
    # the event losses of one decoded path, each where its weight is set (the likelihood always)
    Lr, Lg = path_grid(model, s, w["grid"])
    Rg = residual_grid(model, s, Lr, dt)
    out = dict(nll=event_nll(model, s, ev, dt, w["grid"], w.get("mix", MIX), (Lr, Lg, Rg)))
    if w.get("xt", 0) > 0:
        out["xt"] = xt_loss(model, s, ev, dt, Lg, Rg, w.get("xt_blur", (2.0, 2.0)))
    if w.get("emd_time", 0) > 0 or w.get("emd_space", 0) > 0 or w.get("look", 0) > 0:
        out["emd_time"], out["emd_space"], out["look"] = shape_loss(model, s, ev, dt, Lg, Rg)
    if w.get("pmse", 0) > 0:
        out["pmse"] = pmse_loss(model, s, ev, dt, Lg, Rg)
    return out, (Lg, Rg)


def compute(model, batch, w, stage):
    # stage: train | interp | probe. train: one stage for every part. The decoder makes the note path (F + a draw of the
    # writer's note, from the real events) and the guess path (F + a draw of the guesser's note, frames only: what
    # generation does); the event losses score both (the guess path at loss.guess x, its look at full weight), the photo
    # loss the note path, the KL keeps the two notes close. interp: the note writer alone (the rest frozen), likelihood
    # + photo, for frame interpolation
    ev = (batch["ev_b"], batch["ev_pix"], batch["ev_tau"], batch["ev_pol"])
    if stage == "probe":
        target = torch.log1p(F.avg_pool2d(batch["voxel"], model.patch) * model.patch ** 2)
        loss = F.mse_loss(model.predict(batch["ctx"], batch["ctx_tau"], batch["dt"], head="counts"), target)
        return loss, dict(probe=loss)

    p = model.prepare(batch["i0"], batch["i1"], batch.get("ds"), batch.get("cfa"))
    if model.training and stage != "interp":  # interp: the noise table and the thresholds stay as trained
        if model.tube:
            model.measure_noise(p, batch["ev_b"], batch["ev_pix"])
        if model.measure_c:
            model.measure_thresholds(p, batch["ev_b"], batch["ev_pix"], batch["ev_pol"])
    f = model.predict(batch["ctx"], batch["ctx_tau"], batch["dt"])
    q = model.encode(p, batch["voxel"], f)
    s = model.decode(p, model.code(f, q))
    terms = event_terms(model, s, ev, batch["dt"], w if stage == "train" else dict(grid=w["grid"], mix=w.get("mix", MIX)))[0]
    if w.get("photo", 0) > 0:  # batches with hidden frames (skip > 0); 0 otherwise
        terms["photo"] = photo_loss(model, s, batch["mid"], batch["mid_tau"])
    if stage == "train":
        g = model.guess(f)
        terms["kl"] = kl_loss(q, g, w.get("kl_free", 0.0), p["H"] * p["W"])
        sg = model.decode(p, model.code(f, g))
        terms.update({k + "_guess": v for k, v in event_terms(model, sg, ev, batch["dt"], w)[0].items()})
    weight = dict(w, **{k + "_guess": w.get("guess", 0) * w.get(k, 0) for k in EVENT_TERMS})
    weight["look_guess"] = w.get("look", 0)  # v9.11: the output's whole-gap images at full weight, not x loss.guess
    if w.get("look_guess") is not None:  # v9.2: its own weight (loss.look_guess; v9.1's was loss.guess x loss.look = 0.1)
        weight["look_guess"] = w["look_guess"]
    return sum(weight[k] * v for k, v in terms.items()), terms


@torch.no_grad()
def diagnostics(model, batch, w):
    # the note path (writer, real events), the guess path (guesser, frames only: what generation does) and no note (F
    # alone): how much the note adds (nll_no_note - nll), how much of it the guesser can say (gap = nll_guess - nll) and
    # what it costs (kl, nats per pixel; kl_number: nats per note number). count, on: the expected events / the real ones
    # and the ON share (%) of each path (on_real: the real ON share). One fixed draw per validation
    ev = (batch["ev_b"], batch["ev_pix"], batch["ev_tau"], batch["ev_pol"])
    p = model.prepare(batch["i0"], batch["i1"], batch.get("ds"), batch.get("cfa"))
    f = model.predict(batch["ctx"], batch["ctx_tau"], batch["dt"])
    q, g = model.encode(p, batch["voxel"], f), model.guess(f)
    gen = torch.Generator(f.device).manual_seed(0)
    out = {}
    for name, m in (("", q), ("_guess", g)):
        s = model.decode(p, model.code(f, m, gen))
        terms, (Lg, Rg) = event_terms(model, s, ev, batch["dt"], w)
        out.update({k + name: v.item() for k, v in terms.items()})
        mc, gc = counts(model, s, ev, Lg, Rg, batch["dt"])
        out["count" + name] = (mc.sum() / gc.sum().clamp(min=1)).item()
        out["on" + name] = (100 * mc[:, 0].sum() / mc.sum().clamp(min=1e-12)).item()
        if not name:
            out["on_real"] = (100 * gc[:, 0].sum() / gc.sum().clamp(min=1)).item()
            dL, C = Lg[:, 1:] - Lg[:, :-1], model.sensor(s["ds"])[0]
            cross = (F.relu(dL).sum((1, 2)) / C[:, 0] + F.relu(-dL).sum((1, 2)) / C[:, 1]).sum()
            out["res_share"] = (Rg.sum() / (cross + Rg.sum())).item()  # share of the expected events: slope or background
            if batch["mid"].shape[1]:
                out["photo"] = photo_loss(model, s, batch["mid"], batch["mid_tau"]).item()
    no_note = torch.cat([f, f.new_zeros(f.shape[0], q.shape[1] // 2, *f.shape[-2:])], 1)
    out["nll_no_note"] = event_nll(model, model.decode(p, no_note), ev, batch["dt"], w["grid"], w.get("mix", MIX)).item()
    out["gap"] = out["nll_guess"] - out["nll"]
    out["kl"] = kl_loss(q, g, 0.0, p["H"] * p["W"]).item()
    out["kl_number"] = out["kl"] * p["H"] * p["W"] / q[0, :q.shape[1] // 2].numel()
    return out

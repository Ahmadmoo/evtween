import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

XT_BINS = 64  # time bins of the x-t / y-t loss (the tau grid summed in groups)
PMSE_SLICES = 16  # loss.pmse: the gap cut into 16 time slices (4 x-t bins each)
EVENT_TERMS = ("nll", "xt", "emd_time", "emd_space", "pmse")  # the event losses


def path_grid(model, s, steps=128):
    # the path L on the tau grid: (B, steps + 1, H*W)
    B = s["y0"].shape[0]
    taus = torch.linspace(0, 1, steps + 1, device=s["y0"].device)
    frame = lambda t: model.render(s, t.expand(B))[0][:, 0]
    grad = torch.is_grad_enabled()  # recompute renders in backward: memory stays flat as the grid gets finer
    return torch.stack([checkpoint(frame, t, use_reentrant=False) if grad else frame(t) for t in taus], 1).flatten(2)


def rate_grid(model, s, L, dt):
    # the events (ON, OFF) the model expects on each grid step, (B, 2, steps, H*W), from the path's slope (model.rate)
    steps = L.shape[1] - 1
    return model.rate(s, (L[:, 1:] - L[:, :-1]) * steps, dt) / steps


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


def counts(model, s, ev, Rg, dt=None):
    # the ON / OFF events the model expects (Rg, through the sensor's refractory period per grid step when dt is given) and
    # the real ones, per x-t bin and pixel: (B, 2, T, H, W) each
    b, pix, tau, pol = ev
    B, _, H, W = s["y0"].shape
    steps = Rg.shape[2]
    T = XT_BINS if steps % XT_BINS == 0 else steps
    m = dead(model, s, Rg, dt).view(B, 2, T, steps // T, H * W).sum(3).view(B, 2, T, H, W)
    key = ((b * 2 + (pol < 0).long()) * T + (tau * T).long().clamp(0, T - 1)) * H * W + pix
    g = torch.zeros(B * 2 * T * H * W, device=m.device, dtype=m.dtype).index_add_(0, key, torch.ones_like(tau, dtype=m.dtype))
    return m, g.view_as(m)


def xt_loss(model, s, ev, dt, Rg, blur=(2.0, 2.0)):
    # x-t / y-t loss: the ON / OFF events the model expects against the real events (counts), both cut into x-t slices
    # (one per row, blurred in x and t) and y-t slices (one per column, blurred in y and t), compared slice by slice with
    # the generalized KL of counts (0 when equal). The blur (px, ms) compares the curves, not single events: which pixel
    # fires when inside a curve is the sensor's randomness
    def run(Rg):
        m, g = counts(model, s, ev, Rg, dt)
        B, _, T, H, W = m.shape
        st = blur[1] * 1e-3 / dt * T  # time blur in bins, per sample
        px = torch.full_like(st, float(blur[0]))
        mt, gt = _blur(m, 2, st), _blur(g, 2, st)
        out = 0
        for ax in (4, 3):  # x-t slices: blur along x; y-t slices: blur along y
            mb, gb = _blur(mt, ax, px), _blur(gt, ax, px)
            out = out + (mb - gb + torch.xlogy(gb, gb) - gb * mb.clamp(min=1e-12).log()).sum() / 2
        return out / (B * H * W)

    return checkpoint(run, Rg, use_reentrant=False) if torch.is_grad_enabled() else run(Rg)


def _w1(m, g, ax):
    # 1-d earth mover's distance along axis ax between the shapes of m and g (each scaled to mass 1), times the real mass.
    # m first gets a flat floor of 10% of the larger mass: its shape is defined where it predicts nothing, and predicting
    # fewer events than the real ones never lowers the loss
    M, G = m.sum(ax, keepdim=True), g.sum(ax, keepdim=True)
    m = m + 0.1 * torch.maximum(M, G) / m.shape[ax]
    d = (m / m.sum(ax, keepdim=True).clamp(min=1e-12) - g / G.clamp(min=1e-12)).cumsum(ax).abs().sum(ax, keepdim=True)
    return G * d


def shape_loss(model, s, ev, dt, Rg):
    # where the events are, not how many (the counts are the likelihood's and the x-t loss's job): earth mover's distance
    # between the expected and the real events, each scaled to mass 1, per polarity and real event. Returns (time, space):
    # time = along t per pixel (ms); space = along x (per row) and y (per column) of the whole gap's counts (px), which a
    # timing error doesn't change. The likelihood pays to cover every place an event might be (a cloud); this pays for how
    # far the events are off, so one sharp line in the middle costs less
    def run(Rg):
        m, g = counts(model, s, ev, Rg, dt)
        ms = (dt * 1e3 / m.shape[2]).view(-1, 1, 1, 1, 1)  # ms per x-t bin
        M, G, n = m.sum(2, keepdim=True), g.sum(2, keepdim=True), g.sum().clamp(min=1)
        return torch.stack([(_w1(m, g, 2) * ms).sum() / n, (_w1(M, G, 3).sum() + _w1(M, G, 4).sum()) / n])

    return tuple(checkpoint(run, Rg, use_reentrant=False) if torch.is_grad_enabled() else run(Rg))


def pmse_loss(model, s, ev, dt, Rg):
    # PMSE of a sampled event stream, as its expected value E[(N - G)^2] = (E[N] - G)^2 + Var[N], N and G the mean counts
    # of the 2 x 2 x 2 and 4 x 4 x 4 blocks (time slices x px) of each polarity. Slope events fire on
    # schedule (a count off by one at most: variance ~0); background events are Poisson (variance = mean count), so random
    # events cost more than scheduled ones. Relative to the mean square of the real blocks, mean of the two block sizes
    def run(Rg):
        m, g = counts(model, s, ev, Rg, dt)
        B, _, T, H, W = m.shape
        n = math.gcd(PMSE_SLICES, T)
        m, g = (x.view(B, 2, n, T // n, H, W).sum(3) for x in (m, g))
        v = (s["nu"] * dt.view(-1, 1, 1, 1) / n)[:, :, None].expand_as(m)  # background events per cell
        out = 0
        for k in (2, 4):
            M, G, V = (F.avg_pool3d(x, k) for x in (m, g, v))
            out = out + ((M - G) ** 2 + V / k ** 3).sum() / (G ** 2).sum().clamp(min=1e-6) / 2
        return out

    return checkpoint(run, Rg, use_reentrant=False) if torch.is_grad_enabled() else run(Rg)


def event_nll(model, s, ev, dt, Rg):
    # Poisson point-process NLL of the real event times per pixel and polarity under the expected rate (Rg: model.rate on
    # the tau grid, constant inside a grid step): - the sum over the real events of log(rate at the event) + the events
    # each pixel expects, less those it cannot fire in the refractory period after its real events (dead_windows: exact
    # for a Poisson process with a non-paralyzable dead time). Per pixel. v9.3: the only event kind (no crossings)
    b, pix, tau, pol = ev
    B, _, steps, P = Rg.shape
    j = (tau * steps).long().clamp(0, steps - 1)
    ll = torch.log((Rg[b, (pol < 0).long(), j, pix] * steps).clamp(min=1e-12)).sum()  # rate per unit tau at each event
    return -(ll - Rg.sum() + dead_windows(model, s, ev, dt, Rg)) / (B * P)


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


def event_terms(model, s, ev, dt, w):
    # the event losses of one decoded path, each where its weight is set (the likelihood always)
    L = path_grid(model, s, w["grid"])
    Rg = rate_grid(model, s, L, dt)
    out = dict(nll=event_nll(model, s, ev, dt, Rg))
    if w.get("xt", 0) > 0:
        out["xt"] = xt_loss(model, s, ev, dt, Rg, w.get("xt_blur", (2.0, 2.0)))
    if w.get("emd_time", 0) > 0 or w.get("emd_space", 0) > 0:
        out["emd_time"], out["emd_space"] = shape_loss(model, s, ev, dt, Rg)
    if w.get("pmse", 0) > 0:
        out["pmse"] = pmse_loss(model, s, ev, dt, Rg)
    return out, Rg


def decoded(model, batch):
    # frames -> image side -> decoder: the path and event-rate state of each sample (no events used)
    p = model.prepare(batch["i0"], batch["i1"], batch.get("ds"), batch.get("cfa"))
    return p, model.decode(p, model.predict(batch["ctx"], batch["ctx_tau"], batch["dt"]))


def compute(model, batch, w):
    # v9.3: one path from the frames (no note); the event losses and the photo loss (batches with hidden frames) on it
    ev = (batch["ev_b"], batch["ev_pix"], batch["ev_tau"], batch["ev_pol"])
    p, s = decoded(model, batch)
    if model.training:  # the thresholds: running measurement from frame change vs real ON / OFF counts
        model.measure_thresholds(p, batch["ev_b"], batch["ev_pix"], batch["ev_pol"])
    terms = event_terms(model, s, ev, batch["dt"], w)[0]
    if w.get("photo", 0) > 0:  # 0 for batches without hidden frames (skip 0)
        terms["photo"] = photo_loss(model, s, batch["mid"], batch["mid_tau"])
    return sum(w[k] * v for k, v in terms.items()), terms


@torch.no_grad()
def diagnostics(model, batch, w):
    # validation: the loss terms and their weighted sum (loss, as in training), count = the expected events / the real ones,
    # count_err = mean |ln(expected / real)| over the samples with 100+ real events, on = the expected ON share (%), on_real
    ev = (batch["ev_b"], batch["ev_pix"], batch["ev_tau"], batch["ev_pol"])
    p, s = decoded(model, batch)
    terms, Rg = event_terms(model, s, ev, batch["dt"], w)
    if batch["mid"].shape[1]:
        terms["photo"] = photo_loss(model, s, batch["mid"], batch["mid_tau"])
    out = dict(loss=sum(w[k] * v for k, v in terms.items()).item(), **{k: v.item() for k, v in terms.items()})
    mc, gc = counts(model, s, ev, Rg, batch["dt"])
    m, g = mc.sum((1, 2, 3, 4)), gc.sum((1, 2, 3, 4))
    ok = g >= 100
    out["count"] = (m.sum() / g.sum().clamp(min=1)).item()
    out["count_err"] = (m[ok].clamp(min=1e-6) / g[ok]).log().abs().mean().item() if ok.any() else float("nan")
    out["on"] = (100 * mc[:, 0].sum() / mc.sum().clamp(min=1e-12)).item()
    out["on_real"] = (100 * gc[:, 0].sum() / gc.sum().clamp(min=1)).item()
    return out

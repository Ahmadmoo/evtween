import numpy as np
import torch
import yaml

GRID = 128  # the sampler's path grid: steps per gap, as the likelihood's (loss.grid)


def profile(model, ds=0):
    # the learned sensor of dataset ds in physical units (v2e names and meanings where v2e has the parameter):
    # sigma_thres: fixed per-pixel threshold spread in log units, as in v2e (not learned, v2e's default 0.03)
    # shot_noise_rate_hz: background events / px / s at z = 0 (model.nu); the decoder's per-pixel background is scaled by
    # this over model.nu (so 0 removes it)
    # refractory_period_s (v2e's name): after an event a pixel fires nothing for this long (the ones inside are dropped).
    # From the config (sensor.refractory_period_s); 0 = none
    C = model.sensor(torch.tensor([ds], device=model.log_c.device))[0]
    R = getattr(model, "refractory", None)
    return dict(pos_thres=C[0].item(), neg_thres=C[1].item(), sigma_thres=0.03, shot_noise_rate_hz=model.nu0,
                refractory_period_s=float(R[ds]) if R else 0.0)


def resolve(model, name="learned", overrides=None, ds=0):
    # learned | clean | profile YAML (any subset of keys), then overrides: a number, or "x1.5" = 1.5 x the profile value
    p = profile(model, ds)
    if name == "clean":  # like v2e --dvs_params clean: no threshold spread, no background
        p.update(sigma_thres=0.0, shot_noise_rate_hz=0.0)
    elif name != "learned":
        p.update(yaml.safe_load(open(name)))
    for k, v in (overrides or {}).items():
        assert k in p, f"unknown sensor parameter {k}; use one of {list(p)}"
        p[k] = p[k] * float(v[1:]) if isinstance(v, str) and v.startswith("x") else float(v)
    return p


class Simulator:
    # samples the event model the likelihood is trained on (losses.event_nll) with a sensor profile (default: the learned
    # one). v9.3: one kind of event, no crossings: per pixel and polarity the expected events of the path's rise and fall
    # (model.rate: kappa x slope / C, on the GRID-step path) add up, and the pixel fires each time the sum passes a whole
    # number (uniform start phase, kept between gaps), at the exact point inside the grid step: every pixel an edge passes
    # fires, on schedule. sigma_thres adds a fixed per-pixel threshold offset (sampler only). The background (nu, scaled by
    # the profile's shot_noise_rate_hz / model.nu) is a Poisson process. refractory_period_s > 0: a pixel is dead for that
    # long after each event it fires; events inside are dropped (non-paralyzable), across gaps. Output "s": 1 slope event,
    # 2 background. One sample (batch 1); the random numbers are drawn on the model's device
    def __init__(self, model, profile=None, seed=0):
        self.m, self.p, self.seed = model, profile or resolve(model), seed
        self.gen = self.w = self.C = None  # w: per pixel and polarity, the expected events counted since the last one
        self.R, self.alive = float(self.p.get("refractory_period_s", 0.0)), None  # alive: per pixel, last kept event time

    @torch.no_grad()
    def run(self, s, t0, t1):
        # all events of one frame interval [t0, t1] (seconds); the pixels' state carries over between calls
        m, p, dt, dev = self.m, self.p, t1 - t0, s["d"].device
        H, W = s["y0"].shape[-2:]
        if self.gen is None:
            self.gen = torch.Generator(dev).manual_seed(int(self.seed))
        L = torch.stack([m.render(s, torch.full((1,), i / GRID, device=dev))[0] for i in range(GRID + 1)], 1).flatten(2)
        if self.w is None:  # first gap: per-pixel thresholds and a uniform start phase per pixel and polarity
            c = torch.tensor([p["pos_thres"], p["neg_thres"]], device=dev).view(1, 2, 1, 1)
            self.C = (c + p["sigma_thres"] * torch.randn((1, 2, 1, H * W), generator=self.gen, device=dev)).clamp(min=0.01)
            self.w = torch.rand((1, 2, H * W), generator=self.gen, device=dev)
        r = m.rate(s, (L[:, 1:] - L[:, :-1]) * GRID, dt, 0.0, self.C) / GRID  # slope events per grid step (1, 2, GRID, H*W)
        cum = torch.cat([self.w[:, :, None], self.w[:, :, None] + r.cumsum(2)], 2)  # the running sum at the grid points
        n = cum.floor()
        k = (n[:, :, 1:] - n[:, :, :-1]).long()  # whole numbers passed inside each step
        self.w = cum[:, :, -1] - n[:, :, -1]
        _, pol, j, pix = k.nonzero(as_tuple=True)
        cnt = k[0, pol, j, pix]
        rep = lambda x: x.repeat_interleave(cnt)
        q = torch.arange(int(cnt.sum()), device=dev) - rep(cnt.cumsum(0) - cnt)  # 0, 1, .. inside each step
        v = rep(n[0, pol, j, pix]) + 1 + q  # the whole number passed
        frac = ((v - rep(cum[0, pol, j, pix])) / rep(r[0, pol, j, pix])).clamp(0, 1)
        tau, pol, pix, src = (rep(j).double() + frac.double()) / GRID, rep(pol), rep(pix), torch.ones_like(q)
        if p["shot_noise_rate_hz"] > 0:  # background: Poisson counts per pixel and polarity, uniform times
            lam = (s["nu"] * p["shot_noise_rate_hz"] / m.nu0 * dt).flatten(2)  # (1, 2, H*W) events in the gap
            nb = torch.poisson(lam, generator=self.gen).long()
            _, bp, bx = nb.nonzero(as_tuple=True)
            c2 = nb[0, bp, bx]
            bp, bx = bp.repeat_interleave(c2), bx.repeat_interleave(c2)
            tau = torch.cat([tau, torch.rand(len(bp), generator=self.gen, device=dev, dtype=torch.float64)])
            pol, pix, src = torch.cat([pol, bp]), torch.cat([pix, bx]), torch.cat([src, torch.full_like(bp, 2)])
        t = (t0 + dt * tau).cpu().numpy()
        o = np.argsort(t, kind="stable")
        pix, pol, src = pix.cpu().numpy()[o], pol.cpu().numpy()[o], src.cpu().numpy()[o]
        e = dict(t=t[o], x=(pix % W).astype(np.int16), y=(pix // W).astype(np.int16), p=(1 - 2 * pol).astype(np.int8),
                 s=src.astype(np.int8))
        return self.refractory(e, H, W)

    def refractory(self, e, H, W):
        # v9.2: drop the events that come less than R after the pixel's last kept event (e sorted by time; the pixels'
        # last kept times carry over between gaps). Per pixel in time order: the k-th events of all pixels at once
        if self.R <= 0 or len(e["t"]) == 0:
            return e
        if self.alive is None:
            self.alive = np.full(H * W, -np.inf)
        pix = e["y"].astype(np.int64) * W + e["x"].astype(np.int64)
        o = np.argsort(pix, kind="stable")  # by pixel, each pixel's events still in time order
        ps, ts = pix[o], e["t"][o].astype(np.float64)
        start = np.r_[True, ps[1:] != ps[:-1]]
        grp = np.cumsum(start) - 1
        first = np.flatnonzero(start)
        rank = np.arange(len(ps)) - first[grp]
        prev = self.alive[ps[first]].copy()
        keep = np.zeros(len(ps), bool)
        order = np.argsort(rank, kind="stable")
        bounds = np.searchsorted(rank[order], np.arange(rank.max() + 2))
        for k in range(rank.max() + 1):  # each pixel at most once per k
            i = order[bounds[k]:bounds[k + 1]]
            ok = ts[i] - prev[grp[i]] >= self.R
            keep[i[ok]] = True
            prev[grp[i[ok]]] = ts[i[ok]]
        self.alive[ps[first]] = prev
        k = np.zeros(len(o), bool)
        k[o] = keep
        return {q: v[k] for q, v in e.items()}

    def warm(self, s, t0, t1):
        # run a gap and drop its events (e.g. the gap before the one of interest): the pixels then start in a real state
        # (phase, last event) instead of the uniform guess
        self.run(s, t0, t1)

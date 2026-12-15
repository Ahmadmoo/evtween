import math
import time
import numpy as np
import torch
import yaml
from model import base_path, passage_r

GRID = 128  # base-path steps per gap at least; finer where the path is fast
TOL = 1e-9  # a level within TOL x C of the segment end counts as reached (exact boundaries survive float rounding)
KEYS = ("pos_thres", "neg_thres", "refractory_period_s", "background_on_hz", "background_off_hz")


def load_camera(path, overrides=()):
    # camera profile (camera.py): thresholds C_+, C_- (log units), refractory period (s), background rates (events per live
    # pixel-second, ON / OFF) and their sources; overrides "key=value"
    prof = yaml.safe_load(open(path))
    for kv in overrides:
        k, v = kv.split("=")
        assert k in KEYS, f"unknown camera parameter {k}; use one of {KEYS}"
        prof[k] = float(v)
    return prof


def render_path(model, s, cmin, max_steps, grid=GRID):
    # one gap's raw path from the frozen renderer on a uniform grid, (S + 1, H*W): S >= grid, finer where the path is fast
    # (per step at most half the smallest threshold for 99.9% of pixels, v9.23's rule), at most max(max_steps, grid)
    path = lambda n: base_path(model, s, torch.linspace(0, 1, n + 1).tolist())[0].flatten(1)
    L = path(grid)
    speed = (L[1:] - L[:-1]).abs().amax(0).quantile(0.999).item() * grid
    S = int(min(max(math.ceil(2 * speed / cmin), grid), max(max_steps, grid)))
    return path(S) if S > grid else L


class Camera:
    # fixed camera readout: exact threshold crossings of U = L + r with crossing-level resets, Poisson background candidates
    # (they never move the reference), then the non-paralyzable refractory filter on the merged stream (contrast first at
    # ties). A suppressed crossing still advances the reference. Pixel state carries across gaps; one Camera per sequence
    def __init__(self, prof, npix, seed=0, dev="cpu", chunk=1 << 17):
        self.C = (float(prof["pos_thres"]), float(prof["neg_thres"]))
        self.rho = float(prof["refractory_period_s"])
        self.nu = (float(prof.get("background_on_hz") or 0.0), float(prof.get("background_off_hz") or 0.0))
        self.R, self.last, self.chunk = None, np.full(npix, -np.inf), chunk
        self.gen = torch.Generator(dev).manual_seed(seed)
        self.clock = dict(crossings=0.0, sorting=0.0)  # s spent: crossings + background candidates; sorting + dead time

    def run(self, L, P, t0, t1, W):
        # L: base path (S + 1, N) on the uniform grid of [t0, t1] (s); P: passages (A, a, m, b), each (N, 2), or None (r = 0)
        # -> the gap's events: t (s, float64), x, y, p, s (0 contrast, 1 background)
        N, T, dev = L.shape[1], float(t1 - t0), L.device
        tic = time.perf_counter()
        if self.R is None:
            self.R = L[0].double().clone()  # U(0) once per sequence (r = 0 at the frames)
        parts = [self.cross(L[:, c:c + self.chunk], None if P is None else [q[c:c + self.chunk] for q in P], c)
                 for c in range(0, N, self.chunk)]
        ue, pix, pol = (torch.cat(v) for v in zip(*parts))
        t, src = t0 + ue * T, torch.zeros_like(pix)
        rate = sum(self.nu)
        if rate > 0:
            n = torch.poisson(torch.full((N,), rate * T, dtype=torch.float64, device=dev), generator=self.gen).long()
            bp = torch.repeat_interleave(torch.arange(N, device=dev), n)
            bt = t0 + torch.rand(len(bp), generator=self.gen, dtype=torch.float64, device=dev) * T
            bpol = torch.where(torch.rand(len(bp), generator=self.gen, device=dev) < self.nu[0] / rate, 1, -1)
            t, pix, pol, src = torch.cat([t, bt]), torch.cat([pix, bp]), torch.cat([pol, bpol]), torch.cat([src, torch.ones_like(bp)])
        t, pix, pol, src = (v.cpu().numpy() for v in (t, pix, pol, src))
        toc = time.perf_counter()
        o = np.argsort(t, kind="stable")
        e = dict(t=t[o], pix=pix[o], p=pol[o].astype(np.int8), s=src[o].astype(np.int8))
        e = self.refractory(e)
        self.clock["crossings"] += toc - tic
        self.clock["sorting"] += time.perf_counter() - toc
        return dict(t=e["t"], x=(e["pix"] % W).astype(np.int16), y=(e["pix"] // W).astype(np.int16), p=e["p"], s=e["s"])

    def cross(self, L, P, c0):
        # exact crossings of one pixel chunk: knots = the uniform grid merged with each pixel's six passage breakpoints (the
        # sum is linear between knots), then per segment the levels R + j C_+ (rising) or R - j C_- (falling) it reaches.
        # Knots run along dim 0 so each segment step reads contiguous rows
        S, n = L.shape[0] - 1, L.shape[1]
        U = L.double()
        u = torch.linspace(0, 1, S + 1, dtype=torch.float64, device=L.device)[:, None].expand(-1, n)
        if P is not None:
            A, a, m, b = (q.double() for q in P)
            u = torch.cat([u, a.T, m.T, b.T], 0).sort(0).values
            k = (u * S).floor().clamp(max=S - 1).long()
            w = u * S - k
            U = (U.gather(0, k) * (1 - w) + U.gather(0, k + 1) * w + passage_r(u.T, A, a, m, b).T).contiguous()
            u = u.contiguous()
        Cp, Cm = self.C
        R, segs = self.R[c0:c0 + n], []
        for j in range(U.shape[0] - 1):
            up = torch.floor((U[j + 1] - R) / Cp + TOL).clamp(min=0)
            dn = torch.floor((R - U[j + 1]) / Cm + TOL).clamp(min=0)
            hit = ((up + dn) > 0).nonzero()[:, 0]
            if len(hit):
                segs.append((hit, torch.full_like(hit, j), (up - dn)[hit], R[hit]))
            R = R + up * Cp - dn * Cm
        self.R[c0:c0 + n] = R
        if not segs:
            empty = torch.zeros(0, dtype=torch.long, device=L.device)
            return torch.zeros(0, dtype=torch.float64, device=L.device), empty, empty
        i, j, cnt, R0 = (torch.cat(v) for v in zip(*segs))
        num = cnt.abs().long()
        rep = torch.repeat_interleave(torch.arange(len(i), device=i.device), num)
        lvl = torch.arange(len(rep), device=i.device) - torch.repeat_interleave(num.cumsum(0) - num, num) + 1
        sgn = cnt.sign()[rep]
        H = R0[rep] + lvl * sgn * torch.tensor([Cm, Cp], dtype=torch.float64, device=i.device)[(sgn > 0).long()]
        ii, jj = i[rep], j[rep]
        Ua, Ub, ua, ub = U[jj, ii], U[jj + 1, ii], u[jj, ii], u[jj + 1, ii]
        ue = torch.minimum(ua + (ub - ua) * (H - Ua) / (Ub - Ua), ub)
        return ue, ii + c0, sgn.long()

    def refractory(self, e):
        # drop the candidates that come less than rho after the pixel's last accepted event (e sorted by time; the last
        # accepted times carry over between gaps). Per pixel in time order: the k-th candidates of all pixels at once
        if self.rho <= 0 or len(e["t"]) == 0:
            return e
        o = np.argsort(e["pix"], kind="stable")
        ps, ts = e["pix"][o], e["t"][o]
        start = np.r_[True, ps[1:] != ps[:-1]]
        grp = np.cumsum(start) - 1
        first = np.flatnonzero(start)
        rank = np.arange(len(ps)) - first[grp]
        prev = self.last[ps[first]].copy()
        keep = np.zeros(len(ps), bool)
        order = np.argsort(rank, kind="stable")
        bounds = np.searchsorted(rank[order], np.arange(rank.max() + 2))
        for k in range(rank.max() + 1):
            i = order[bounds[k]:bounds[k + 1]]
            ok = ts[i] - prev[grp[i]] >= self.rho
            keep[i[ok]] = True
            prev[grp[i[ok]]] = ts[i[ok]]
        self.last[ps[first]] = prev
        k = np.zeros(len(o), bool)
        k[o] = keep
        return {q: v[k] for q, v in e.items()}

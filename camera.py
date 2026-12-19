import glob
import os
import sys
import numpy as np
import torch
import yaml

EPS = 0.01           # L = log(Y + EPS), Y = linear light in 0..1
K = 32               # stored curve values per gap, at tau = k / (K + 1)
C_RANGE = (0.5, 2.0)  # |frame change| of the pixels that measure the thresholds


def log_light(img, gamma):
    # RGB in [0, 1], (..., 3, H, W) -> log brightness (..., H, W); PNG value ** gamma = linear light
    y = 0.299 * img[..., 0, :, :] + 0.587 * img[..., 1, :, :] + 0.114 * img[..., 2, :, :]
    return torch.log(y.clamp(0, 1) ** gamma + EPS)


def event_sum(pix, t, pol, cam, P, q, w0):
    # E at the times q for all P pixels, (len(q), P). Events sorted by (pixel, time). Each event moves E by one threshold,
    # spread as a straight line since the pixel's previous event (w0 if none); after a pixel's last event E stays flat
    step = np.where(pol > 0, cam["c_on"], -cam["c_off"])
    first = np.r_[True, pix[1:] != pix[:-1]]
    cum = np.cumsum(step)
    level = cum - (cum - step)[first][np.cumsum(first) - 1]
    t_prev = np.where(first, w0, np.r_[w0, t[:-1]])
    span, px = 2 * (max(t.max(), q.max()) - w0) + 1, np.arange(P)
    key = pix * span + (t - w0)

    def at(q):
        n = np.searchsorted(key, px * span + (q[:, None] - w0), side="right")
        nxt, last = np.minimum(n, len(t) - 1), np.maximum(n - 1, 0)
        ramp = (q[:, None] - t_prev[nxt]) / np.maximum(t[nxt] - t_prev[nxt], 1e-9)
        E = np.where((n > 0) & (pix[last] == px), level[last], 0.0)
        return np.where((n < len(t)) & (pix[nxt] == px), level[nxt] - step[nxt] * (1 - ramp), E)

    return np.concatenate([at(c) for c in np.array_split(q, len(q) * P // 2 ** 22 + 1)])


def target(L, T, pix, t, pol, cam, w0):
    # the curve of one gap minus the straight line I0 -> I1, at the K stored times: (K, P).
    # L (F, P): log brightness of every real frame of the gap (I0, hidden frames, I1) at the times T (F,); events from w0 on.
    # curve = straight lines through the frames + E - straight lines through E at the frame times: equal to every frame
    q = T[0] + (T[-1] - T[0]) * np.arange(1, K + 1) / (K + 1)
    f = np.clip(np.searchsorted(T, q, side="right") - 1, 0, len(T) - 2)
    w = ((q - T[f]) / (T[f + 1] - T[f]))[:, None]
    lines = lambda V: (1 - w) * V[f] + w * V[f + 1]
    r = lines(L) - L[0] - ((q - T[0]) / (T[-1] - T[0]))[:, None] * (L[-1] - L[0])
    if len(t):
        E = event_sum(pix, t, pol, cam, L.shape[1], np.r_[T, q], w0)
        r = r + E[len(T):] - lines(E[:len(T)])
    return r.astype(np.float32)


def knots(r, d):
    # stored values r (..., K, H, W) and frame change d = L1 - L0 (..., 1, H, W) -> the curve since I0 at K + 2 even times
    tau = torch.arange(K + 2, device=r.device).view(-1, 1, 1) / (K + 1)
    return tau * d + torch.nn.functional.pad(r, (0, 0, 0, 0, 1, 1))


class Camera:
    # fixed readout: a pixel fires when the curve moves one threshold away from its reference; after an event it is blind
    # for the dead time and takes the curve's value at wake-up as its new reference. The state carries over between gaps
    def __init__(self, c_on, c_off, dead=0.0):
        self.c_on, self.c_off, self.dead, self.ref = c_on, c_off, dead, None

    @torch.no_grad()
    def run(self, V, t0, t1):
        # V (S + 1, H, W): the curve at even times from t0 to t1 (s), straight in between -> events t, x, y, p
        if self.ref is None:
            self.ref, self.armed = V[0].clone(), torch.ones_like(V[0], dtype=torch.bool)
            self.wake = torch.full(V[0].shape, -1e30, dtype=torch.float64, device=V.device)
        h, out = (t1 - t0) / (len(V) - 1), []
        for i in range(len(V) - 1):
            ta, A, D, u = t0 + i * h, V[i], V[i + 1] - V[i], torch.zeros_like(V[0])
            for _ in range(256):
                arm = ~self.armed & (self.wake <= ta + h)
                u = torch.where(arm, torch.maximum(u, ((self.wake - ta) / h).clamp(0, 1).float()), u)
                self.ref = torch.where(arm, A + D * u, self.ref)
                self.armed |= arm
                x = (torch.where(D > 0, self.ref + self.c_on, self.ref - self.c_off) - A) / D
                fire = self.armed & (D != 0) & (x <= 1)
                if not fire.any():
                    break
                u = torch.where(fire, torch.maximum(x, u), u)
                self.wake = torch.where(fire, ta + h * u.double() + self.dead, self.wake)
                self.armed &= ~fire
                yy, xx = fire.nonzero(as_tuple=True)
                out.append((ta + h * u[fire].double(), xx, yy, torch.sign(D[fire])))
        if not out:
            return dict(t=np.zeros(0), x=np.zeros(0, np.int16), y=np.zeros(0, np.int16), p=np.zeros(0, np.int8))
        t, x, y, p = (torch.cat(v).cpu().numpy() for v in zip(*out))
        o = np.argsort(t, kind="stable")
        return dict(t=t[o], x=x[o].astype(np.int16), y=y[o].astype(np.int16), p=p[o].astype(np.int8))


def measure(root, gamma, pairs=200, gap=0.04, seed=0):
    # camera numbers of one dataset from its train split, none learned.
    # thresholds: over a gap the events of a pixel add up to its brightness change, c_on N_on - c_off N_off = L1 - L0;
    # the equation weighted by the rising and by the falling part of the change gives two equations for (c_on, c_off).
    # dead time: the 0.1% quantile of the same-pixel intervals
    from data import Sequence
    rng = np.random.default_rng(seed)
    seqs = [Sequence(os.path.dirname(p)) for p in sorted(glob.glob(os.path.join(root, "train", "**", "frame_ts.npy"), recursive=True))]
    zx, zd, gaps = np.zeros((2, 2)), np.zeros(2), []
    for _ in range(pairs):
        s = seqs[rng.integers(len(seqs))]
        i = int(rng.integers(len(s) - 1))
        j = min(max(int(np.searchsorted(s.ts, s.ts[i] + gap)), i + 1), len(s) - 1)
        L0, L1 = (log_light(s.frame(k), gamma).numpy() for k in (i, j))
        ev = s.events(s.ts[i], s.ts[j])
        pix = ev["y"].astype(np.int64) * L0.shape[1] + ev["x"]
        n = [np.bincount(pix[ev["p"] * sg > 0], minlength=L0.size) for sg in (1, -1)]
        d = (L1 - L0).ravel()
        m = (np.abs(d) >= C_RANGE[0]) & (np.abs(d) <= C_RANGE[1])
        z, x = np.stack([d.clip(min=0), (-d).clip(min=0)], 1)[m], np.stack([n[0], -n[1]], 1)[m]
        zx, zd = zx + z.T @ x, zd + z.T @ d[m]
        o = np.lexsort((ev["t"], pix))
        dt = np.diff(ev["t"][o])[np.diff(pix[o]) == 0]
        gaps.append(dt[dt > 0])
    c = np.linalg.solve(zx + 1e-6 * np.eye(2), zd)
    return dict(c_on=float(c[0]), c_off=float(c[1]), dead=float(np.quantile(np.concatenate(gaps), 0.001)))


if __name__ == "__main__":
    # python camera.py config.yaml -> <root>/camera.yaml for every dataset that has events
    for name, s in yaml.safe_load(open(sys.argv[1]))["data"]["sets"].items():
        if glob.glob(os.path.join(s["root"], "train", "**", "ev_t.npy"), recursive=True):
            cam = measure(s["root"], s["gamma"])
            yaml.safe_dump(cam, open(os.path.join(s["root"], "camera.yaml"), "w"))
            print(name, cam)

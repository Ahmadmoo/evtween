import glob
import os
import numpy as np
import torch
import yaml
from PIL import Image
from camera import log_light, target


class Sequence:
    # one recording: frames/*.png, frame_ts.npy (s), optional ev_t/x/y/p.npy sorted by time (none: video only)
    def __init__(self, root):
        self.files = sorted(glob.glob(os.path.join(root, "frames", "*.png")))
        self.ts = np.load(os.path.join(root, "frame_ts.npy")).astype(np.float64)
        has_ev = os.path.exists(os.path.join(root, "ev_t.npy"))
        self.ev = {k: np.load(os.path.join(root, f"ev_{k}.npy"), mmap_mode="r") for k in "txyp"} if has_ev else None

    def __len__(self):
        return len(self.files)

    def frame(self, i):
        img = np.asarray(Image.open(self.files[i]).convert("RGB"), dtype=np.float32) / 255
        return torch.from_numpy(img).permute(2, 0, 1)

    def events(self, t0, t1):
        a, b = np.searchsorted(self.ev["t"], [t0, t1])
        return {k: np.asarray(v[a:b]) for k, v in self.ev.items()}

    def clip(self, i, j):
        # the 8 input frames of the gap i -> j: 3 before I0, I0, I1, 3 after I1, at the gap's own stride (edge frames repeat)
        return [min(max(i + k * (j - i), 0), len(self) - 1) for k in (-3, -2, -1, 0, 1, 2, 3, 4)]


def curve(s, i, j, gamma, cam, y0, x0, h, w, full=None):
    # the formula curve of the gap i -> j of sequence s on a crop: stored values (K, h, w), log brightness of I0 and of I1.
    # Events from one gap length before I0 to one after I1, so a pixel's neighbouring events are seen; none: frames only
    full = full or {k: s.frame(k) for k in range(i, j + 1)}
    L = torch.stack([log_light(full[k][:, y0:y0 + h, x0:x0 + w], gamma) for k in range(i, j + 1)])
    T, dt = s.ts[i:j + 1], s.ts[j] - s.ts[i]
    pix = t = pol = np.zeros(0)
    if s.ev is not None:
        ev = s.events(T[0] - dt, T[-1] + dt)
        m = (ev["x"] >= x0) & (ev["x"] < x0 + w) & (ev["y"] >= y0) & (ev["y"] < y0 + h)
        pix = (ev["y"][m].astype(np.int64) - y0) * w + ev["x"][m] - x0
        o = np.lexsort((ev["t"][m], pix))
        pix, t, pol = pix[o], ev["t"][m][o], ev["p"][m][o]
    r = target(L.flatten(1).double().numpy(), T, pix, t, pol, cam, T[0] - dt)
    return torch.from_numpy(r).view(-1, h, w), L[0], L[-1]


class Clips(torch.utils.data.Dataset):
    # training samples from all datasets mixed: every item draws its own dataset, sequence, I0, gap and crop.
    # item: frames (8, 3, h, w), target (K, h, w) = the curve minus the straight line I0 -> I1, d = L1 - L0, dt (s)
    def __init__(self, D, split, seed=0, train=True):
        self.sets, self.crop, self.gap, self.seed, self.train = [], D["crop"], D["gap_ms"], seed, train
        for name, s in D["sets"].items():
            root = os.path.join(s["root"], split)
            root = root if os.path.isdir(root) or split != "val" else os.path.join(s["root"], "test")
            seqs = [Sequence(os.path.dirname(p)) for p in sorted(glob.glob(os.path.join(root, "**", "frame_ts.npy"), recursive=True))]
            cam = os.path.join(s["root"], "camera.yaml")
            if seqs:
                self.sets.append(dict(name=name, seqs=seqs, gamma=s["gamma"], weight=s.get("weight", 1.0),
                                      cam=yaml.safe_load(open(cam)) if seqs[0].ev is not None else None))
        self.p = np.array([s["weight"] for s in self.sets]) / sum(s["weight"] for s in self.sets)

    def __len__(self):
        return 2 ** 40 if self.train else 2 ** 12

    def __getitem__(self, n):
        rng = np.random.default_rng([self.seed, n])
        S = self.sets[rng.choice(len(self.sets), p=self.p)]
        while True:
            s = S["seqs"][rng.integers(len(S["seqs"]))]
            i = int(rng.integers(len(s) - 1))
            ms = (s.ts[i + 1:] - s.ts[i]) * 1e3
            ok = np.flatnonzero((ms >= self.gap[0]) & (ms <= self.gap[1]))
            if len(ok):
                return self.item(S, s, i, i + 1 + int(rng.choice(ok)), rng)

    def item(self, S, s, i, j, rng):
        full = {k: s.frame(k) for k in {*s.clip(i, j), *range(i, j + 1)}}
        H, W = full[i].shape[1:]
        h, w = min(self.crop, H // 8 * 8), min(self.crop, W // 8 * 8)
        box = [((H - h) // 2, (W - w) // 2)]
        if self.train:  # the most active of 4 random crops, 3 times in 4
            box = [(int(rng.integers(H - h + 1)), int(rng.integers(W - w + 1))) for _ in range(4 if rng.random() < 0.75 else 1)]
        act = (log_light(full[j], S["gamma"]) - log_light(full[i], S["gamma"])).abs()
        y0, x0 = max(box, key=lambda b: act[b[0]:b[0] + h, b[1]:b[1] + w].mean())
        r, L0, L1 = curve(s, i, j, S["gamma"], S["cam"], y0, x0, h, w, full)
        out = dict(frames=torch.stack([full[k][:, y0:y0 + h, x0:x0 + w] for k in s.clip(i, j)]), target=r, d=(L1 - L0)[None],
                   dt=torch.tensor(s.ts[j] - s.ts[i], dtype=torch.float32))
        if self.train and rng.random() < 0.5:  # mirror
            out = {k: v.flip(-1) if v.ndim else v for k, v in out.items()}
        if self.train and rng.random() < 0.5:  # play backwards: the same curve read from I1 to I0
            out = dict(frames=out["frames"].flip(0), target=out["target"].flip(0), d=-out["d"], dt=out["dt"])
        return out

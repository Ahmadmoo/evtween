import glob
import os
import numpy as np
import torch
import yaml
from PIL import Image

RGB = {"r": 0, "g": 1, "b": 2}


class Sequence:
    # one recording: frames/*.png, frame_ts.npy (s), optional ev_t/x/y/p.npy sorted by time,
    # optional bayer.txt: color filter of the event pixels (colors of the top-left 2x2 block in reading order, e.g. rggb)
    def __init__(self, root):
        self.root = root
        self.files = sorted(glob.glob(os.path.join(root, "frames", "*.png")))
        self.ts = np.load(os.path.join(root, "frame_ts.npy")).astype(np.float64)
        has_ev = os.path.exists(os.path.join(root, "ev_t.npy"))
        self.ev = {k: np.load(os.path.join(root, f"ev_{k}.npy"), mmap_mode="r") for k in "txyp"} if has_ev else None
        bayer = os.path.join(root, "bayer.txt")
        self.cfa = open(bayer).read().strip().lower() if os.path.exists(bayer) else None

    def __len__(self):
        return len(self.files)

    def frame(self, i):
        img = np.asarray(Image.open(self.files[i]).convert("RGB"), dtype=np.float32) / 255
        return torch.from_numpy(img).permute(2, 0, 1)

    def events(self, t0, t1):
        a, b = np.searchsorted(self.ev["t"], [t0, t1])
        return {k: np.asarray(v[a:b]) for k, v in self.ev.items()}


def cfa_block(pattern, y0, x0, w, flip):
    # color filter of the crop pixels with row / column parity (i, j): 0 r, 1 g, 2 b; all -1: no filter (pixels see all colors)
    if not pattern:
        return torch.full((2, 2), -1, dtype=torch.long)
    col = lambda j: (x0 + (w - 1 - j if flip else j)) % 2
    return torch.tensor([[RGB[pattern[(y0 + i) % 2 * 2 + col(j)]] for j in (0, 1)] for i in (0, 1)])


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, root, crop=256, skip=7, context=4, bins=16, min_events=2000, train=True, ds=0):
        roots = root if isinstance(root, list) else [root]  # one folder or a list, searched recursively
        self.seqs = [Sequence(os.path.dirname(p)) for r in roots
                     for p in sorted(glob.glob(os.path.join(r, "**", "frame_ts.npy"), recursive=True))]
        # skip: one value, or a range [lo, hi] (v8.2): training batches draw one per batch (JointBatches); a plain index
        # (validation) uses hi. The index fits the largest gap; a gap counts if its shortest version has events
        self.skips = (skip, skip) if isinstance(skip, int) else (int(skip[0]), int(skip[1]))
        lo, g = self.skips[0] + 1, self.skips[1] + 1
        cut = [np.searchsorted(s.ev["t"], s.ts) if s.ev is not None else None for s in self.seqs]  # events before each frame
        self.index = [(k, i) for k, s in enumerate(self.seqs) for i in range((context - 1) * g, len(s) - context * g)
                      if cut[k] is None or cut[k][i + lo] > cut[k][i]]  # gaps with no event at all are holes in the recording
        self.crop, self.skip, self.context, self.bins, self.min_events, self.train = crop, self.skips[1], context, bins, min_events, train
        self.ds = ds  # dataset id carried by every sample (joint training: position in data.sets)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, key):
        # keyframes I0, I1, the hidden frames between them, the real events of the gap (time-binned for the teacher,
        # exact list for the likelihood), and context frames at the gap's own stride: the student sees exactly
        # the frames a video at this frame rate would give. key: sample, or (sample, skip)
        n, skip = key if isinstance(key, tuple) else (key, self.skip)
        k, i = self.index[n]
        s, j, c, g = self.seqs[k], i + skip + 1, self.context, skip + 1
        t0, t1 = s.ts[i], s.ts[j]
        ev = s.events(t0, t1)
        ctx = [i - q * g for q in reversed(range(c))] + [j + q * g for q in range(c)]
        full = {q: s.frame(q) for q in {*ctx, *range(i, j + 1)}}
        H, W = full[i].shape[1:]
        h, w = min(self.crop, H), min(self.crop, W)

        retry = self.train and bool(torch.rand(()) >= 0.25)  # v9: 1 in 4 training crops is plain random, quiet ones too
        for _ in range(10):
            if self.train:
                y0, x0 = int(torch.randint(H - h + 1, ())), int(torch.randint(W - w + 1, ()))
            else:
                y0, x0 = (H - h) // 2, (W - w) // 2
            m = (ev["x"] >= x0) & (ev["x"] < x0 + w) & (ev["y"] >= y0) & (ev["y"] < y0 + h)
            if m.sum() >= self.min_events or not retry:
                break

        flip = self.train and bool(torch.rand(()) < 0.5)
        x = ev["x"][m].astype(np.int64) - x0
        x = w - 1 - x if flip else x
        pix = (ev["y"][m].astype(np.int64) - y0) * w + x
        tau = ((ev["t"][m] - t0) / (t1 - t0)).astype(np.float32)
        pol = ev["p"][m].astype(np.int8)
        o = np.lexsort((tau, pix))
        pix, tau, pol = pix[o], tau[o], pol[o]
        cell = ((pol < 0) * self.bins + np.minimum((tau * self.bins).astype(np.int64), self.bins - 1)) * h * w + pix
        voxel = np.bincount(cell, minlength=2 * self.bins * h * w).reshape(2 * self.bins, h, w).astype(np.float32)

        cut = lambda q: full[q][:, y0:y0 + h, x0:x0 + w].flip(-1) if flip else full[q][:, y0:y0 + h, x0:x0 + w]
        return dict(i0=cut(i), i1=cut(j),
                    mid=torch.stack([cut(q) for q in range(i + 1, j)]) if skip else torch.zeros(0, 3, h, w),
                    mid_tau=torch.from_numpy((s.ts[i + 1:j] - t0) / (t1 - t0)).float(),
                    ctx=torch.stack([cut(q) for q in ctx]), ctx_tau=torch.from_numpy((s.ts[ctx] - t0) / (t1 - t0)).float(),
                    dt=torch.tensor(t1 - t0, dtype=torch.float32), voxel=torch.from_numpy(voxel),
                    ds=torch.tensor(self.ds), cfa=cfa_block(s.cfa, y0, x0, w, flip),
                    where=torch.tensor([k, i, y0, x0, flip]),  # sequence, I0 frame, crop corner, flip: to find a sample again
                    ev_pix=torch.from_numpy(pix), ev_tau=torch.from_numpy(tau), ev_pol=torch.from_numpy(pol))


def datasets(D, split, train):
    # one PairDataset per entry of data.sets (name: root holding train/ val/ test/, skip, weight); "val" falls back to "test".
    # the dataset id is the position in data.sets, also for entries set to null (left out, ids of the others unchanged)
    out = {}
    for d, (name, s) in enumerate(D["sets"].items()):
        if not s:
            continue
        root = os.path.join(s["root"], split)
        root = os.path.join(s["root"], "test") if split == "val" and not os.path.isdir(root) else root
        out[name] = PairDataset(root, D["crop"], s["skip"], D["context"], D["bins"], D["min_events"] if train else 0, train, d)
    return out


class JointDataset(torch.utils.data.Dataset):
    # several PairDatasets; an item is a (dataset, sample) pair chosen by JointBatches
    def __init__(self, sets):
        self.sets = sets

    def __len__(self):
        return sum(map(len, self.sets))

    def __getitem__(self, key):
        return self.sets[key[0]][key[1] if len(key) == 2 else tuple(key[1:])]


class AtSkip(torch.utils.data.Dataset):
    # a PairDataset at one fixed skip (validation at both ends of a skip range)
    def __init__(self, ds, skip):
        self.ds, self.skip = ds, skip

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, n):
        return self.ds[(n, self.skip)]


class JointBatches(torch.utils.data.Sampler):
    # endless batches, each from one dataset and one skip (same number of hidden frames); dataset d with probability
    # ~ weight[d]; skips: (lo, hi) per dataset, the batch's skip drawn evenly from lo..hi (v8.2)
    def __init__(self, sizes, weights, batch, seed=0, skips=None):
        w = np.array([wt if n > 0 else 0.0 for wt, n in zip(weights, sizes)], dtype=np.float64)
        self.sizes, self.batch, self.seed, self.p, self.skips = sizes, batch, seed, w / w.sum(), skips

    def __iter__(self):
        g = np.random.default_rng(self.seed)
        while True:
            d = int(g.choice(len(self.p), p=self.p))
            n = g.choice(self.sizes[d], self.batch, replace=self.sizes[d] < self.batch)
            if self.skips is None:
                yield [(d, int(q)) for q in n]
            else:
                k = int(g.integers(self.skips[d][0], self.skips[d][1] + 1))
                yield [(d, int(q), k) for q in n]


def collate(items):
    # stack fixed-size fields; concatenate the variable-length event lists with a batch index
    ev = ("ev_pix", "ev_tau", "ev_pol")
    out = {k: torch.stack([it[k] for it in items]) for k in items[0] if k not in ev}
    for k in ev:
        out[k] = torch.cat([it[k] for it in items])
    out["ev_b"] = torch.cat([torch.full((len(it["ev_tau"]),), b, dtype=torch.long) for b, it in enumerate(items)])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# v10: clips of one warm-up gap and four scored gaps

FOCUS = (0.05, 0.07, 3.0)  # training gaps of 50-70 ms (median frame interval x stride) are drawn 3x as often


class ClipDataset(torch.utils.data.Dataset):
    # contiguous clips of `gaps` frame gaps at one stride (skip + 1 frames): the strided frames from context - 1 strides
    # before the first gap to context - 1 after the last (each gap's context at its own stride), their times (s, from the
    # clip's first frame), the clip's events in the crop with their gap and time in it (sorted by pixel, gap, time), and for
    # validation the hidden frames of each gap. Same crop, flip and camera for the whole clip. key: (sample, skip)
    def __init__(self, root, crop=256, skip=0, context=4, gaps=5, min_events=1500, train=True, ds=0):
        roots = root if isinstance(root, list) else [root]
        self.seqs = [Sequence(os.path.dirname(p)) for r in roots
                     for p in sorted(glob.glob(os.path.join(r, "**", "frame_ts.npy"), recursive=True))]
        self.skips = (skip, skip) if isinstance(skip, int) else (int(skip[0]), int(skip[1]))
        g, lo = self.skips[1] + 1, self.skips[0] + 1
        cut = [np.searchsorted(s.ev["t"], s.ts) for s in self.seqs]
        self.index = [(k, i) for k, s in enumerate(self.seqs) for i in range((context - 1) * g, len(s) - (gaps + context - 1) * g)
                      if cut[k][i + gaps * lo] > cut[k][i]]
        self.dur = float(np.median(np.concatenate([np.diff(s.ts) for s in self.seqs]))) if self.seqs else 0.0
        self.crop, self.context, self.gaps, self.min_events, self.train, self.ds = crop, context, gaps, min_events, train, ds

    def __len__(self):
        return len(self.index)

    def __getitem__(self, key):
        n, skip = key if isinstance(key, tuple) else (key, self.skips[1])
        k, i = self.index[n]
        s, g, c, G = self.seqs[k], skip + 1, self.context, self.gaps
        strip = [i + q * g for q in range(1 - c, G + c)]
        ta = s.ts[[i + q * g for q in range(G + 1)]]
        ev = s.events(ta[0], ta[-1])
        full = {q: s.frame(q) for q in strip}
        H, W = full[i].shape[1:]
        h, w = min(self.crop, H), min(self.crop, W)
        retry = self.train and bool(torch.rand(()) >= 0.25)
        for _ in range(10):
            if self.train:
                y0, x0 = int(torch.randint(H - h + 1, ())), int(torch.randint(W - w + 1, ()))
            else:
                y0, x0 = (H - h) // 2, (W - w) // 2
            m = (ev["x"] >= x0) & (ev["x"] < x0 + w) & (ev["y"] >= y0) & (ev["y"] < y0 + h)
            if m.sum() >= self.min_events or not retry:
                break
        flip = self.train and bool(torch.rand(()) < 0.5)
        x = ev["x"][m].astype(np.int64) - x0
        pix = (ev["y"][m].astype(np.int64) - y0) * w + (w - 1 - x if flip else x)
        t = ev["t"][m]
        gap = np.searchsorted(ta, t, side="right") - 1
        tau = ((t - ta[gap]) / (ta[gap + 1] - ta[gap])).astype(np.float32)
        pol = ev["p"][m].astype(np.int8)
        o = np.lexsort((tau, gap, pix))
        cut = lambda q: (lambda f: f.flip(-1) if flip else f)((full[q] if q in full else s.frame(q))[:, y0:y0 + h, x0:x0 + w])
        hq = [list(range(i + j * g + 1, i + (j + 1) * g)) for j in range(G)] if skip and not self.train else []
        return dict(frames=torch.stack([cut(q) for q in strip]), ts=torch.from_numpy(s.ts[strip] - ta[0]),
                    ta=torch.from_numpy(ta - ta[0]), ds=torch.tensor(self.ds), cfa=cfa_block(s.cfa, y0, x0, w, flip),
                    hid=torch.stack([torch.stack([cut(q) for q in f]) for f in hq]) if hq else torch.zeros(G, 0, 3, h, w),
                    hid_tau=torch.tensor([[(s.ts[q] - ta[j]) / (ta[j + 1] - ta[j]) for q in f] for j, f in enumerate(hq)],
                                         dtype=torch.float32) if hq else torch.zeros(G, 0),
                    where=torch.tensor([k, i, y0, x0, flip, skip]),
                    ev_pix=torch.from_numpy(pix[o]), ev_gap=torch.from_numpy(gap[o]), ev_tau=torch.from_numpy(tau[o]),
                    ev_pol=torch.from_numpy(pol[o]))


def clip_sets(D, split, train):
    # one ClipDataset per entry of data.sets (ids = positions, null entries keep theirs); "val" falls back to "test"
    out = {}
    for d, (name, s) in enumerate(D["sets"].items()):
        if not s:
            continue
        root = os.path.join(s["root"], split)
        root = os.path.join(s["root"], "test") if split == "val" and not os.path.isdir(root) else root
        out[name] = ClipDataset(root, D["crop"], s["skip"], D["context"], D["gaps"], D["min_events"] if train else 0, train, d)
    return out


class ClipBatches(torch.utils.data.Sampler):
    # endless batches, each from one dataset (probability ~ weight) and one skip from its range, the skips whose gap
    # (median frame interval x stride) lies in FOCUS drawn FOCUS[2] times as often
    def __init__(self, sets, weights, batch, seed=0):
        w = np.array([wt if len(d) else 0.0 for wt, d in zip(weights, sets)], dtype=np.float64)
        self.sets, self.batch, self.seed, self.p = sets, batch, seed, w / w.sum()

    def __iter__(self):
        g = np.random.default_rng(self.seed)
        while True:
            d = int(g.choice(len(self.p), p=self.p))
            ks = np.arange(self.sets[d].skips[0], self.sets[d].skips[1] + 1)
            gap = (ks + 1) * self.sets[d].dur
            wk = np.where((gap >= FOCUS[0]) & (gap <= FOCUS[1]), FOCUS[2], 1.0)
            k = int(g.choice(ks, p=wk / wk.sum()))
            n = g.choice(len(self.sets[d]), self.batch, replace=len(self.sets[d]) < self.batch)
            yield [(d, int(q), k) for q in n]


def collate_clips(items):
    ev = ("ev_pix", "ev_gap", "ev_tau", "ev_pol")
    out = {k: torch.stack([it[k] for it in items]) for k in items[0] if k not in ev}
    for k in ev:
        out[k] = torch.cat([it[k] for it in items])
    out["ev_b"] = torch.cat([torch.full((len(it["ev_tau"]),), b, dtype=torch.long) for b, it in enumerate(items)])
    return out


def load_cfg(argv):
    # config path, then dotted overrides: python train.py config.yaml train.lr=1e-4 loss.guard_s=1e-3
    path = next((a for a in argv if a.endswith(".yaml")), "config.yaml")
    cfg = yaml.safe_load(open(path))
    for kv in (a for a in argv if "=" in a):
        key, val = kv.split("=", 1)
        *keys, last = key.split(".")
        d = cfg
        for k in keys:
            d = d[k]
        val = yaml.safe_load(val)
        try:
            val = float(val) if isinstance(val, str) else val
        except ValueError:
            pass
        d[last] = val
    return cfg

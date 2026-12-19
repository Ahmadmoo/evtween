import sys
import numpy as np
import torch
import yaml
from camera import Camera, K, knots
from data import Clips, curve

# python check.py config.yaml [runs]: the checks that need no network, per dataset with events and per gap length.
#   pairs  share of real events with an opposite event at the same pixel closer than one curve step: K values lose them
#   count  events of the formula curve through the readout / real events (runs of 12 gaps on one crop, the first 2 not counted)
#   ON %   of those events, and of the real ones
#   scale  1 / spread of the stored curve values: the value for model.scale
cfg = yaml.safe_load(open(sys.argv[1]))
runs, rng = int(sys.argv[2]) if len(sys.argv) > 2 else 8, np.random.default_rng(0)
data = Clips(cfg["data"], "val", train=False)
for S in data.sets:
    if S["cam"] is None:
        continue
    for ms in (0, 50, 100):
        n, sq = np.zeros((2, 2)), []
        pairs = 0
        for _ in range(runs):
            s = S["seqs"][rng.integers(len(S["seqs"]))]
            g = max(1, round(ms * 1e-3 / np.median(np.diff(s.ts))))
            H, W = s.frame(0).shape[1:]
            h, w = min(data.crop, H // 8 * 8), min(data.crop, W // 8 * 8)
            i0, y0, x0 = int(rng.integers(max(1, len(s) - 12 * g))), int(rng.integers(H - h + 1)), int(rng.integers(W - w + 1))
            cam = Camera(**S["cam"])
            for k, i in enumerate(range(i0, min(i0 + 12 * g, len(s) - g), g)):
                r, L0, L1 = curve(s, i, i + g, S["gamma"], S["cam"], y0, x0, h, w)
                gen = cam.run(L0 + knots(r, (L1 - L0)[None]), s.ts[i], s.ts[i + g])
                if k < 2:
                    continue
                ev = s.events(s.ts[i], s.ts[i + g])
                m = (ev["x"] >= x0) & (ev["x"] < x0 + w) & (ev["y"] >= y0) & (ev["y"] < y0 + h)
                pix, t, p = ev["y"][m].astype(np.int64) * W + ev["x"][m], ev["t"][m], ev["p"][m]
                o = np.lexsort((t, pix))
                near = (np.diff(pix[o]) == 0) & (np.diff(p[o]) != 0) & (np.diff(t[o]) < (s.ts[i + g] - s.ts[i]) / (K + 1))
                pairs += np.count_nonzero(np.r_[near, False] | np.r_[False, near])
                n += [[(p > 0).sum(), (p < 0).sum()], [(gen["p"] > 0).sum(), (gen["p"] < 0).sum()]]
                sq.append(r.pow(2).mean().item())
        dt = 1e3 * g * np.median(np.diff(s.ts))
        print(f"{S['name']} gap {dt:.0f} ms: real events {int(n[0].sum())}, pairs {100 * pairs / max(n[0].sum(), 1):.1f}%, "
              f"count {n[1].sum() / max(n[0].sum(), 1):.3f}, ON % {100 * n[1, 0] / max(n[1].sum(), 1):.1f} (real {100 * n[0, 0] / max(n[0].sum(), 1):.1f}), "
              f"scale {np.mean(sq) ** -0.5:.1f}")
train = Clips(cfg["data"], "train")
print(f"model.scale over 64 training samples: {np.mean([train[n]['target'].pow(2).mean().item() for n in range(64)]) ** -0.5:.1f}")

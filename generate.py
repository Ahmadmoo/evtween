import argparse
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from camera import Camera, K, knots, log_light
from data import Sequence, curve
from model import EvTween

ap = argparse.ArgumentParser(description="video -> continuous-time events. Without --ckpt: from the formula curve of the "
                             "sequence's own real events (the training target), the no-network baseline")
ap.add_argument("--seq", required=True, help="folder with frames/*.png and frame_ts.npy")
ap.add_argument("--ckpt")
ap.add_argument("--camera", help="camera.yaml with c_on, c_off, dead (default: the checkpoint config's camera)")
ap.add_argument("--gamma", type=float, default=2.2, help="PNG value ** gamma = linear light")
ap.add_argument("--skip", type=int, default=0, help="frames left out between I0 and I1")
ap.add_argument("--out", default="events.npz")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
seq = Sequence(a.seq)
if a.ckpt:
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = EvTween(**{**ck["cfg"]["model"], "pretrained": False}).to(dev).eval()
    model.load_state_dict(ck["ema"])
    size, gen = ck["cfg"]["data"]["crop"], torch.Generator(dev).manual_seed(a.seed)
cam = yaml.safe_load(open(a.camera)) if a.camera else ck["cfg"]["camera"]
H, W = seq.frame(0).shape[1:]


def sample(frames, dt):
    # the model's curve on a full frame: tiles of the training crop size, joined at every sampler step where they overlap
    f = F.pad(frames, (0, -W % 8, 0, -H % 8), mode="replicate")
    Hp, Wp = f.shape[-2:]
    th, tw = min(size, Hp), min(size, Wp)
    boxes = [(y, x) for y in sorted({min(y, Hp - th) for y in range(0, Hp, th - 32)})
             for x in sorted({min(x, Wp - tw) for x in range(0, Wp, tw - 32)})]
    cut = lambda v: torch.stack([v[..., y:y + th, x:x + tw] for y, x in boxes])

    def join(tiles):
        out, n = torch.zeros(K, Hp, Wp, device=dev), torch.zeros(1, Hp, Wp, device=dev)
        for (y, x), v in zip(boxes, tiles):
            out[:, y:y + th, x:x + tw] += v
            n[:, y:y + th, x:x + tw] += 1
        return out / n

    x = cut(torch.randn(K, Hp, Wp, generator=gen, device=dev))
    return join(model.sample(model.tokens(cut(f)), torch.full((len(boxes),), dt, device=dev), x, lambda v: cut(join(v))))[:, :H, :W]


camera, parts = Camera(**cam), []
for i in range(0, len(seq) - a.skip - 1, a.skip + 1):
    j = i + a.skip + 1
    if a.ckpt:
        L0, L1 = (log_light(seq.frame(k), a.gamma) for k in (i, j))
        r = sample(torch.stack([seq.frame(k) for k in seq.clip(i, j)]).to(dev), float(seq.ts[j] - seq.ts[i]))
    else:
        r, L0, L1 = curve(seq, i, j, a.gamma, cam, 0, 0, H, W)
    parts.append(camera.run(L0.to(dev) + knots(r.to(dev), (L1 - L0)[None].to(dev)), seq.ts[i], seq.ts[j]))
    print(f"\r{j}/{len(seq) - 1} frames, {sum(len(q['t']) for q in parts)} events", end="", flush=True)

np.savez(a.out, **{k: np.concatenate([q[k] for q in parts]) for k in "txyp"})
print(f"\nsaved {a.out}")

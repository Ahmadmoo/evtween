import argparse
import time
import numpy as np
import torch
from data import Sequence, cfa_block
from model import PassageDecoder, base_path, build_model, frozen_gap, passages
from physics import Camera, load_camera, render_path

ap = argparse.ArgumentParser(description="RGB video -> events: frozen v9.23 path + v10 passages + fixed camera readout")
ap.add_argument("--base", required=True, help="frozen v9.23 checkpoint")
ap.add_argument("--decoder", default=None, help="v10 decoder checkpoint (train.py); without it the raw path, r = 0")
ap.add_argument("--camera", required=True, help="camera profile (camera.py)")
ap.add_argument("--dataset", required=True, help="name in the base's data.sets: whose brightness mapping to use")
ap.add_argument("--seq", required=True, help="folder with frames/*.png and frame_ts.npy")
ap.add_argument("--out", default="events.npz")
ap.add_argument("--stride", type=int, default=1, help="every stride-th frame: gaps of stride frame intervals")
ap.add_argument("--seed", type=int, default=0, help="note draws and background")
ap.add_argument("--grid", type=int, default=128, help="base-path steps per gap at least (test: 256)")
ap.add_argument("--max-steps", type=int, default=256, help="finest base-path grid per gap (adaptive refinement)")
ap.add_argument("--set", nargs="*", default=[], help="camera overrides, e.g. background_on_hz=0 background_off_hz=0")
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(args.base, map_location=dev, weights_only=False)
bc = ck["cfg"]
base = build_model(bc).to(dev).eval()
base.load_state_dict(ck["model"], strict=False)
ds = torch.tensor([list(bc["data"]["sets"]).index(args.dataset)], device=dev)
dec = None
if args.decoder:
    dk = torch.load(args.decoder, map_location=dev, weights_only=False)
    dec = PassageDecoder(bc["model"]["z_dim"] + bc["model"].get("note_dim", 16), **dk["cfg"]["decoder"]).to(dev).eval()
    dec.load_state_dict(dk["decoder"])
seq, c = Sequence(args.seq), bc["data"]["context"]
H, W = seq.frame(0).shape[1:]
cam = Camera(load_camera(args.camera, args.set), H * W, args.seed, dev)
gen = torch.Generator(dev).manual_seed(args.seed)
cfa = cfa_block(seq.cfa, 0, 0, W, False)[None].to(dev)
idx, parts = list(range(0, len(seq), args.stride)), []
sync = lambda: torch.cuda.synchronize() if dev == "cuda" else None
clock = dict(frozen=0.0, decoder=0.0)  # s: frozen v9.23 stack with its path; passage decoder
with torch.no_grad():
    for i, j in zip(idx[:-1], idx[1:]):
        q = [min(max(i + k * args.stride, 0), len(seq) - 1) for k in range(1 - c, c + 1)]
        ctx = torch.stack([seq.frame(x) for x in q])[None].to(dev)
        t0, t1 = seq.ts[i], seq.ts[j]
        tau = torch.tensor([(seq.ts[x] - t0) / (t1 - t0) for x in q], device=dev)[None].float()
        dt = torch.tensor([t1 - t0], device=dev).float()
        sync()
        tic = time.perf_counter()
        s, z, fl = frozen_gap(base, ctx[:, c - 1], ctx[:, c], ctx, tau, dt, ds, cfa, gen)
        L = render_path(base, s, min(cam.C), args.max_steps, args.grid)
        L5 = base_path(base, s, [0, 0.25, 0.5, 0.75, 1]) if dec is not None else None
        sync()
        clock["frozen"] += time.perf_counter() - tic
        P = None
        if dec is not None:
            tic = time.perf_counter()
            P = [v[0].flatten(0, 1) for v in passages(dec(L5, ctx[:, c - 1], ctx[:, c], z, dt, fl))]
            sync()
            clock["decoder"] += time.perf_counter() - tic
        parts.append(cam.run(L, P, t0, t1, W))
        print(f"\r{len(parts)}/{len(idx) - 1} gaps, {sum(len(e['t']) for e in parts)} events", end="", flush=True)
np.savez(args.out, **{k: np.concatenate([e[k] for e in parts]) for k in "txyps"})
ms = {k: 1e3 * v / max(len(parts), 1) for k, v in (clock | cam.clock).items()}
print(f"\nsaved {args.out}\nms per gap: frozen model {ms['frozen']:.1f}, decoder {ms['decoder']:.1f}, crossings "
      f"{ms['crossings']:.1f}, sorting and dead time {ms['sorting']:.1f}"
      + (f"; peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB" if dev == "cuda" else ""))

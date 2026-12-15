import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from coverage import clip_readout
from data import AtSkip, clip_sets, collate_clips, load_cfg
from losses import event_loss, quiet_loss
from model import build_model, frozen_clips, passages
from physics import load_camera

# run C (README, v10): fit K passages per pixel and gap straight to the real events of a few validation clips (privileged
# access: what the representation can explain on the frozen path; keep it out of benchmark rankings), then read out with the
# fixed camera and score. K = 0 is the raw path. python fit.py [config.yaml] [fit.clips=8] [fit.iters=400] [key=value ...]
cfg = load_cfg(sys.argv[1:])
D, W, Fc = cfg["data"], cfg["loss"], cfg["fit"]
clips, iters, Ks = int(Fc["clips"]), int(Fc["iters"]), [int(k) for k in Fc["K"]]
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(cfg["base"], map_location=dev, weights_only=False)
base = build_model(ck["cfg"]).to(dev).eval().requires_grad_(False)
base.load_state_dict(ck["model"], strict=False)
names = list(D["sets"])
cams = {names.index(k): load_camera(v) for k, v in cfg["cameras"].items()}
C = torch.zeros(len(names), 2, device=dev)
for d, prof in cams.items():
    C[d] = torch.tensor([prof["pos_thres"], prof["neg_thres"]])
S, nq = int(W["grid"]), int(W["quiet_pixels"])  # quiet term: a new random pixel sample at every iteration


def init(B, G, N, K):
    # amplitudes 0, broad supports with peaks spread over the gap (shares 0.05 | peak - 0.05 | 0.95 - peak | 0.05)
    raw = torch.zeros(B, G, N, K, 4, device=dev)
    for k in range(K):
        peak = (k + 1) / (K + 1)
        raw[..., k, 2], raw[..., k, 3] = np.log((peak - 0.05) / 0.05), np.log((0.95 - peak) / 0.05)
    return raw.requires_grad_(True)


for name, vd in clip_sets(D, "val", False).items():
    if not len(vd):
        continue
    d = names.index(name)
    for skip in sorted(set(vd.skips)):
        idx = torch.linspace(0, len(vd) - 1, clips).long().tolist()
        res = {K: [] for K in Ks}
        for batch in DataLoader(Subset(AtSkip(vd, skip), idx), cfg["train"]["batch"], collate_fn=collate_clips):
            batch = {k: v.to(dev) for k, v in batch.items()}
            fz = frozen_clips(base, batch, D["context"], S, torch.Generator(dev).manual_seed(0))
            B, G, _, N = fz["L"].shape
            ev = (batch["ev_b"], batch["ev_pix"], batch["ev_gap"], batch["ev_tau"], batch["ev_pol"])
            Cb = C[batch["ds"]]
            for K in Ks:
                raw = init(B, G, N, max(K, 1))
                opt = torch.optim.Adam([raw], lr=float(Fc["lr"]))
                P = lambda: [q.view(B, G, N, -1) for q in passages(raw)]
                for it in range(iters if K else 0):
                    q_gen = torch.Generator(dev).manual_seed(it)
                    loss = (event_loss(fz["L"], P(), ev, Cb, W["huber"])[0]
                            + quiet_loss(fz["L"], P(), ev, batch["ta"], Cb, W["guard_s"], nq, W["huber"], q_gen)[0])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    Q = P()
                    e = event_loss(fz["L"], Q, ev, Cb, W["huber"])[0].item()
                    q = quiet_loss(fz["L"], Q, ev, batch["ta"], Cb, W["guard_s"], nq, W["huber"], torch.Generator(dev).manual_seed(0))[0].item()
                    res[K] += [dict(clip_readout(fz["L"], Q, batch, b, cams[d], dev), event=e, quiet=q) for b in range(B)]
        for K, rows in res.items():
            m = {k: np.nanmean([r[k] for r in rows]) for k in rows[0]}
            print(f"fit {name} skip{skip} K {K}: " + " ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)

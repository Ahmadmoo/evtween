import math
import os
import sys
import time
from datetime import timedelta
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from coverage import clip_readout
from data import AtSkip, ClipBatches, JointDataset, clip_sets, collate_clips, load_cfg
from losses import conflicts, event_errors, event_loss, event_times, quiet_loss
from model import EPS_T, PassageDecoder, build_model, frozen_clips, passage_r, passages
from physics import load_camera

# v10: train the passage decoder on the frozen v9.23 stack (README, v10). python train.py [config.yaml] [key=value ...]


cfg = load_cfg(sys.argv[1:])
D, T, W = cfg["data"], cfg["train"], cfg["loss"]
ddp, cuda = "WORLD_SIZE" in os.environ, torch.cuda.is_available()
if ddp:
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=2))
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
rank = dist.get_rank() if ddp else 0
dev = f"cuda:{torch.cuda.current_device()}" if cuda else "cpu"
torch.manual_seed(T["seed"] + rank)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

ck = torch.load(cfg["base"], map_location=dev, weights_only=False)
bc = ck["cfg"]
assert list(bc["data"]["sets"]) == list(D["sets"]), "data.sets must list the base's datasets in its order (dataset ids)"
assert D["context"] == bc["data"]["context"], "data.context must be the base's (its image side reads that many frames)"
assert bc["model"].get("patch", 8) == 8, "the decoder's tokens are the base's 8 x 8 px code cells"
base = build_model(bc).to(dev).eval().requires_grad_(False)
base.load_state_dict(ck["model"], strict=False)
dec = PassageDecoder(bc["model"]["z_dim"] + bc["model"].get("note_dim", 16), **cfg["decoder"]).to(dev)
names = list(D["sets"])
cams = {names.index(k): load_camera(v) for k, v in cfg["cameras"].items()}
C, RHO = torch.zeros(len(names), 2, device=dev), torch.zeros(len(names), dtype=torch.float64, device=dev)
for d, prof in cams.items():
    C[d], RHO[d] = torch.tensor([prof["pos_thres"], prof["neg_thres"]]), prof["refractory_period_s"]
    assert W["guard_s"] >= prof["refractory_period_s"], "loss.guard_s must cover the dead time"
BURST = 1e-3  # validation: an event whose predecessor at the pixel came less than 1 ms before is part of a burst
S = int(W["grid"])
assert S % 4 == 0, "loss.grid: a multiple of 4 (the decoder reads the path at 0, 1/4, 1/2, 3/4, 1)"

decay = [p for p in dec.parameters() if p.ndim > 1]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": T["wd"]},
                         {"params": [p for p in dec.parameters() if p.ndim <= 1], "weight_decay": 0.0}],
                        lr=T["lr"], betas=(0.9, 0.99))
last, step = os.path.join(T["out"], "last.pt"), 0
if os.path.exists(last):
    lk = torch.load(last, map_location=dev, weights_only=False)
    dec.load_state_dict(lk["decoder"])
    opt.load_state_dict(lk["opt"])
    step = lk["step"]


def decode(net, fz):
    raw = net(fz["L5"], fz["i0"], fz["i1"], fz["z"], fz["dt"], fz["fl"])
    B, G = fz["L"].shape[:2]
    return [q.view(B, G, -1, 2) for q in passages(raw)]


class Step(nn.Module):
    # decoder and losses inside forward, so DDP syncs the gradients
    def __init__(self, dec):
        super().__init__()
        self.dec = dec

    def forward(self, fz, ev, ta, Cb, gen):
        P = decode(self.dec, fz)
        le, share, ne = event_loss(fz["L"], P, ev, Cb, W["huber"])
        lq, nq = quiet_loss(fz["L"], P, ev, ta, Cb, W["guard_s"], int(W["quiet_pixels"]), W["huber"], gen)
        A, a, m, b = P
        tiny = (((m - a) < EPS_T) | ((b - m) < EPS_T)).float().mean()
        return le + lq, dict(event=le.detach(), quiet=lq.detach(), usable=share, A=A.detach().abs().mean(), tiny=tiny), (ne, nq)


net = Step(dec)
net = DDP(net, device_ids=[torch.cuda.current_device()] if cuda else None) if ddp else net
sets = clip_sets(D, "train", True)
data = JointDataset(list(sets.values()))
batches = ClipBatches(data.sets, [D["sets"][k].get("weight", 1.0) for k in sets], T["batch"], T["seed"] + 1000 * rank + step)
loader = DataLoader(data, batch_sampler=batches, num_workers=D["workers"], collate_fn=collate_clips, pin_memory=cuda,
                    persistent_workers=D["workers"] > 0)
vals = {}
if rank == 0:
    for (name, d), share in zip(sets.items(), batches.p):
        print(f"data {name}: {len(d.seqs)} sequences, {len(d)} clips, skip {d.skips[0]}-{d.skips[1]}, frame interval "
              f"{1e3 * d.dur:.1f} ms, {100 * share:.0f}% of batches", flush=True)
    for name, vd in clip_sets(D, "val", False).items():
        if len(vd):
            idx = torch.linspace(0, len(vd) - 1, T["val_clips"]).long().tolist()
            for k in sorted(set(vd.skips)):
                vals[f"{name} skip{k}"] = (DataLoader(Subset(AtSkip(vd, k), idx), T["batch"], num_workers=D["workers"],
                                                      collate_fn=collate_clips), list(D["sets"]).index(name))


def lr_at(step):
    if step < T["warmup"]:
        return T["lr"] * (step + 1) / T["warmup"]
    p = (step - T["warmup"]) / max(1, T["steps"] - T["warmup"])
    return T["lr"] * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def validate(loader, d):
    # per batch: losses with the decoder and with r = 0 (suffix 0; same note draws), the event term inside / outside bursts,
    # timing conflicts, the fixed-camera readout of every clip (clip_readout), U at the hidden frames vs their brightness
    # (skip > 0), base-path displacement; averaged over batches, NaN where a batch had nothing to score
    dec.eval()
    gen = torch.Generator(dev).manual_seed(0)
    acc = {}
    for batch in loader:
        batch = {k: v.to(dev) for k, v in batch.items()}
        fz = frozen_clips(base, batch, D["context"], S, gen)
        P = decode(dec, fz)
        P0 = [torch.zeros_like(P[0])] + P[1:]
        ev = (batch["ev_b"], batch["ev_pix"], batch["ev_gap"], batch["ev_tau"], batch["ev_pol"])
        Cb, ta = C[batch["ds"]], batch["ta"]
        te = event_times(ev, ta)
        burst = te[1:] - te[:-1] < BURST
        out = dict(conflict=conflicts(ev, ta, RHO[batch["ds"]]).item())
        for tag, Q in (("", P), ("0", P0)):
            out["event" + tag], _, ne = event_loss(fz["L"], Q, ev, Cb, W["huber"])
            e, use = event_errors(fz["L"], Q, ev, Cb)
            hub = lambda v: F.huber_loss(v, torch.zeros_like(v), delta=W["huber"]).item() if len(v) else float("nan")
            out["event_burst" + tag], out["event_single" + tag] = hub(e[use & burst]), hub(e[use & ~burst])
            out["event" + tag] = out["event" + tag].item() if ne else float("nan")
            lq, nq = quiet_loss(fz["L"], Q, ev, ta, Cb, W["guard_s"], int(W["quiet_pixels"]), W["huber"],
                                torch.Generator(dev).manual_seed(1))
            out["quiet" + tag] = lq.item() if nq else float("nan")
            rs = [clip_readout(fz["L"], Q, batch, b, cams[d], dev) for b in range(batch["frames"].shape[0])]
            out |= {k + tag: [r[k] for r in rs] for k in rs[0]}
            if batch["hid"].shape[2]:  # hidden frames: U at their own times vs the sensor brightness of the real frames
                (B, G, _, N), nh = fz["L"].shape, batch["hid"].shape[2]
                ht = batch["hid_tau"].float()
                Lh = torch.stack([base.render(fz["s"], ht[:, :, j].flatten())[0][:, 0] for j in range(nh)], 1)
                U = Lh.view(B, G, nh, N)[:, 1:] + passage_r(ht[:, 1:, None, :].expand(-1, -1, N, -1),
                                                            *(q[:, 1:] for q in Q)).transpose(-1, -2)
                y = base.bright(batch["hid"][:, 1:].flatten(0, 2), batch["ds"].repeat_interleave((G - 1) * nh),
                                batch["cfa"].repeat_interleave((G - 1) * nh, 0))
                out["photo" + tag] = (U.flatten() - torch.log(y + base.eps).flatten()).abs().mean().item()
        disp = fz["s"]["a"].sum(1).norm(dim=1).flatten()
        out["disp"], out["disp90"] = disp.mean().item(), disp.quantile(0.9).item() if disp.numel() < 2 ** 24 else float("nan")
        out["gap_ms"] = 1e3 * (ta[:, 1:] - ta[:, :-1]).mean().item()
        for k, v in out.items():
            acc.setdefault(k, []).extend(v if isinstance(v, list) else [v])
    dec.train()
    return {k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan") for k, v in acc.items()}


os.makedirs(T["out"], exist_ok=True)
dec.train()
gen = torch.Generator(dev).manual_seed(T["seed"] + rank)
tic, n_log = time.time(), 0
while step < T["steps"]:
    for batch in loader:
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        fz = frozen_clips(base, batch, D["context"], S, gen)
        ev = (batch["ev_b"], batch["ev_pix"], batch["ev_gap"], batch["ev_tau"], batch["ev_pol"])
        loss, terms, (ne, nq) = net(fz, ev, batch["ta"], C[batch["ds"]], gen)
        if not ne or not nq:  # that term adds 0 to this batch's loss
            print(f"step {step} rank {rank}: no {'event' if not ne else 'quiet'}{' or quiet' if not ne and not nq else ''} "
                  f"terms in this batch ({names[int(batch['ds'][0])]} skip{int(batch['where'][0, 5])}, clips "
                  f"{batch['where'][:, :2].tolist()})", flush=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(dec.parameters(), T["clip"])
        opt.step()
        step, n_log = step + 1, n_log + 1
        if rank == 0 and step % T["log_every"] == 0:
            sec = (time.time() - tic) / n_log
            terms["conflict"] = conflicts(ev, batch["ta"], RHO[batch["ds"]])
            print(f"step {step} {names[int(batch['ds'][0])]} skip{int(batch['where'][0, 5])} loss {loss.item():.4f} "
                  + " ".join(f"{k} {float(v):.4f}" for k, v in terms.items())
                  + f" gn {gnorm.item():.2f} lr {lr_at(step):.1e} | {T['batch'] * (dist.get_world_size() if ddp else 1) / sec:.2f} "
                  f"clips/s ETA {timedelta(seconds=int((T['steps'] - step) * sec))}", flush=True)
            tic, n_log = time.time(), 0
        if rank == 0 and (step % T["save_every"] == 0 or step == T["steps"]):
            torch.save(dict(decoder=dec.state_dict(), opt=opt.state_dict(), step=step, cfg=cfg), last)
            torch.save(dict(decoder=dec.state_dict(), step=step, cfg=cfg), os.path.join(T["out"], f"snap_{step // 1000}k.pt" if step % 1000 == 0 else f"snap_{step}.pt"))
            for name, (val, d) in vals.items():
                print(f"val {name} " + " ".join(f"{k} {v:.4f}" for k, v in validate(val, d).items()), flush=True)
            tic, n_log = time.time(), 0
        if step >= T["steps"]:
            break

if ddp:
    dist.destroy_process_group()

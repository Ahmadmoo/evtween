import math
import os
import sys
import time
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from data import AtSkip, JointBatches, JointDataset, collate, datasets
from losses import compute, diagnostics
from model import build_model

# v9.3: one stage; every part trains (the thresholds are measured, not learned). The video backbone is fine-tuned whole, at
# train.enc_lr x the learning rate


def load_cfg(argv):
    # config path, then dotted overrides: python train.py config.yaml train.stage=student train.lr=1e-4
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
            val = float(val) if isinstance(val, str) else val  # yaml reads "1e-4" as a string
        except ValueError:
            pass
        d[last] = val
    return cfg


class Step(nn.Module):
    # the whole loss runs inside forward so DDP can sync gradients
    def __init__(self, model, w):
        super().__init__()
        self.model, self.w = model, w

    def forward(self, batch):
        return compute(self.model, batch, self.w)


cfg = load_cfg(sys.argv[1:])
D, T = cfg["data"], cfg["train"]
ddp, cuda = "WORLD_SIZE" in os.environ, torch.cuda.is_available()
if ddp:
    # local edit (cluster): 2 h collective timeout, not NCCL's 10 min; rank 0 alone builds the val sets before the first
    # step, which on the slow /u file system can take over 10 min while rank 1 waits (jobs 625920, 649528 died so)
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=2))
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
rank = dist.get_rank() if ddp else 0
dev = f"cuda:{torch.cuda.current_device()}" if cuda else "cpu"
torch.manual_seed(T["seed"] + rank)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

model = build_model(cfg).to(dev)
if T.get("init"):  # train.init_skip: the parts that start fresh ([] = everything loads; model.upgrade converts v9.23-family files)
    ck0 = torch.load(T["init"], map_location=dev, weights_only=False)
    sd, own = model.upgrade(ck0["model"]), model.state_dict()
    fresh = tuple(T.get("init_skip") or ())
    sd = {k: v for k, v in sd.items() if not (fresh and k.startswith(fresh))}
    skip = sorted({k.rsplit(".", 1)[0] for k, v in sd.items() if k in own and own[k].shape != v.shape})
    model.load_state_dict({k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}, strict=False)
    if rank == 0:
        missing = sorted({k.rsplit(".", 1)[0] for k in own if k not in sd and not k.startswith("student.backbone.net.")})
        unused = sorted({k.split(".")[0] for k in sd if k not in own})
        print(f"init {T['init']} (step {ck0.get('step')}): " + (f"fresh {list(fresh)}" if fresh else "every part loads")
              + (f"; size changed, not loaded: {skip}" if skip else "") + (f"; not in the checkpoint: {missing}" if missing else "")
              + (f"; in the checkpoint, not in v9.3: {unused}" if unused else ""), flush=True)
enc = [p for n, p in model.named_parameters() if n.startswith("student.backbone.")]
rest = [p for n, p in model.named_parameters() if not n.startswith("student.backbone.")]
groups = [{"params": [p for p in rest if p.ndim > 1], "weight_decay": T["wd"]},
          {"params": [p for p in rest if p.ndim <= 1], "weight_decay": 0.0},
          {"params": [p for p in enc if p.ndim > 1], "weight_decay": T["wd"], "scale": float(T["enc_lr"])},
          {"params": [p for p in enc if p.ndim <= 1], "weight_decay": 0.0, "scale": float(T["enc_lr"])}]
params = rest + enc
opt = torch.optim.AdamW(groups, lr=T["lr"], betas=(0.9, 0.99))
ckpt, step = os.path.join(T["out"], "last.pt"), 0
if os.path.exists(ckpt):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    opt.load_state_dict(ck["opt"])
    step = ck["step"]
W = dict(cfg["loss"])
net = Step(model, W)
net = DDP(net, device_ids=[torch.cuda.current_device()] if cuda else None) if ddp else net

sets = datasets(D, "train", True)  # one per entry of data.sets; every batch comes from one of them
data = JointDataset(list(sets.values()))
batches = JointBatches([len(d) for d in data.sets], [D["sets"][name].get("weight", 1.0) for name in sets], T["batch"],
                       T["seed"] + 1000 * rank + step, [d.skips for d in data.sets])  # each rank its own stream, a new one after a resume
loader = DataLoader(data, batch_sampler=batches, num_workers=D["workers"], collate_fn=collate, pin_memory=True,
                    persistent_workers=D["workers"] > 0, prefetch_factor=4 if D["workers"] > 0 else None)
vals = {}
if rank == 0:
    for (name, d), share in zip(sets.items(), batches.p):
        print(f"data {name}: {len(d.seqs)} sequences, {len(d)} samples, skip {d.skips[0]}-{d.skips[1]} (one per batch, "
              f"~ 1 / (skip + 1)), {100 * share:.0f}% of batches", flush=True)
    for name, vd in datasets(D, "val", False).items():  # fixed samples spread over all val (or test) sequences
        if len(vd):  # validation at the skips of data.sets.<name>.val: "val <name> skip<k>"
            idx = torch.linspace(0, len(vd) - 1, T["val_batches"] * T["batch"]).long().tolist()
            for k in D["sets"][name]["val"]:
                vals[f"{name} skip{k}"] = DataLoader(Subset(AtSkip(vd, k), idx), T["batch"], num_workers=D["workers"],
                                                    collate_fn=collate)


def lr_at(step):
    if step < T["warmup"]:
        return T["lr"] * (step + 1) / T["warmup"]
    p = (step - T["warmup"]) / max(1, T["steps"] - T["warmup"])
    return T["lr"] * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def validate(val):
    model.eval()
    sums, n = {}, 0
    for batch in val:
        out = diagnostics(model, {k: v.to(dev) for k, v in batch.items()}, cfg["loss"])
        sums = {k: sums.get(k, 0) + v for k, v in out.items()}
        n += 1
    model.train()
    return {k: v / max(n, 1) for k, v in sums.items()}


os.makedirs(T["out"], exist_ok=True)
model.train()
tic, n_log = time.time(), 0
while step < T["steps"]:
    for batch in loader:  # endless
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * g.get("scale", 1.0)
        loss, terms = net(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, T["clip"])
        opt.step()
        step, n_log = step + 1, n_log + 1

        if rank == 0 and step % T["log_every"] == 0:
            msg = " ".join(f"{k} {v.item():.4f}" for k, v in terms.items())
            d = int(batch["ds"][0])  # the sensor of this batch's dataset
            C = model.sensor(batch["ds"][:1])[0]
            sec = (time.time() - tic) / n_log  # per step since the last log line (validation left out)
            print(f"[train] step {step} {list(D['sets'])[d]} gap {1e3 * batch['dt'][0].item():.0f}ms loss {loss.item():.4f} {msg} "
                  f"c {C[0].item():.3f} r {(C[1] / C[0]).item():.3f} gn {gnorm.item():.2f} lr {lr_at(step):.1e} | "
                  f"{T['batch'] * (dist.get_world_size() if ddp else 1) / sec:.1f} samples/s "
                  f"ETA {timedelta(seconds=int((T['steps'] - step) * sec))}", flush=True)
            tic, n_log = time.time(), 0
        if rank == 0 and (step % T["save_every"] == 0 or step == T["steps"]):
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, cfg=cfg), ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
            torch.save(dict(model=model.state_dict(), step=step, cfg=cfg), os.path.join(T["out"], f"snap_{step // 1000}k.pt"))
            for name, val in vals.items():
                print(f"val {name} " + " ".join(f"{k} {v:.4f}" for k, v in validate(val).items()), flush=True)
            tic, n_log = time.time(), 0
        if step >= T["steps"]:
            break

if ddp:
    dist.destroy_process_group()

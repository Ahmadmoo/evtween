import copy
import math
import os
import sys
import time
from datetime import timedelta
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from camera import Camera, knots
from data import Clips
from model import EvTween


def load_cfg(argv):
    # config path, then dotted overrides: python train.py config.yaml train.lr=1e-4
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


cfg = load_cfg(sys.argv[1:])
D, T = cfg["data"], cfg["train"]
ddp, cuda = "WORLD_SIZE" in os.environ, torch.cuda.is_available()
if ddp:
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=2))
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
dev = f"cuda:{torch.cuda.current_device()}" if cuda else "cpu"
torch.manual_seed(T["seed"] + rank)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

model = EvTween(**cfg["model"]).to(dev)
ema = copy.deepcopy(model).requires_grad_(False).eval()
named = list(model.named_parameters())
groups = [{"params": [p for n, p in named if n.startswith("enc.") == e and (p.ndim > 1) == d], "weight_decay": T["wd"] * d,
           "scale": T["enc_lr"] if e else 1.0} for e in (True, False) for d in (True, False)]
opt = torch.optim.AdamW(groups, lr=T["lr"], betas=(0.9, 0.99))
ckpt, step = os.path.join(T["out"], "last.pt"), 0
if os.path.exists(ckpt):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"])
    step = ck["step"]
net = DDP(model, device_ids=[torch.cuda.current_device()] if cuda else None) if ddp else model

data = Clips(D, "train", T["seed"] + 1000 * rank)  # each rank its own stream; a resume goes on where it stopped
loader = DataLoader(data, T["batch"], sampler=range(step * T["batch"] * T["accum"], len(data)), num_workers=D["workers"],
                    pin_memory=True, persistent_workers=D["workers"] > 0)
if rank == 0:
    print("data: " + ", ".join(f"{s['name']} {len(s['seqs'])} sequences {100 * p:.0f}%" + ("" if s["cam"] else " (video only)")
                              for s, p in zip(data.sets, data.p)), flush=True)
    val = DataLoader(Subset(Clips(D, "val", train=False), range(T["val_batches"] * T["batch"])), T["batch"], num_workers=D["workers"])


def lr_at(step):
    if step < T["warmup"]:
        return T["lr"] * (step + 1) / T["warmup"]
    p = (step - T["warmup"]) / max(1, T["steps"] - T["warmup"])
    return T["lr"] * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def validate():
    # the EMA model on fixed samples: loss, then the events of its sampled curve against the target curve's, both through
    # the readout at the config's thresholds: count (1 = same) and ON %
    torch.manual_seed(0)
    loss, gen, tgt = 0.0, torch.zeros(2), torch.zeros(2)
    for b in val:
        b = {k: v.to(dev) for k, v in b.items()}
        p = lambda r: Camera(cfg["camera"]["c_on"], cfg["camera"]["c_off"]).run(knots(r, b["d"]).transpose(0, 1).flatten(1, 2), 0.0, 1.0)["p"]
        events = lambda r: torch.tensor([(p(r) > 0).sum(), (p(r) < 0).sum()])
        loss += ema(b["frames"], b["target"], b["dt"]).item() / len(val)
        gen += events(ema.sample(ema.tokens(b["frames"]), b["dt"], torch.randn_like(b["target"])))
        tgt += events(b["target"])
    torch.manual_seed(T["seed"] + step)
    return f"loss {loss:.4f} count {gen.sum() / tgt.sum():.3f} ON % {100 * gen[0] / gen.sum():.1f} (target {100 * tgt[0] / tgt.sum():.1f})"


os.makedirs(T["out"], exist_ok=True)
tic, acc = time.time(), 0.0
for k, b in enumerate(loader, 1):
    loss = net(*(b[q].to(dev, non_blocking=True) for q in ("frames", "target", "dt")))
    (loss / T["accum"]).backward()
    acc += loss.item()
    if k % T["accum"]:
        continue
    for g in opt.param_groups:
        g["lr"] = lr_at(step) * g["scale"]
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip"])
    opt.step()
    opt.zero_grad(set_to_none=True)
    step += 1
    for a, p in zip(ema.parameters(), model.parameters()):
        a.lerp_(p.detach(), 1 - min(T["ema"], (1 + step) / (10 + step)))
    if rank == 0 and step % T["log_every"] == 0:
        n, sec = T["log_every"] * T["accum"], (time.time() - tic) / T["log_every"]
        print(f"step {step} loss {acc / n:.4f} gn {gn.item():.2f} lr {lr_at(step):.1e} | {T['batch'] * T['accum'] * world / sec:.1f} samples/s "
              f"ETA {timedelta(seconds=int((T['steps'] - step) * sec))}", flush=True)
        tic = time.time()
    if step % T["log_every"] == 0:
        acc = 0.0
    if rank == 0 and (step % T["save_every"] == 0 or step == T["steps"]):
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, cfg=cfg), ckpt)
        print("val " + validate(), flush=True)
        tic = time.time()
    if step >= T["steps"]:
        break

if ddp:
    dist.destroy_process_group()

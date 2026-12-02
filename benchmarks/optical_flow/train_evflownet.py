"""Train EV-FlowNet on one event source of MVSEC outdoor_day2, with FracEvent's optical-flow protocol.

FracEvent (Table S8, Sec. 4.4 and Supplement F) trains one EV-FlowNet-style model per event source on
outdoor_day2 and tests it on outdoor_day1 and indoor_flying1-3 at dt = 1 and dt = 4; the model trained on the
real MVSEC events is the "real-event control". Fixed settings (every source):
  * 300k optimizer steps, batch 8, random 256 x 256 crops, horizontal flips, no rotation;
  * random frame gap per sample from {2, 4, 6, 8, 10, 12};
  * Adam, learning rate 1e-5, weight decay 1e-4, learning rate x 0.8 every 4 epochs (staircase; one epoch = one
    pass over the training frames, EV-FlowNet's 4 * n_images / batch_size steps);
  * event image: ON / OFF counts and latest ON / OFF timestamps; APS frames in 0-255 for the photometric loss.
Model and loss: evflownet.py (released EV-FlowNet design). Data: evflownet_data.py.
FracEvent released no training code or weights, so the real-event control is trained here too (--source real).

Sources: real (the camera's events) or any method folder of data_test_evt/<dataset>/train/ (generated with
run_phase1.sh generate). The APS frames are always the real ones.

Resources: data-loader workers only cut events and load frames; the GPU builds the event images of the batch.
bf16 autocast on CUDA. Several seeds or sources can share one GPU (give each process fewer --workers).
Resumes automatically from <out>/last.pt.

Output: reports/optical_flow/evflownet/<dataset>/<source>/seed<seed>/
  config.json, log.csv (step, loss, photometric, smoothness, lr, samples/s, data wait), last.pt (resume:
  model + optimizer), step_<n>.pt (model only, every --keep-every steps), final.pt (model after --steps).

Examples:
  python benchmarks/optical_flow/train_evflownet.py --source real --steps 300 --out /tmp/evfn_smoke   # smoke test
  python benchmarks/optical_flow/train_evflownet.py --source real --seed 0                            # control
  python benchmarks/optical_flow/train_evflownet.py --source fracevent --seed 0                       # later
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evflownet_data as data  # noqa: E402

DEFAULTS = dict(steps=300_000, batch=8, lr=1e-5, weight_decay=1e-4, decay=0.8, decay_epochs=4,
                gaps=list(data.GAPS), crop=data.CROP)


class EpochSampler:
    """Endless (epoch, index) stream: a new permutation per epoch, reproducible from the seed; starts at `start`
    samples into the stream so a resumed run sees the samples it would have seen."""

    def __init__(self, n, seed, start=0):
        self.n, self.seed, self.start = n, seed, start

    def __iter__(self):
        epoch, offset = divmod(self.start, self.n)
        while True:
            perm = np.random.default_rng([self.seed, 10_000 + epoch]).permutation(self.n)
            for i in perm[offset:]:
                yield epoch, int(i)
            epoch, offset = epoch + 1, 0


class TorchSet:
    """Map-style dataset for torch's DataLoader; keys are (epoch, index) from EpochSampler."""

    def __init__(self, trainset):
        self.trainset = trainset

    def __len__(self):
        return len(self.trainset)

    def __getitem__(self, key):
        epoch, i = key
        return self.trainset.sample(epoch, i)


def collate(samples):
    import torch
    out = dict(prev=torch.from_numpy(np.stack([s["prev"] for s in samples])[:, None]),
               next=torch.from_numpy(np.stack([s["next"] for s in samples])[:, None]))
    sizes = [len(s["x"]) for s in samples]
    out["events"] = {k: torch.from_numpy(np.concatenate([s[k] for s in samples])) for k in ("x", "y", "t", "on")}
    out["events"]["batch"] = torch.repeat_interleave(torch.arange(len(samples)), torch.tensor(sizes))
    out["gaps"] = [s["gap"] for s in samples]
    return out


def worker_init(_):
    import torch
    torch.set_num_threads(1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default=data.REAL, help="real, or a method folder of data_test_evt/<dataset>/train")
    p.add_argument("--dataset", default="mvsec")
    p.add_argument("--split", default="train")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    p.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    p.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    p.add_argument("--decay", type=float, default=DEFAULTS["decay"], help="learning-rate factor per decay period")
    p.add_argument("--decay-epochs", type=float, default=DEFAULTS["decay_epochs"])
    p.add_argument("--gaps", type=int, nargs="+", default=DEFAULTS["gaps"], help="training frame gaps")
    p.add_argument("--no-batch-norm", dest="batch_norm", action="store_false")
    p.add_argument("--no-flip", dest="flip", action="store_false")
    p.add_argument("--workers", type=int, default=max(1, min(14, (os.cpu_count() or 4) - 2)))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--no-amp", dest="amp", action="store_false", help="fp32 instead of bf16 autocast")
    p.add_argument("--compile", action="store_true", help="torch.compile the network (faster after warm-up)")
    p.add_argument("--data-root", help="Prepared MVSEC root (default $EVTWEEN_DATA/<dataset>)")
    p.add_argument("--events-root", help="Generated events of the split (default data_test_evt/<dataset>/<split>)")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=5_000, help="steps between last.pt (resume) saves")
    p.add_argument("--keep-every", type=int, default=50_000, help="steps between kept model snapshots")
    p.add_argument("--out", help="Run folder")
    args = p.parse_args(argv)

    import torch
    import evflownet as net

    out = Path(args.out) if args.out else (data.PROJECT / "reports" / "optical_flow" / "evflownet" / args.dataset /
                                           args.source / f"seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Training data: {args.source} ({args.dataset}/{args.split})", flush=True)
    trainset = data.TrainSet(args.source, args.dataset, args.split, args.data_root, args.events_root, args.gaps,
                             data.CROP, args.flip, args.seed)
    steps_per_epoch = max(1, len(trainset) // args.batch)
    decay_steps = int(round(args.decay_epochs * steps_per_epoch))
    config = dict(source=args.source, dataset=args.dataset, split=args.split, seed=args.seed, steps=args.steps,
                  batch=args.batch, lr=args.lr, weight_decay=args.weight_decay, decay=args.decay,
                  decay_epochs=args.decay_epochs, decay_steps=decay_steps, gaps=args.gaps, crop=data.CROP,
                  flip=args.flip, batch_norm=args.batch_norm, amp=args.amp,
                  sequences=[pt["name"] for pt in trainset.parts], samples=len(trainset),
                  steps_per_epoch=steps_per_epoch, events=trainset.events_total(),
                  protocol="FracEvent Table S8 (EV-FlowNet-style, outdoor_day2, 300k steps)",
                  time=datetime.now().isoformat(timespec="seconds"))
    print(f"{len(trainset.parts)} sequences, {len(trainset):,} samples, {config['events']:,} events; "
          f"{steps_per_epoch} steps per epoch, learning rate x{args.decay} every {decay_steps} steps", flush=True)

    device = torch.device(args.device)
    model = net.EVFlowNet(batch_norm=args.batch_norm).to(device).to(memory_format=torch.channels_last)
    # weight decay on the convolution kernels (L2, as a TF kernel regularizer), not on biases / batch norm
    decayed = [p_ for n_, p_ in model.named_parameters() if n_.endswith("conv.weight")]
    others = [p_ for n_, p_ in model.named_parameters() if not n_.endswith("conv.weight")]
    opt = torch.optim.Adam([dict(params=decayed, weight_decay=args.weight_decay),
                            dict(params=others, weight_decay=0.0)], lr=args.lr)
    step = 0
    last = out / "last.pt"
    if last.is_file():
        ckpt = net.read_checkpoint(last)
        if ckpt.get("config", {}).get("source") != args.source:
            raise SystemExit(f"{last} belongs to source {ckpt.get('config', {}).get('source')}, not {args.source}")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        step = int(ckpt["step"])
        print(f"Resuming from step {step}", flush=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    if step >= args.steps:
        print(f"Already trained ({step} steps): {out / 'final.pt'}")
        return out
    fwd = torch.compile(model) if args.compile else model

    extra = dict(persistent_workers=True, prefetch_factor=4, worker_init_fn=worker_init) if args.workers > 0 else {}
    loader = torch.utils.data.DataLoader(
        TorchSet(trainset), batch_size=args.batch, sampler=EpochSampler(len(trainset), args.seed, step * args.batch),
        num_workers=args.workers, collate_fn=collate, pin_memory=device.type == "cuda", drop_last=True, **extra)
    log_path = out / "log.csv"
    new_log = not log_path.is_file()
    log = log_path.open("a")
    if new_log:
        log.write("step,loss,photometric,smoothness,lr,samples_per_s,data_wait_ms,time\n")
    amp = args.amp and device.type == "cuda"
    model.train()
    acc = torch.zeros(3, device=device)  # summed on the GPU, read only at log steps (no sync every step)
    wait = 0.0
    tick = time.monotonic()
    fetch = time.monotonic()
    for batch in loader:
        wait += time.monotonic() - fetch
        lr = args.lr * args.decay ** (step // max(decay_steps, 1))
        for g in opt.param_groups:
            g["lr"] = lr
        ev = {k: v.to(device, non_blocking=True) for k, v in batch["events"].items()}
        prev = batch["prev"].to(device, non_blocking=True).float()
        nxt = batch["next"].to(device, non_blocking=True).float()
        img = net.event_images(ev["x"], ev["y"], ev["t"], ev["on"], ev["batch"], args.batch, data.CROP, data.CROP)
        img = img.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            flows = fwd(img)
        flows = [f.float() for f in flows]
        photo = net.photometric_loss(prev, nxt, flows)
        smooth = net.smoothness_loss(flows)
        loss = photo + smooth
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        acc += torch.stack([loss.detach(), photo.detach(), smooth.detach()])
        if step % args.log_every == 0 or step == args.steps:
            n_steps = args.log_every if step % args.log_every == 0 else step % args.log_every
            vals = (acc / n_steps).tolist()
            acc.zero_()
            dt = time.monotonic() - tick
            sps = n_steps * args.batch / dt
            wait_ms = 1000 * wait / n_steps
            row = [step, *vals, lr, sps, wait_ms]
            log.write(",".join(f"{v:.6g}" for v in row) + f",{datetime.now().isoformat(timespec='seconds')}\n")
            log.flush()
            eta = (args.steps - step) * dt / n_steps / 3600
            print(f"step {step}/{args.steps}  loss {vals[0]:.4f} (photometric {vals[1]:.4f}, smoothness "
                  f"{vals[2]:.4f})  lr {lr:.2e}  {sps:.0f} samples/s  data wait {wait_ms:.1f} ms/step  "
                  f"ETA {eta:.1f} h", flush=True)
            wait, tick = 0.0, time.monotonic()
        if step % args.save_every == 0 or step == args.steps:
            net.save_checkpoint(last, model, config, step, opt)
        if step % args.keep_every == 0 and step < args.steps:
            net.save_checkpoint(out / f"step_{step:06d}.pt", model, config, step)
        if step >= args.steps:
            break
        fetch = time.monotonic()
    log.close()
    net.save_checkpoint(out / "final.pt", model, config, step)
    print(f"Done: {out / 'final.pt'} ({step} steps)", flush=True)
    return out


if __name__ == "__main__":
    main()

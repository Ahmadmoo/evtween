"""Option 2: run the pretrained E-RAFT (trained on real MVSEC events) on every method's events.

No training. E-RAFT (Gehrig et al., 3DV 2021) is run exactly as its released MVSEC evaluation does
(https://github.com/uzh-rpg/E-RAFT, its own model, voxel-grid and event classes are imported unchanged):
  * 45 Hz model: windows between consecutive APS frames (= dt = 1), 5-bin voxel grids;
    20 Hz model: windows between consecutive ground-truth timestamps (~50 ms), 15-bin voxel grids;
  * input = the event volumes of the previous and of the current window, centre-cropped to 256 x 256;
  * warm start: each prediction starts from the previous one (forward-interpolated), so every stream runs in
    order from its first window;
  * outdoor_day1 on E-RAFT's own sections (APS frames 10167-10953 / ground-truth steps 4356-4705); indoor
    sequences on every window with ground truth (E-RAFT was trained on outdoor driving: indoor results are
    outside its training conditions).
Scores per window and source (real events and every method):
  * flow error against ground truth (EPE), dense (all valid ground truth, E-RAFT's convention: non-zero flow,
    car hood rows >= 193 left out outdoors) and sparse at the pixels where the REAL events fire (the same
    pixels for every method) and where the method's own events fire; 1PE / 3PE (% of pixels with EPE > 1 / 3 px)
    and FracEvent-style outliers (EPE > 3 px and > 5 % of the flow);
  * epe_to_real: difference between E-RAFT's prediction from the method's events and from the real events
    (no ground truth needed): 0 = the network sees the same motion as in the real events.
--same-count: in every window each method's events are randomly thinned to the real camera's event count
before E-RAFT sees them (the real events are untouched), so a method is not favoured or penalised for its event
density (run it as a second run; the notebook shows both side by side).
Confidence intervals (ci.csv, flow_stats.py): paired per-window differences between every two sources with a
block bootstrap over consecutive windows.

Gate: on the real events of outdoor_day1 the dense / sparse EPE must come close to E-RAFT's paper
(45 Hz: 0.27 / 0.24, 20 Hz: 0.47 / 0.46); otherwise the conversion of the events is wrong.

Resources: all sources of all sequences run as one GPU batch per step (one stream per sequence x source);
CPU threads cut the next step's events, ground truth and masks while the GPU runs the current step.

Output: reports/optical_flow/option2_eraft/<dataset>/<split>/<time>/
  windows.csv, summary.csv (per model, sequence and source, and the mean over sequences), gate.csv, ci.csv,
  figures/ (APS frame, ground-truth flow, each source's events and predicted flow), config.json

Setup (automatic unless --no-auto-setup): E-RAFT is cloned to $ERAFT_ROOT (default ~/.cache/evtween/E-RAFT)
and its two MVSEC checkpoints are downloaded to <root>/checkpoints/.

Examples:
  python benchmarks/optical_flow/option2_eraft.py mvsec
  python benchmarks/optical_flow/option2_eraft.py mvsec --sequences outdoor_day1 --methods fracevent   # gate first
  python benchmarks/optical_flow/option2_eraft.py mvsec --max-windows 50                             # smoke test
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zlib

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flow_gt  # noqa: E402
import flow_stats  # noqa: E402
from option1_warp import REAL, find_sources  # noqa: E402

PROJECT = HERE.parents[1]
H, W, CROP = 260, 346, 256
TOP, LEFT = int(round((H - CROP) / 2)), int(round((W - CROP) / 2))  # as torchvision CenterCrop: 2, 45
HOOD_ROW = 193  # E-RAFT: flow_valid[193:, :] = False (car hood)
MODELS = {"45": dict(bins=5, window="APS frames (dt = 1)", checkpoint="mvsec_45.tar"),
          "20": dict(bins=15, window="ground-truth steps (20 Hz)", checkpoint="mvsec_20.tar")}
ERAFT_RANGES = {"45": {"outdoor_day1": (10167, 10954)}, "20": {"outdoor_day1": (4356, 4706)}}
PAPER = {"45": dict(dense=0.27, sparse=0.24), "20": dict(dense=0.47, sparse=0.46)}  # E-RAFT Tables 2 and 3
ERAFT_URL = "https://github.com/uzh-rpg/E-RAFT"
CKPT_URL = "https://download.ifi.uzh.ch/rpg/ERAFT/checkpoints/{}"


# ------------------------------------------------------------------------------------------- E-RAFT

def ensure_eraft(root, models, auto=True):
    root = Path(root).expanduser()
    if not (root / "model" / "eraft.py").is_file():
        if not auto:
            raise FileNotFoundError(f"E-RAFT not found at {root} (clone {ERAFT_URL} there)")
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", ERAFT_URL, str(root)], check=True)
    for m in models:
        ckpt = root / "checkpoints" / MODELS[m]["checkpoint"]
        if not ckpt.is_file():
            if not auto:
                raise FileNotFoundError(f"{ckpt} (download {CKPT_URL.format(ckpt.name)})")
            import download_mvsec as dm
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            url = CKPT_URL.format(ckpt.name)
            dm.http_download(url, ckpt, dm.remote_size(url))
    return root


class ERaftPredictor:
    """E-RAFT's own voxel grid, event sequence, model and warm start, batched over streams on one GPU."""

    def __init__(self, root, model, device="cuda:0"):
        import torch
        self.torch = torch
        sys.path.insert(0, str(root))
        for name in [n for n in sys.modules if n.split(".")[0] in ("model", "utils", "loader")]:
            del sys.modules[name]  # make sure E-RAFT's packages, not same-named ones, are imported
        from model import eraft
        from utils.image_utils import forward_interpolate_pytorch
        from utils.transformers import EventSequenceToVoxelGrid_Pytorch
        from loader.utils import EventSequence
        self.EventSequence, self.forward_interpolate = EventSequence, forward_interpolate_pytorch
        self.bins = MODELS[model]["bins"]
        self.device = torch.device(device)
        gpu = self.device.type == "cuda"
        self.voxel = EventSequenceToVoxelGrid_Pytorch(num_bins=self.bins, gpu=gpu, normalize=True, forkserver=False,
                                                      gpu_nr=self.device.index or 0)
        if not gpu:
            self.voxel.device = self.device
        self.net = eraft.ERAFT(config={"subtype": "warm_start"}, n_first_channels=self.bins)
        path = Path(root) / "checkpoints" / MODELS[model]["checkpoint"]
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # torch < 1.13
            ckpt = torch.load(path, map_location="cpu")
        self.net.load_state_dict(ckpt["model"])
        self.net.to(self.device).eval()

    def cpu_part(self, t, x, y, p):
        """CPU side (runs in the preparation threads): E-RAFT's EventSequence of one window, or None if empty."""
        if len(t) == 0:
            return None
        feats = np.stack([t, x, y, p], 1).astype(np.float64)
        return self.EventSequence(None, {"height": H, "width": W}, features=feats, timestamp_multiplier=1e6,
                                  convert_to_relative=True)

    def gpu_part(self, seq):
        """GPU side: E-RAFT's voxel grid, centre-cropped to 256 x 256, as its MVSEC loader builds it.
        An empty window (E-RAFT has no such case) gives an all-zero grid."""
        if seq is None:
            return self.torch.zeros(self.bins, CROP, CROP, device=self.device)
        return self.voxel(seq)[:, TOP:TOP + CROP, LEFT:LEFT + CROP]

    def stack(self, volumes):
        return self.torch.stack(volumes)

    def step(self, old, new, flow_init, meta=None):
        """(B, bins, 256, 256) x 2 -> predicted flow (B, 2, 256, 256) as numpy, next warm start."""
        with self.torch.no_grad():
            low, flows = self.net(image1=old, image2=new, flow_init=flow_init)
            return flows[-1].float().cpu().numpy(), self.forward_interpolate(low)

    @staticmethod
    def select(state, keep):
        return None if state is None else state[keep]


# ------------------------------------------------------------------------------------------- data

def load_events(path, source_folder, lo, hi):
    """(t, x, y, p) between lo and hi s from the first frame; compact dtypes (many sources stay in memory)."""
    if path is None:
        t_all = np.load(source_folder / "ev_t.npy", mmap_mode="r")
        a, b = np.searchsorted(t_all, [lo, hi], side="right")
        arr = [np.asarray(t_all[a:b], np.float64)]
        arr += [np.asarray(np.load(source_folder / f"ev_{k}.npy", mmap_mode="r")[a:b], d)
                for k, d in (("x", np.int16), ("y", np.int16), ("p", np.int8))]
        return tuple(arr)
    with np.load(path, allow_pickle=False) as z:
        t = z["t"]
        a, b = np.searchsorted(t, [lo, hi], side="right")
        return (np.asarray(t[a:b], np.float64), np.asarray(z["x"][a:b], np.int16),
                np.asarray(z["y"][a:b], np.int16), np.where(np.asarray(z["p"][a:b]) > 0, 1, -1).astype(np.int8))


def model_windows(model, seq, frame_rel, frame_abs, gt, origin):
    """Windows of one model on one sequence: dict(index, frame, old=(a, b), new=(a, b), gt=...), times in s
    from the first frame; events of a window are those in (a, b] (E-RAFT's convention)."""
    out = []
    if model == "45":
        rng = ERAFT_RANGES["45"].get(seq)
        for k in (range(*rng) if rng else range(1, len(frame_rel) - 1)):
            if 1 <= k < len(frame_rel) - 1 and gt.covers(frame_abs[k], frame_abs[k + 1]):
                out.append(dict(index=k, frame=k, old=(frame_rel[k - 1], frame_rel[k]),
                                new=(frame_rel[k], frame_rel[k + 1]), gt=("between", frame_abs[k], frame_abs[k + 1])))
    else:
        g = gt.ts - origin
        rng = ERAFT_RANGES["20"].get(seq)
        for i in (range(*rng) if rng else range(1, len(g) - 1)):
            if 1 <= i < len(g) - 1 and g[i - 1] >= 0 and g[i + 1] <= frame_rel[-1]:
                k = int(np.clip(np.searchsorted(frame_rel, g[i]), 0, len(frame_rel) - 1))
                out.append(dict(index=i, frame=k, old=(g[i - 1], g[i]), new=(g[i], g[i + 1]), gt=("entry", i)))
    return out


def thin(cut, n, key):
    """Random subset of n events of a window (kept in time order); unchanged if it has n or fewer."""
    t = cut[0]
    if len(t) <= n:
        return cut
    idx = np.sort(np.random.default_rng(zlib.crc32(repr(key).encode())).choice(len(t), size=n, replace=False))
    return tuple(a[idx] for a in cut)


def crop(a):
    return a[..., TOP:TOP + CROP, LEFT:LEFT + CROP]


def event_mask(x, y):
    m = np.zeros((H, W), bool)
    m[y, x] = True
    return crop(m)


def flow_metrics(pred, gt, masks, prefix=""):
    """EPE, 1PE, 3PE and FracEvent-style outliers of pred (2, H, W) against gt over each mask."""
    epe = np.hypot(pred[0] - gt[0], pred[1] - gt[1])
    mag = np.hypot(gt[0], gt[1])
    out = {}
    for name, m in masks.items():
        e = epe[m]
        n = int(e.size)
        out[f"{prefix}pixels_{name}"] = n
        if n:
            out[f"{prefix}epe_{name}"] = float(e.mean())
            out[f"{prefix}pe1_{name}"] = float(100 * (e > 1).mean())
            out[f"{prefix}pe3_{name}"] = float(100 * (e > 3).mean())
            out[f"{prefix}outlier_{name}"] = float(100 * ((e > 3) & (e > 0.05 * mag[m])).mean())
    return out


class Group:
    """One sequence: its windows (per model) and every source's events."""

    def __init__(self, seq, paths, methods):
        self.seq = seq
        meta_folder = next(p.parent for p in paths.values() if p is not None)
        self.source = Path(json.loads((meta_folder / "input.json").read_text())["source"])
        self.frame_abs, self.info, gt_path = flow_gt.sequence_files(self.source)
        if not gt_path.is_file():
            raise FileNotFoundError(f"{seq}: no ground-truth flow file {gt_path}")
        self.gt = flow_gt.GroundTruth(gt_path)
        self.origin = self.frame_abs[0]
        rel = np.load(self.source / "frame_ts.npy").astype(np.float64)
        self.frame_rel = rel - rel[0]
        self.sources = [REAL] + [m for m in methods if m in paths]
        self.paths = paths
        self.events = {}
        self.frames = sorted((self.source / "frames").glob("*.png"))
        self.outdoor = flow_gt.is_outdoor(seq)

    def load(self, windows):
        lo = min(w["old"][0] for w in windows) - 1e-6
        hi = max(w["new"][1] for w in windows) + 1e-6
        self.events = {s: load_events(self.paths.get(s), self.source, lo, hi) for s in self.sources}

    def cut(self, s, a, b):
        t, x, y, p = self.events[s]
        i, j = np.searchsorted(t, [a, b], side="right")
        return t[i:j], x[i:j], y[i:j], p[i:j]

    def ground_truth(self, spec):
        if spec[0] == "between":
            u, v = self.gt.between(spec[1], spec[2])
        else:
            u, v = self.gt.x[spec[1]], self.gt.y[spec[1]]
        valid = flow_gt.valid_flow(u, v)
        if self.outdoor:
            valid[HOOD_ROW:, :] = False
        return crop(np.stack([u, v]).astype(np.float32)), crop(valid)

    def prepare(self, w, predictor, first, same_count=False):
        """Everything the CPU can do for one window: events, the network's CPU-side input, ground truth,
        masks. The previous window's input is only built for the first step (later it is the cached one).
        same_count: every method's events thinned to the real event count of that window."""
        gt, valid = self.ground_truth(w["gt"])
        news = {s: self.cut(s, *w["new"]) for s in self.sources}
        olds = {s: self.cut(s, *w["old"]) for s in self.sources} if first else {}
        original = {s: len(c[0]) for s, c in news.items()}
        if same_count:
            for part, cuts in (("new", news), ("old", olds)):
                if REAL not in cuts:
                    continue
                n = len(cuts[REAL][0])
                for s in self.sources:
                    if s != REAL:
                        cuts[s] = thin(cuts[s], n, (self.seq, w["index"], s, part))
        inputs = {s: (predictor.cpu_part(*olds[s]) if first else None, predictor.cpu_part(*news[s]))
                  for s in self.sources}
        masks = {s: event_mask(c[1], c[2]) for s, c in news.items()}
        return dict(window=w, gt=gt, valid=valid, news=news, inputs=inputs, masks=masks, original=original)


# ------------------------------------------------------------------------------------------- run

def run_model(model, groups, predictor, args, figures):
    """All groups (sequences) in lock-step; one GPU batch per step over every active (sequence, source)."""
    wins = {g.seq: model_windows(model, g.seq, g.frame_rel, g.frame_abs, g.gt, g.origin) for g in groups}
    if args.max_windows:
        wins = {k: v[:args.max_windows] for k, v in wins.items()}
    groups = [g for g in groups if wins[g.seq]]
    for g in groups:
        g.load(wins[g.seq])
    rng = np.random.default_rng(args.seed)
    samples = {g.seq: set(rng.choice(len(wins[g.seq]), size=min(args.samples, len(wins[g.seq])), replace=False))
               for g in groups} if args.samples else {}
    n_steps = max(len(v) for v in wins.values())
    rows, state, cache = [], None, {}
    pool = ThreadPoolExecutor(max(1, args.threads))  # per-sequence preparation
    stepper = ThreadPoolExecutor(1)  # prepares the next step while the GPU runs this one

    def prepare_step(s):
        active = [g for g in groups if s < len(wins[g.seq])]
        return active, list(pool.map(lambda g: g.prepare(wins[g.seq][s], predictor, s == 0, args.same_count),
                                     active))

    future = stepper.submit(prepare_step, 0)
    start = last = time.monotonic()
    prev_streams = None
    for s in range(n_steps):
        active, prepared = future.result()
        if s + 1 < n_steps:
            future = stepper.submit(prepare_step, s + 1)  # CPU works on the next step while the GPU runs this one
        streams = [(g, src) for g in active for src in g.sources]
        per_stream = [p for p in prepared for _ in p["inputs"]]
        olds, news = [], []
        for (g, src), prep in zip(streams, per_stream):
            old_in, new_in = prep["inputs"][src]
            key = (g.seq, src)
            olds.append(cache[key] if s > 0 else predictor.gpu_part(old_in))
            news.append(predictor.gpu_part(new_in))
            cache[key] = news[-1]
        if state is not None and prev_streams != streams:  # a sequence ended: keep the warm start of the others
            keep = [prev_streams.index(st) for st in streams]
            state = predictor.select(state, keep)
        meta = [dict(sequence=g.seq, source=src, gt=prep["gt"]) for (g, src), prep in zip(streams, per_stream)]
        flows, state = predictor.step(predictor.stack(olds), predictor.stack(news), state, meta)
        prev_streams = streams
        i = 0
        for g, prep in zip(active, prepared):
            w = prep["window"]
            pred = {src: flows[i + j] for j, src in enumerate(g.sources)}
            i += len(g.sources)
            real_mask = prep["masks"][REAL]
            for src in g.sources:
                masks = {"dense": prep["valid"], "sparse_real": prep["valid"] & real_mask,
                         "sparse_own": prep["valid"] & prep["masks"][src]}
                row = dict(model=model, sequence=g.seq, index=w["index"], frame=w["frame"], t0=w["new"][0],
                           t1=w["new"][1], window_ms=(w["new"][1] - w["new"][0]) * 1e3, source=src,
                           events=len(prep["news"][src][0]), events_original=prep["original"][src],
                           **flow_metrics(pred[src], prep["gt"], masks))
                if src != REAL:
                    d = np.hypot(*(pred[src] - pred[REAL]))
                    row["epe_to_real_dense"] = float(d[prep["valid"]].mean()) if prep["valid"].any() else np.nan
                    row["epe_to_real_all"] = float(d.mean())
                rows.append(row)
            if model == "45" and s in samples.get(g.seq, ()):
                draw_sample(figures, model, g, prep, pred)
        now = time.monotonic()
        if now - last > 30 or s == n_steps - 1:
            print(f"  E-RAFT {model} Hz: step {s + 1}/{n_steps}, {len(streams)} streams, "
                  f"{(s + 1) / (now - start):.1f} steps/s", flush=True)
            last = now
    pool.shutdown()
    stepper.shutdown()
    for g in groups:
        g.events = {}
    return rows, {g.seq: len(wins[g.seq]) for g in groups}


# ------------------------------------------------------------------------------------------- figures

def event_tile(x, y, p):
    img = np.full((H, W, 3), 40, np.float32)
    if len(x):
        on = np.bincount(y[p > 0].astype(np.int64) * W + x[p > 0], minlength=H * W).reshape(H, W)
        off = np.bincount(y[p <= 0].astype(np.int64) * W + x[p <= 0], minlength=H * W).reshape(H, W)
        both = np.maximum(on, off)
        scale = max(np.percentile(both[both > 0], 99), 1.0) if (both > 0).any() else 1.0
        img[..., 0] += np.clip(on / scale, 0, 1) * 215
        img[..., 2] += np.clip(off / scale, 0, 1) * 215
    return Image.fromarray(crop(np.moveaxis(np.clip(img, 0, 255).astype(np.uint8), -1, 0)).transpose(1, 2, 0))


def draw_sample(folder, model, g, prep, pred, width=200):
    w = prep["window"]
    gt, valid = prep["gt"], prep["valid"]
    mag = np.hypot(*gt)[valid]
    scale = float(np.percentile(mag, 95)) if mag.size else None
    frame = Image.open(g.frames[w["frame"]]).convert("RGB")
    frame = Image.fromarray(np.asarray(frame)[TOP:TOP + CROP, LEFT:LEFT + CROP])
    cols = [[(("APS frame", f"frame {w['frame']}", f"{(w['new'][1] - w['new'][0]) * 1e3:.1f} ms"), frame),
             (("ground-truth flow", "(hue = direction)", ""), Image.fromarray(flow_gt.flow_to_color(*gt, valid, scale)))]]
    for src in g.sources:
        t, x, y, p = prep["news"][src]
        m = flow_metrics(pred[src], gt, {"dense": valid})
        cols.append([((src, f"{len(t)} events", ""), event_tile(x, y, p)),
                     ((src, f"E-RAFT flow, EPE {m.get('epe_dense', np.nan):.2f}", ""),
                      Image.fromarray(flow_gt.flow_to_color(*pred[src], None, scale)))])
    cap, top = 46, 24
    canvas = Image.new("RGB", (4 + len(cols) * (width + 4), top + 2 * (width + cap)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f"Option 2 - E-RAFT {model} Hz, {g.seq}, window {w['index']}: events (red ON, blue OFF) "
                      f"and E-RAFT's flow from them (same colour scale as the ground truth)", fill="black")
    for c, col in enumerate(cols):
        for r, (lines, im) in enumerate(col):
            x0, y0 = 4 + c * (width + 4), top + r * (width + cap)
            canvas.paste(im.resize((width, width), Image.Resampling.NEAREST), (x0, y0))
            for j, line in enumerate(lines):
                draw.text((x0, y0 + width + 2 + 14 * j), str(line), fill="black")
    folder.mkdir(parents=True, exist_ok=True)
    canvas.save(folder / f"eraft{model}_{g.seq}_{w['index']:06d}.png")


# ------------------------------------------------------------------------------------------- summary

def summarize(run_dir):
    import pandas as pd
    run_dir = Path(run_dir)
    df = pd.read_csv(run_dir / "windows.csv")
    metrics = [c for c in df.columns if c.split("_")[0] in ("epe", "pe1", "pe3", "outlier")] + ["events"]
    g = df.groupby(["model", "sequence", "source"], sort=False)
    per = g[metrics].agg(["mean", "std"])
    per.columns = [f"{a}_{b}" for a, b in per.columns]
    per.insert(0, "windows", g.size())
    per = per.reset_index()
    means = per.groupby(["model", "source"], sort=False)[[f"{m}_mean" for m in metrics]].agg(["mean", "std"])
    means.columns = [a if b == "mean" else a.replace("_mean", "_std") for a, b in means.columns]
    means = means.reset_index()
    means.insert(1, "sequence", "mean over sequences")
    means.insert(3, "windows", per.groupby(["model", "source"], sort=False)["windows"].sum().to_numpy())
    out = pd.concat([per, means], ignore_index=True)
    order = {s: i for i, s in enumerate(dict.fromkeys([REAL, *df.source]))}
    out = out.sort_values(["model", "sequence", "source"],
                          key=lambda c: c.map(order) if c.name == "source" else c.astype(str))
    out.to_csv(run_dir / "summary.csv", index=False)
    # gate: real events on outdoor_day1 against E-RAFT's paper
    gate = []
    for m, ref in PAPER.items():
        r = per[(per.model.astype(str) == m) & (per.sequence == "outdoor_day1") & (per.source == REAL)]
        if len(r):
            r = r.iloc[0]
            gate.append(dict(model=f"{m} Hz", dense_epe=r.get("epe_dense_mean"), paper_dense_epe=ref["dense"],
                             sparse_epe=r.get("epe_sparse_real_mean"), paper_sparse_epe=ref["sparse"],
                             windows=int(r.windows)))
    gate = pd.DataFrame(gate, columns=["model", "dense_epe", "paper_dense_epe", "sparse_epe", "paper_sparse_epe",
                                       "windows"])
    gate.to_csv(run_dir / "gate.csv", index=False)
    ci = [flow_stats.paired_intervals(df, m, "model", ["index"], "index") for m in ("epe_to_real_dense", "epe_dense")
          if m in df]
    pd.concat(ci, ignore_index=True).rename(columns={"group": "model"}).to_csv(run_dir / "ci.csv", index=False)
    return out, gate


def print_summary(summary, gate):
    import pandas as pd
    cols = [c for c in ("epe_dense_mean", "epe_sparse_real_mean", "pe3_dense_mean", "outlier_dense_mean",
                        "epe_to_real_dense_mean", "events_mean") if c in summary]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        if len(gate):
            print("Gate (real events, outdoor_day1) vs E-RAFT's paper:")
            print(gate.round(3).to_string(index=False))
        print(summary[summary.sequence == "mean over sequences"].set_index(["model", "source"])[cols]
              .round(3).to_string())


def main(argv=None, predictor_factory=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", nargs="?", default="mvsec")
    p.add_argument("--split", default="test")
    p.add_argument("--methods", nargs="+", help="Default: every method folder found (real is always included)")
    p.add_argument("--sequences", nargs="+")
    p.add_argument("--events-root", help="Default: data_test_evt/<dataset>/<split>")
    p.add_argument("--models", nargs="+", default=["45", "20"], choices=list(MODELS))
    p.add_argument("--eraft-root", default=os.environ.get("ERAFT_ROOT", "~/.cache/evtween/E-RAFT"))
    p.add_argument("--no-auto-setup", dest="auto", action="store_false", help="Do not clone E-RAFT / download")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4), help="CPU threads preparing steps")
    p.add_argument("--max-windows", type=int, default=0, help="At most this many windows per sequence (0 = all)")
    p.add_argument("--samples", type=int, default=3, help="Figure windows per sequence (45 Hz model)")
    p.add_argument("--same-count", action="store_true",
                   help="Thin every method's events to the real event count of each window before E-RAFT")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="Report folder")
    p.add_argument("--resummarize", metavar="RUN_DIR", help="Only rebuild summary.csv / gate.csv of a run")
    args = p.parse_args(argv)
    if args.resummarize:
        out = Path(args.resummarize)
        print_summary(*summarize(out))
        return out

    root = Path(args.events_root) if args.events_root else PROJECT / "data_test_evt" / args.dataset / args.split
    if not root.is_dir():
        raise FileNotFoundError(f"No generated events at {root}")
    seqs, methods = find_sources(root, args.methods, args.sequences)
    groups = [Group(s, paths, methods) for s, paths in seqs.items()]
    for g in groups:
        dropped = g.info.get("frames_dropped_non_increasing", 0)
        if g.seq in ERAFT_RANGES["45"] and dropped:
            print(f"Warning: {g.seq} had {dropped} frames dropped in prepare; E-RAFT's frame numbers may be shifted")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + ("-same-count" if args.same_count else "")
    out = Path(args.out) if args.out else (PROJECT / "reports" / "optical_flow" / "option2_eraft" / args.dataset /
                                           args.split / stamp)
    out.mkdir(parents=True, exist_ok=True)
    if predictor_factory is None:
        eraft_root = ensure_eraft(args.eraft_root, args.models, args.auto)
        predictor_factory = lambda model: ERaftPredictor(eraft_root, model, args.device)  # noqa: E731
    (out / "config.json").write_text(json.dumps(dict(
        option="Option 2: pretrained E-RAFT", same_count=args.same_count, dataset=args.dataset, split=args.split,
        events_root=str(root),
        methods=methods, sequences=[g.seq for g in groups], models=args.models, max_windows=args.max_windows,
        eraft=ERAFT_URL, eraft_root=str(args.eraft_root), ranges=ERAFT_RANGES, paper=PAPER,
        crop=dict(top=TOP, left=LEFT, size=CROP), hood_row=HOOD_ROW, device=args.device, threads=args.threads,
        time=datetime.now().isoformat(timespec="seconds")), indent=2))
    rows = []
    for model in args.models:
        start = time.monotonic()
        print(f"E-RAFT {model} Hz ({MODELS[model]['window']}, {MODELS[model]['bins']} bins): "
              f"{len(groups)} sequences x {len(methods) + 1} sources", flush=True)
        predictor = predictor_factory(model)
        r, counts = run_model(model, groups, predictor, args, out / "figures")
        rows += r
        del predictor
        print(f"E-RAFT {model} Hz: {counts} windows in {time.monotonic() - start:.0f} s", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "windows.csv", index=False)
    print_summary(*summarize(out))
    print(f"Report: {out} (summary.csv, gate.csv, ci.csv, windows.csv, figures/)")
    return out


if __name__ == "__main__":
    main()

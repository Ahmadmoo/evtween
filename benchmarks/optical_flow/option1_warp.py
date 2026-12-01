"""Option 1: warp every method's events with the ground-truth flow and measure how sharp they become.

No network and no training. For every window between two APS frames (dt = 1 and dt = 4) of the test
sequences, and for the real events and every generated event stream in data_test_evt/<dataset>/<split>/:
  1. keep the events at pixels with valid ground truth inside the evaluation region (flow_gt.region);
  2. move each event back to the window start along the ground-truth flow, in proportion to how far into the
     window it fired:  x' = x - u(x) (t - t0) / (t1 - t0)   (Image of Warped Events, IWE; bilinear voting);
  3. FWL = var(warped image) / var(unwarped image) over the evaluation region (Flow Warp Loss, Stoffregen et
     al. 2020), both images blurred by about 1 px first (bilinear voting otherwise penalizes warped events in
     sparse windows). Higher = sharper after motion compensation = event timing more consistent with the true
     motion;
  4. same-count FWL: every source (real included) randomly thinned to the smallest event count among the
     sources in that window, then FWL again -- so a method is not favoured for simply making more events;
  5. similarity to real: correlation between the method's and the real warped image (lightly blurred), i.e.
     whether, after motion compensation, the method's events sit on the same edges as the real ones;
  6. share of the real camera's sharpening gain: (FWL - 1) of the method / (FWL - 1) of the real events, per
     sequence (FWL stays close to 1, so ratios of FWL itself hide large differences); left empty when the real
     gain is below 0.02, which happens when there is too little motion in the window (typically dt = 1);
  7. timing within frame intervals: share of each source's events in each tenth of the interval between two
     APS frames, and distinct timestamps per event (e.g. 0 when every event of a frame carries the frame time).
Precedent: warped-event contrast with known flow was used to choose between ESIM, V2E and DVS-Voltmeter
streams in "Learning Efficient Meshflow and Optical Flow from Event Cameras" (2025); FWL is Stoffregen et al.'s
metric (normally applied to predicted flow; here the flow is fixed and the events vary).

Output: reports/optical_flow/option1_warp/<dataset>/<split>/<time>/
  windows.csv   one row per window and source
  summary.csv   per dt, sequence and method (and the mean over sequences): mean / std over windows, the mean
                per-window ratio to real (*_vs_real) and the share of the real sharpening gain (gain_share*)
  timing.csv    per sequence and source: events per tenth of the frame interval, distinct timestamps
  ci.csv        paired 95 % intervals of per-window differences between sources (fwl_same_count,
                similarity_to_real), block bootstrap over consecutive windows (flow_stats.py)
  figures/      the same sample windows for every source: APS frame, ground-truth flow, events before and
                after warping
  config.json

Examples:
  python benchmarks/optical_flow/option1_warp.py mvsec
  python benchmarks/optical_flow/option1_warp.py mvsec --methods fracevent evtween_v8.4_student --stride 4
  python benchmarks/optical_flow/option1_warp.py --resummarize reports/optical_flow/option1_warp/mvsec/test/<time>
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flow_gt  # noqa: E402
import flow_stats  # noqa: E402

PROJECT = HERE.parents[1]
REAL = "real"
MIN_EVENTS = 50  # fewer usable events in a window: no score for that source
MIN_REAL_GAIN = 0.02  # real FWL - 1 below this: too little motion for a gain share
TENTHS = [f"tenth_{i}" for i in range(1, 11)]


# ------------------------------------------------------------------------------------------- event images

def splat(x, y, h, w):
    """Bilinear voting of (sub-pixel) event positions into an (h, w) count image."""
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    img = np.zeros(h * w, np.float64)
    for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        img += np.bincount(yi[ok] * w + xi[ok], weights=wt[ok], minlength=h * w)
    return img.reshape(h, w)


def blur(img):
    """Separable [1 4 6 4 1] / 16 blur (about 1 px), zero padding."""
    k = np.array([1, 4, 6, 4, 1], np.float64) / 16
    out = img
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (2, 2)
        p = np.pad(out, pad)
        n = out.shape[axis]
        out = sum(k[i] * np.take(p, np.arange(i, i + n), axis=axis) for i in range(5))
    return out


def images(t, x, y, u, v, t0, t1, h, w):
    """Unwarped and warped event images of one window (events already restricted to valid pixels)."""
    frac = (t - t0) / (t1 - t0)
    xw = x - u[y, x] * frac
    yw = y - v[y, x] * frac
    return splat(x.astype(np.float64), y.astype(np.float64), h, w), splat(xw, yw, h, w)


def fwl(unwarped, warped, mask):
    """var(warped) / var(unwarped) over mask, both images blurred by about 1 px first: warped events land
    between pixels and are spread over four by bilinear voting while unwarped ones sit on whole pixels, so
    without the blur sparse windows would look less sharp after warping than they are (the usual smoothing of
    the image of warped events in contrast maximization)."""
    unwarped, warped = blur(unwarped), blur(warped)
    a = unwarped[mask].var()
    return float(warped[mask].var() / a) if a > 0 else np.nan


def ncc(a, b, mask):
    a, b = a[mask] - a[mask].mean(), b[mask] - b[mask].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def window_seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


# ------------------------------------------------------------------------------------------- inputs

def find_sources(root, methods=None, sequences=None):
    """{sequence: {source: path or None (real)}} and the method list."""
    methods = methods or sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    missing = [m for m in methods if not (root / m).is_dir()]
    if missing:
        raise FileNotFoundError(f"No events for {missing} under {root}")
    seqs = sorted({s.name for m in methods for s in (root / m).iterdir() if (s / "events.npz").is_file()})
    if sequences:
        seqs = [s for s in seqs if s in set(sequences)]
    if not seqs:
        raise FileNotFoundError(f"No events.npz under {root}")
    out = {}
    for seq in seqs:
        out[seq] = {REAL: None}
        for m in methods:
            path = root / m / seq / "events.npz"
            if path.is_file():
                out[seq][m] = path
    return out, methods


def load_events(path, source_folder, lo, hi):
    """(t, x, y) of one source between lo and hi seconds from the first frame (sorted by t)."""
    if path is None:  # real events of the prepared sequence (same clock: 0 = first frame)
        t_all = np.load(source_folder / "ev_t.npy", mmap_mode="r")
        a, b = np.searchsorted(t_all, [lo, hi])
        return (np.asarray(t_all[a:b], np.float64),
                *(np.asarray(np.load(source_folder / f"ev_{k}.npy", mmap_mode="r")[a:b], np.int64) for k in "xy"))
    with np.load(path, allow_pickle=False) as z:
        t = z["t"]
        a, b = np.searchsorted(t, [lo, hi])
        t = np.asarray(t[a:b], np.float64)
        x = np.asarray(z["x"][a:b], np.int64)
        y = np.asarray(z["y"][a:b], np.int64)
    return t, x, y


# ------------------------------------------------------------------------------------------- one sequence

def run_sequence(job):
    seq, paths, cfg = job["sequence"], job["paths"], job["config"]
    start = time.monotonic()
    meta_folder = next(p.parent for p in paths.values() if p is not None)
    source = Path(json.loads((meta_folder / "input.json").read_text())["source"])
    frame_abs, info, gt_path = flow_gt.sequence_files(source)
    if not gt_path.is_file():
        return dict(sequence=seq, rows=[], note=f"no ground-truth flow file {gt_path}")
    gt = flow_gt.GroundTruth(gt_path)
    origin = frame_abs[0]
    # event clock: exact frame times from frame_ts.npy (0 = first frame). Rebuilding them from the MVSEC
    # clock (~1.5e9 s, float64 step ~0.24 us) would move events stamped exactly at a frame time (e.g. evis_core)
    # into the previous window; the absolute times are only used to look up the ground truth.
    frame_rel = np.load(source / "frame_ts.npy").astype(np.float64)
    frame_rel = frame_rel - frame_rel[0]
    h, w = gt.shape
    region = flow_gt.region(h, w, seq, crop=cfg["crop"])
    intervals = {k: tuple(v) for k, v in cfg["intervals"].items()}
    wins = {dt: flow_gt.windows(seq, frame_abs, gt, dt, cfg["stride"], intervals) for dt in cfg["dts"]}
    if cfg["max_windows"]:
        wins = {dt: ws[:cfg["max_windows"]] for dt, ws in wins.items()}
    all_w = [w_ for ws in wins.values() for w_ in ws]
    if not all_w:
        return dict(sequence=seq, rows=[], note="no window inside the ground truth")
    lo = min(frame_rel[k] for k, _, _ in all_w)
    hi = max(frame_rel[min(k + max(wins), len(frame_rel) - 1)] for k, _, _ in all_w)
    sources = [REAL] + [m for m in cfg["methods"] if m in paths]
    events = {s: load_events(paths.get(s), source, lo, hi) for s in sources}
    timing = []
    for s in sources:
        t = events[s][0]
        if not len(t):
            continue
        k = np.clip(np.searchsorted(frame_rel, t, side="right") - 1, 0, len(frame_rel) - 2)
        phase = (t - frame_rel[k]) / (frame_rel[k + 1] - frame_rel[k])
        hist = np.histogram(phase, bins=10, range=(0, 1))[0]
        n_unique = len(np.unique(t))
        timing.append(dict(sequence=seq, source=s, events=len(t), unique_timestamps=n_unique,
                           unique_per_event=n_unique / len(t),
                           **{name: 100 * c / max(hist.sum(), 1) for name, c in zip(TENTHS, hist)}))
    rng = np.random.default_rng(window_seed(cfg["seed"], seq))
    samples = set()
    if cfg["samples"] and wins.get(1):
        pick = rng.choice(len(wins[1]), size=min(cfg["samples"], len(wins[1])), replace=False)
        samples = {wins[1][i][0] for i in pick}
    frames = sorted((source / "frames").glob("*.png"))
    rows = []
    for dt, ws in wins.items():
        for k, t0, t1 in ws:
            u, v = gt.between(t0, t1)
            ok = flow_gt.valid_flow(u, v) & region
            if ok.sum() < 100:
                continue
            u0, v0 = np.where(ok, u, 0).astype(np.float64), np.where(ok, v, 0).astype(np.float64)
            r0, r1 = frame_rel[k], frame_rel[k + dt]
            per = {}
            for s in sources:
                t, x, y = events[s]
                a, b = np.searchsorted(t, [r0, r1])
                keep = ok[y[a:b], x[a:b]]
                per[s] = (t[a:b][keep] - r0, x[a:b][keep], y[a:b][keep])
            counts = {s: len(per[s][0]) for s in sources}
            same_n = min(counts.values())
            imgs = {}
            for s in sources:
                tt, xx, yy = per[s]
                row = dict(sequence=seq, dt=dt, frame=k, t0=t0, t1=t1, window_ms=(t1 - t0) * 1e3,
                           source=s, events=counts[s], valid_px=int(ok.sum()), same_count_n=same_n)
                if counts[s] >= MIN_EVENTS:
                    un, wa = images(tt, xx, yy, u0, v0, 0.0, r1 - r0, h, w)
                    imgs[s] = (un, wa)
                    row["fwl"] = fwl(un, wa, region)
                    if same_n >= MIN_EVENTS:
                        sub = np.sort(np.random.default_rng(window_seed(cfg["seed"], seq, dt, k, s)).choice(
                            counts[s], size=same_n, replace=False))
                        un2, wa2 = images(tt[sub], xx[sub], yy[sub], u0, v0, 0.0, r1 - r0, h, w)
                        row["fwl_same_count"] = fwl(un2, wa2, region)
                rows.append(row)
            if REAL in imgs:
                ref = blur(imgs[REAL][1])
                for r in rows[-len(sources):]:
                    if r["source"] != REAL and r["source"] in imgs:
                        r["similarity_to_real"] = ncc(blur(imgs[r["source"]][1]), ref, region)
            if dt == 1 and k in samples and frames:
                draw_sample(cfg["figures"], seq, k, t0, t1, frames[k], u, v, ok, region, imgs, counts,
                            {r["source"]: r for r in rows[-len(sources):]}, sources, cfg["tile_width"])
    return dict(sequence=seq, rows=rows, timing=timing, seconds=round(time.monotonic() - start, 1),
                windows={dt: len(ws) for dt, ws in wins.items()}, ground_truth=str(gt_path))


# ------------------------------------------------------------------------------------------- figures

def to_tile(img, region, scale=None):
    """Event-count image -> grayscale tile (white = many events), outside the region dimmed."""
    vals = img[region]
    scale = scale or (np.percentile(vals[vals > 0], 99) if (vals > 0).any() else 1.0)
    g = np.clip(img / max(scale, 1e-9), 0, 1) * 255
    rgb = np.repeat(g[..., None], 3, -1)
    rgb[~region] *= 0.35
    return Image.fromarray(rgb.astype(np.uint8))


def draw_sample(folder, seq, k, t0, t1, frame_path, u, v, ok, region, imgs, counts, rows, sources, width):
    tiles = [[("APS frame", f"frame {k}", f"{(t1 - t0) * 1e3:.1f} ms window"), Image.open(frame_path).convert("RGB")],
             [("ground-truth flow", "(hue = direction)", f"{int(ok.sum())} valid px"),
              Image.fromarray(flow_gt.flow_to_color(u, v, ok))]]
    columns = [tiles]
    for s in sources:
        if s not in imgs:
            columns.append([[(s, f"{counts[s]} events", "too few"), Image.new("RGB", (8, 6))]] * 2)
            continue
        r = rows[s]
        un, wa = imgs[s]
        columns.append([[(s, f"before warping, {counts[s]} ev", ""), to_tile(un, region)],
                        [(s, f"warped: FWL {r.get('fwl', np.nan):.2f}",
                          f"same-count {r.get('fwl_same_count', np.nan):.2f}"
                          + (f", sim {r['similarity_to_real']:.2f}" if "similarity_to_real" in r else "")),
                         to_tile(wa, region)]])
    th = int(round(260 * width / 346))
    cap, top = 46, 24
    canvas = Image.new("RGB", (4 + len(columns) * (width + 4), top + 2 * (th + cap)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f"Option 1 - {seq}, frames {k}..{k + 1}: events before and after warping with the "
                      f"ground-truth flow (white = many events)", fill="black")
    for c, col in enumerate(columns):
        for r_, (lines, im) in enumerate(col):
            x0, y0 = 4 + c * (width + 4), top + r_ * (th + cap)
            canvas.paste(im.resize((width, th), Image.Resampling.NEAREST), (x0, y0))
            for j, line in enumerate(lines):
                draw.text((x0, y0 + th + 2 + 14 * j), str(line), fill="black")
    folder.mkdir(parents=True, exist_ok=True)
    canvas.save(folder / f"{seq}_{k:06d}.png")


# ------------------------------------------------------------------------------------------- summary

METRICS = ("fwl", "fwl_same_count", "similarity_to_real", "events")


def summarize(run_dir):
    """summary.csv from windows.csv (per dt, sequence, method; plus the mean over sequences)."""
    import pandas as pd
    run_dir = Path(run_dir)
    df = pd.read_csv(run_dir / "windows.csv")
    real = df[df.source == REAL].set_index(["sequence", "dt", "frame"])
    for m in ("fwl", "fwl_same_count", "events"):
        if m in df:
            ref = real[m].reindex(pd.MultiIndex.from_frame(df[["sequence", "dt", "frame"]])).to_numpy()
            df[f"{m}_vs_real"] = df[m].to_numpy() / ref
    cols = [c for c in (*METRICS, "fwl_vs_real", "fwl_same_count_vs_real", "events_vs_real") if c in df]
    g = df.groupby(["dt", "sequence", "source"], sort=False)
    per = g[cols].agg(["mean", "std"])
    per.columns = [f"{a}_{b}" for a, b in per.columns]
    per.insert(0, "windows", g.size())
    per = per.reset_index()
    # sharpening gain (FWL - 1) and its share of the real camera's gain, per sequence
    real_rows = per[per.source == REAL].set_index(["dt", "sequence"])
    key = pd.MultiIndex.from_frame(per[["dt", "sequence"]])
    derived = []
    for base, name in (("fwl", "gain_share"), ("fwl_same_count", "gain_share_same_count")):
        if f"{base}_mean" not in per:
            continue
        gain = per[f"{base}_mean"] - 1
        ref = (real_rows[f"{base}_mean"] - 1).reindex(key).to_numpy()
        per[f"{base}_gain_mean"] = gain
        per[f"{name}_mean"] = np.where(ref >= MIN_REAL_GAIN, gain / np.where(ref == 0, 1, ref), np.nan)
        derived += [f"{base}_gain", name]
    cols = cols + derived
    # mean over sequences (each sequence weighted equally), std over sequences
    means = per.groupby(["dt", "source"], sort=False)[[f"{c}_mean" for c in cols]].agg(["mean", "std"])
    means.columns = [a if b == "mean" else a.replace("_mean", "_std") for a, b in means.columns]
    means = means.reset_index()
    means.insert(1, "sequence", "mean over sequences")
    means.insert(3, "windows", per.groupby(["dt", "source"], sort=False)["windows"].sum().to_numpy())
    out = pd.concat([per, means], ignore_index=True)
    order = {s: i for i, s in enumerate(dict.fromkeys([REAL, *df.source]))}
    out = out.sort_values(["dt", "sequence", "source"], key=lambda c: c.map(order) if c.name == "source" else c)
    out.to_csv(run_dir / "summary.csv", index=False)
    # paired confidence intervals between sources (block bootstrap over consecutive windows)
    ci = [flow_stats.paired_intervals(df, m, "dt", ["frame"], "frame") for m in ("fwl_same_count", "similarity_to_real")
          if m in df]
    pd.concat(ci, ignore_index=True).rename(columns={"group": "dt"}).to_csv(run_dir / "ci.csv", index=False)
    return out


def print_summary(summary):
    import pandas as pd
    view = summary[summary.sequence == "mean over sequences"]
    cols = [c for c in ("gain_share_same_count_mean", "gain_share_mean", "fwl_same_count_mean", "fwl_mean",
                        "similarity_to_real_mean", "events_vs_real_mean") if c in view]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(view.set_index(["dt", "source"])[cols].round(3).to_string())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", nargs="?", default="mvsec")
    p.add_argument("--split", default="test")
    p.add_argument("--methods", nargs="+", help="Default: every method folder found (real is always included)")
    p.add_argument("--sequences", nargs="+")
    p.add_argument("--events-root", help="Default: data_test_evt/<dataset>/<split>")
    p.add_argument("--dts", nargs="+", type=int, default=[1, 4, 8],
                   help="Window lengths in APS frames (dt = 8: more motion per window, a clearer signal)")
    p.add_argument("--stride", type=int, default=1, help="Use every n-th window (1 = all)")
    p.add_argument("--max-windows", type=int, default=0, help="At most this many windows per sequence and dt (0 = all)")
    p.add_argument("--interval", nargs="*", metavar="SEQ=START:FRAMES",
                   help="Evaluation section (s from the first frame : frames); default outdoor_day1=222.4:800")
    p.add_argument("--no-crop", dest="crop", action="store_false", help="Score the whole image, not the 256 x 256 crop")
    p.add_argument("--samples", type=int, default=4, help="Figure windows per sequence (dt = 1)")
    p.add_argument("--tile-width", type=int, default=240)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4, help="Sequences processed in parallel")
    p.add_argument("--out", help="Report folder")
    p.add_argument("--resummarize", metavar="RUN_DIR",
                   help="Only rebuild summary.csv of an existing run from its windows.csv (e.g. after an update)")
    args = p.parse_args(argv)
    if args.resummarize:
        out = Path(args.resummarize)
        print_summary(summarize(out))
        print(f"Report: {out} (summary.csv rebuilt)")
        return out

    root = Path(args.events_root) if args.events_root else PROJECT / "data_test_evt" / args.dataset / args.split
    if not root.is_dir():
        raise FileNotFoundError(f"No generated events at {root}")
    seqs, methods = find_sources(root, args.methods, args.sequences)
    intervals = dict(flow_gt.INTERVALS)
    for item in args.interval or []:
        name, _, rng_ = item.partition("=")
        a, _, b = rng_.partition(":")
        intervals[name] = (float(a), int(b))
    out = Path(args.out) if args.out else (PROJECT / "reports" / "optical_flow" / "option1_warp" / args.dataset /
                                           args.split / datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(methods=methods, dts=args.dts, stride=args.stride, max_windows=args.max_windows,
               intervals={k: list(v) for k, v in intervals.items()}, crop=args.crop, samples=args.samples,
               tile_width=args.tile_width, seed=args.seed, figures=out / "figures")
    (out / "config.json").write_text(json.dumps(dict(
        cfg, figures=str(cfg["figures"]), option="Option 1: warp with ground-truth flow", dataset=args.dataset,
        split=args.split, events_root=str(root), sequences=sorted(seqs), min_events=MIN_EVENTS,
        time=datetime.now().isoformat(timespec="seconds")), indent=2))
    jobs = [dict(sequence=s, paths=paths, config=cfg) for s, paths in seqs.items()]
    rows, notes, timing = [], [], []
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(args.workers, len(jobs))) as pool:
            results = list(pool.map(run_sequence, jobs))
    else:
        results = [run_sequence(j) for j in jobs]
    for res in results:
        rows += res["rows"]
        timing += res.get("timing", [])
        msg = res.get("note") or f"{res['windows']} windows in {res['seconds']} s"
        notes.append(f"{res['sequence']}: {msg}")
        print(f"{res['sequence']}: {msg}", flush=True)
    if not rows:
        raise SystemExit("No windows scored:\n  " + "\n  ".join(notes))
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "windows.csv", index=False)
    if timing:
        tdf = pd.DataFrame(timing)
        tdf.to_csv(out / "timing.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_columns", 30):
            print("Timing within frame intervals (% of events per tenth, mean over sequences):")
            print(tdf.groupby("source", sort=False)[["unique_per_event", *TENTHS]].mean().round(2).to_string())
    print_summary(summarize(out))
    print(f"Report: {out} (summary.csv, windows.csv, timing.csv, figures/)")
    return out


if __name__ == "__main__":
    main()

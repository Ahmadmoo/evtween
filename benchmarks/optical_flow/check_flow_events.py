"""Sanity check of generated MVSEC events before any flow evaluation or training.

For every method in data_test_evt/<dataset>/<split>/<method>/<sequence>/events.npz and for the real events
(the sequence's ev_*.npy), writes to reports/optical_flow/check_events/<dataset>/<split>/<time>/:
  sanity.csv      per method and sequence: events, events / real, event rate, events per pixel per second,
                  ON fraction, and per window length (dt = 1 and dt = 4 frames by default) the median / 5th /
                  95th percentile events per window, share of empty windows, and the correlation of the
                  per-window event counts with the real ones (does activity rise and fall at the same times?)
  per_method.csv  the same per method (events summed over sequences; window numbers as medians)
  samples/*.png   the same random windows for every method: APS frame, real events, each method's events
                  (red ON, blue OFF), counts under each tile
Methods are loaded one at a time, so long sequences (outdoor_day2) fit in memory.

Reference (FracEvent, Supplementary Sec. F, outdoor_day2 training events): real 466.41M, FracEvent 446.77M,
DVS-Voltmeter 535.01M, v2e about 4.25x real, ESIM about 11.85x real.

Example:
  python benchmarks/optical_flow/check_flow_events.py mvsec test
  python benchmarks/optical_flow/check_flow_events.py mvsec train --methods v2e fracevent evtween_v8.2_student
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REAL = "real"


def sequence_source(folder):
    """Frames, frame times (0 = first frame) and metadata for one output folder (via its input.json)."""
    meta = json.loads((folder / "input.json").read_text())
    src = Path(meta["source"])
    frames = sorted((src / "frames").glob("*.png"))
    ts = np.load(src / "frame_ts.npy").astype(np.float64)
    return src, frames, ts - ts[0], meta


def load(path, keys):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in keys}


def load_real(src, times, keys):
    """Real events on the same clock as the generated ones (0 = first frame), up to the last frame."""
    ts0 = float(np.load(src / "frame_ts.npy")[0])
    t = np.load(src / "ev_t.npy", mmap_mode="r")
    a, b = np.searchsorted(t, [ts0, ts0 + times[-1]])
    out = {k: np.asarray(np.load(src / f"ev_{k}.npy", mmap_mode="r")[a:b]) for k in keys}
    if "t" in out:
        out["t"] = out["t"].astype(np.float64) - ts0
    return out


def window_counts(t, times, spacing):
    """Events in [times[k - s], times[k]) for every k >= s."""
    cuts = np.searchsorted(t, times)
    return cuts[spacing:] - cuts[:-spacing]


def event_image(x, y, p, width, height):
    """Red = ON, blue = OFF on dark gray; brightness grows with the count per pixel."""
    img = np.full((height, width, 3), 40, np.float32)
    if len(x):
        on = np.zeros((height, width), np.float32)
        off = np.zeros((height, width), np.float32)
        np.add.at(on, (y[p > 0], x[p > 0]), 1)
        np.add.at(off, (y[p <= 0], x[p <= 0]), 1)
        both = np.maximum(on, off)
        scale = max(np.percentile(both[both > 0], 99), 1.0)
        img[..., 0] += np.clip(on / scale, 0, 1) * 215
        img[..., 2] += np.clip(off / scale, 0, 1) * 215
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def sheet(path, title, tiles, width):
    """One row of tiles with up to three caption lines under each."""
    if not tiles:
        return
    scaled = []
    for lines, im in tiles:
        im = im.convert("RGB")
        h = int(round(im.height * width / im.width))
        scaled.append((lines, im.resize((width, h), Image.Resampling.NEAREST)))
    th = max(im.height for _, im in scaled)
    cap, top = 14 * 3 + 6, 22
    canvas = Image.new("RGB", (width * len(scaled) + 4 * (len(scaled) + 1), top + th + cap), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), title, fill="black")
    for i, (lines, im) in enumerate(scaled):
        x0 = 4 + i * (width + 4)
        canvas.paste(im, (x0, top))
        for j, line in enumerate(lines[:3]):
            draw.text((x0, top + th + 3 + 14 * j), str(line), fill="black")
    canvas.save(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", nargs="?", default="mvsec")
    p.add_argument("split", nargs="?", default="test", choices=("train", "test"))
    p.add_argument("--methods", nargs="+", help="Default: every method folder found")
    p.add_argument("--sequences", nargs="+", help="Default: every sequence found")
    p.add_argument("--events-root", help="Default: data_test_evt/<dataset>/<split>")
    p.add_argument("--spacings", nargs="+", type=int, default=[1, 4], help="Window lengths in frames (dt)")
    p.add_argument("--samples", type=int, default=8, help="Random windows drawn (same for every method)")
    p.add_argument("--sample-spacing", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tile-width", type=int, default=260)
    p.add_argument("--out", help="Report folder")
    args = p.parse_args(argv)

    root = Path(args.events_root) if args.events_root else PROJECT / "data_test_evt" / args.dataset / args.split
    if not root.is_dir():
        raise FileNotFoundError(f"No generated events at {root}")
    methods = args.methods or sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    missing = [m for m in methods if not (root / m).is_dir()]
    if missing:
        raise FileNotFoundError(f"No events for {missing} under {root}")
    seqs = sorted({s.name for m in methods for s in (root / m).iterdir() if (s / "events.npz").is_file()})
    if args.sequences:
        seqs = [s for s in seqs if s in set(args.sequences)]
    if not seqs:
        raise FileNotFoundError(f"No events.npz under {root}")
    out = Path(args.out) if args.out else (PROJECT / "reports" / "optical_flow" / "check_events" / args.dataset /
                                           args.split / datetime.now().strftime("%Y%m%d-%H%M%S"))
    (out / "samples").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    rows, picks = [], {}
    for seq in seqs:
        folder = next(root / m / seq for m in methods if (root / m / seq / "events.npz").is_file())
        src, frames, times, meta = sequence_source(folder)
        w, h = meta["width"], meta["height"]
        s = args.sample_spacing
        picks[seq] = [] if len(times) <= s else [int(k) for k in rng.integers(s, len(times), size=args.samples)]
        tiles = {k: [(["APS frame", f"frame {k}", f"{(times[k] - times[k - s]) * 1e3:.1f} ms window"],
                      Image.open(frames[k]))] for k in picks[seq]}
        real_counts, real_n = {}, None
        for method in [REAL, *methods]:
            path = root / method / seq / "events.npz"
            if method != REAL and not path.is_file():
                rows.append(dict(method=method, sequence=seq, status="missing"))
                continue
            keys = ("t", "p") + (("x", "y") if picks[seq] else ())
            try:
                ev = load_real(src, times, keys) if method == REAL else load(path, keys)
            except FileNotFoundError:
                rows.append(dict(method=method, sequence=seq, status="no real events"))
                continue
            n, dur = int(ev["t"].size), float(times[-1])
            row = dict(method=method, sequence=seq, status="ok", frames=len(times), duration_s=round(dur, 3),
                       events=n, events_vs_real=(n / real_n) if real_n else (1.0 if method == REAL else np.nan),
                       rate_mev_s=n / dur / 1e6, ev_per_px_s=n / dur / (w * h),
                       on_fraction=float((ev["p"] > 0).mean()) if n else np.nan)
            for sp in args.spacings:
                if sp >= len(times):
                    continue
                c = window_counts(ev["t"], times, sp)
                row[f"dt{sp}_median"] = float(np.median(c))
                row[f"dt{sp}_p5"] = float(np.percentile(c, 5))
                row[f"dt{sp}_p95"] = float(np.percentile(c, 95))
                row[f"dt{sp}_empty_pct"] = float(100 * (c == 0).mean())
                if method == REAL:
                    real_counts[sp] = c
                elif sp in real_counts and c.std() > 0 and real_counts[sp].std() > 0:
                    row[f"dt{sp}_corr_real"] = float(np.corrcoef(c, real_counts[sp])[0, 1])
            if method == REAL:
                real_n = n
            for k in picks[seq]:
                a, b = np.searchsorted(ev["t"], [times[k - s], times[k]])
                on = int((ev["p"][a:b] > 0).sum())
                tiles[k].append(([method, f"{b - a} events", f"ON {on} / OFF {b - a - on}"],
                                 event_image(ev["x"][a:b], ev["y"][a:b], ev["p"][a:b], w, h)))
            rows.append(row)
            print(f"{seq}/{method}: {n:,} events", flush=True)
            del ev
        for i, k in enumerate(picks[seq]):
            sheet(out / "samples" / f"{seq}_{i:02d}_{k:06d}.png",
                  f"{args.dataset}/{args.split}/{seq}: events in frames {k - s}..{k} (red ON, blue OFF)",
                  tiles[k], args.tile_width)

    cols = list(dict.fromkeys(k for row in rows for k in row))
    with (out / "sanity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, restval="")
        writer.writeheader()
        writer.writerows(rows)
    import pandas as pd
    df = pd.DataFrame([r for r in rows if r.get("status") == "ok"])
    agg = {"events": "sum", "duration_s": "sum", "on_fraction": "mean"}
    agg.update({c: "median" for c in df.columns if c.startswith("dt") and not c.endswith("_empty_pct")})
    agg.update({c: "mean" for c in df.columns if c.endswith("_empty_pct")})
    per = df.groupby("method", sort=False).agg(agg)
    real_total = per.loc[REAL, "events"] if REAL in per.index else np.nan
    per.insert(1, "events_vs_real", per["events"] / real_total)
    per.insert(3, "rate_mev_s", per["events"] / per["duration_s"] / 1e6)
    per.to_csv(out / "per_method.csv")
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(per.round(3).to_string())
    print(f"Report: {out} (sanity.csv, per_method.csv, samples/)")
    return out


if __name__ == "__main__":
    main()

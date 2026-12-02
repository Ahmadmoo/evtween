"""Option 3a: the EV-FlowNet trained on real MVSEC events, frozen, run on every method's test events.

Step 1 (gate): train FracEvent's real-event control with train_evflownet.py --source real (FracEvent released no
weights), then score it here on the REAL test events with FracEvent's protocol; it should come close to their
"Real MVSEC" row (Table 5): AEE 0.55 / 1.03 / 1.60 / 1.48 at dt = 1 (mean 1.17) and 1.53 / 3.14 / 5.49 / 4.52
at dt = 4 (mean 3.67) on outdoor_day1 / indoor_flying1-3.
Step 2 (Option 3a): the same frozen model on every method's events of the same windows. Like Option 2 with
E-RAFT, but at FracEvent's two settings (dt = 1 and dt = 4) and with the network of FracEvent's training stage.

Protocol (EV-FlowNet's released test code, FracEvent Supplement F):
  * windows between APS frames k and k + dt for every k (dt = 1 and 4); outdoor_day1 on its official section
    (800 frames from 222.4 s), indoor_flying1-3 wherever ground truth exists;
  * full-frame event image (ON / OFF counts, latest ON / OFF timestamps), central 256 x 256 crop, full-resolution
    output flow; ground truth scaled / chained to the window as EV-FlowNet does (flow_gt.py);
  * AEE over pixels with valid ground truth (finite, non-zero) AND at least one input event, outdoor rows of the
    crop below 190 (car hood) left out; outliers: error > 3 px and > 5 % of the flow (FracEvent).
Scores per window and source:
  * epe_own / outlier_own: at the pixels of the source's own events (EV-FlowNet's protocol; the gate uses it);
  * epe_real / outlier_real: at the pixels where the REAL events fire (the same pixels for every method: the
    main comparison); epe_dense / outlier_dense: at every pixel with valid ground truth;
  * epe_to_real: mean distance between the flow predicted from the method's events and from the real events
    over the scored region (no ground truth needed); epe_to_real_events: the same at the real events' pixels;
  * zero_flow: the error of predicting no motion (a floor every source should beat).
--same-count: each method's events of a window are randomly thinned to the real event count (the real events
are untouched), so event density neither helps nor hurts. Run it as a second run.
Confidence intervals (ci.csv): paired per-window differences between sources, block bootstrap (flow_stats.py).

Output: reports/optical_flow/option3a_evflownet/<dataset>/<split>/<time>[-same-count]/
  windows.csv, summary.csv, gate.csv, ci.csv, figures/, config.json

Examples:
  python benchmarks/optical_flow/option3a_evflownet.py mvsec --methods real            # gate only
  python benchmarks/optical_flow/option3a_evflownet.py mvsec                           # every method, dt = 1 and 4
  python benchmarks/optical_flow/option3a_evflownet.py mvsec --same-count
  python benchmarks/optical_flow/option3a_evflownet.py mvsec --methods evtween_v9_student --dts 1
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evflownet_data as data  # noqa: E402
import flow_gt  # noqa: E402
import flow_stats  # noqa: E402
from option2_eraft import flow_metrics  # noqa: E402

REAL, ZERO = data.REAL, "zero_flow"
H, W, CROP, TOP, LEFT = data.H, data.W, data.CROP, data.TOP, data.LEFT
# FracEvent Table 5, "Real MVSEC" (real-event control): (AEE, outlier %) per sequence, and their mean
FRACEVENT_REAL = {
    1: {"outdoor_day1": (0.55, 0.4), "indoor_flying1": (1.03, 2.2), "indoor_flying2": (1.60, 13.4),
        "indoor_flying3": (1.48, 11.3), "mean over sequences": (1.17, 6.8)},
    4: {"outdoor_day1": (1.53, 12.0), "indoor_flying1": (3.14, 37.1), "indoor_flying2": (5.49, 53.5),
        "indoor_flying3": (4.52, 47.8), "mean over sequences": (3.67, 37.6)},
}
METRICS = ("epe_own", "outlier_own", "epe_real", "outlier_real", "epe_dense", "outlier_dense",
           "epe_to_real", "epe_to_real_events", "events")


def default_checkpoint(dataset):
    return data.PROJECT / "reports" / "optical_flow" / "evflownet" / dataset / REAL / "seed0" / "final.pt"


def find_streams(dataset, split, ev_root, data_root, methods, sequences):
    """[(sequence, prepared folder, {source: Stream})] and the method list (real is always included)."""
    if methods == ["real"]:
        methods = []
    elif not methods:
        methods = sorted(d.name for d in ev_root.iterdir() if d.is_dir() and not d.name.startswith(".")) \
            if ev_root.is_dir() else []
    missing = [m for m in methods if not (ev_root / m).is_dir()]
    if missing:
        raise FileNotFoundError(f"No events for {missing} under {ev_root}")
    out = []
    for folder in data.prepared_sequences(dataset, split, data_root):
        if sequences and folder.name not in sequences:
            continue
        streams = {REAL: data.Stream(folder)}
        for m in methods:
            npz = ev_root / m / folder.name / "events.npz"
            if npz.is_file():
                streams[m] = data.Stream(data.npz_to_npy(npz))
        out.append((folder.name, folder, streams))
    if not out:
        raise FileNotFoundError(f"No prepared {split} sequences{' among ' + str(sequences) if sequences else ''}")
    return out, methods


def cut_window(streams, t0, t1, same_count, key):
    """{source: (x, y, time value, on)} of one window; methods thinned to the real count with --same-count."""
    raw = {s: st.cut(t0, t1) for s, st in streams.items()}
    n_real = len(raw[REAL][0])
    out = {}
    for s, (t, x, y, on) in raw.items():
        if same_count and s != REAL:
            t, x, y, on = data.thin((t, x, y, on), n_real, (*key, s))
        out[s] = (x, y, data.normalize_times(t, t0), on)
    return out


def crop(a):
    return a[..., TOP:TOP + CROP, LEFT:LEFT + CROP]


def own_mask(x, y):
    m = np.zeros((H, W), bool)
    m[y, x] = True
    return crop(m)


def prepare(job):
    """CPU side of one window: ground truth, masks and every source's events."""
    seq, dt, k, t0_abs, t1_abs, frame_rel, gt, streams, region, cfg = job
    u, v = gt.between(t0_abs, t1_abs)
    gtc = crop(np.stack([u, v]))
    valid = crop(flow_gt.valid_flow(u, v)) & region
    ev = cut_window(streams, frame_rel[k], frame_rel[k + dt], cfg["same_count"], (seq, dt, k, cfg["seed"]))
    return dict(seq=seq, dt=dt, k=k, gt=gtc, valid=valid, region=region, events=ev,
                masks={s: own_mask(x, y) for s, (x, y, _, _) in ev.items()})


def score(win, preds):
    """Rows (one per source + zero flow) of one window from its predictions {source: (2, CROP, CROP)}."""
    valid, region, real_mask = win["valid"], win["region"], win["masks"][REAL]
    rows = []
    zero = np.zeros_like(win["gt"])
    for s, pred in [*preds.items(), (ZERO, zero)]:
        own = win["masks"].get(s, real_mask)
        masks = dict(own=valid & own, real=valid & real_mask, dense=valid)
        n_events = len(win["events"][s][0]) if s in win["events"] else np.nan
        row = dict(dt=win["dt"], sequence=win["seq"], frame=win["k"], source=s, events=n_events,
                   **flow_metrics(pred, win["gt"], masks))
        if s != ZERO:
            d = np.hypot(*(pred - preds[REAL]))
            row["epe_to_real"] = float(d[region].mean()) if region.any() else np.nan
            row["epe_to_real_events"] = float(d[real_mask & region].mean()) if (real_mask & region).any() else np.nan
        rows.append(row)
    return rows


def draw_sample(path, folder, win, preds, tile=192):
    """APS frame | ground truth | flow from each source (same colour scale), one row."""
    u, v = win["gt"]
    ok = win["valid"]
    mag = np.hypot(u, v)[ok]
    top = float(np.percentile(mag, 95)) if mag.size else 1.0
    tiles = [("APS frame", np.repeat(crop(data.load_frame(folder, win["k"]))[..., None], 3, -1)),
             ("ground truth", flow_gt.flow_to_color(u, v, ok, top))]
    tiles += [(s, flow_gt.flow_to_color(p[0], p[1], win["region"], top)) for s, p in preds.items()]
    img = Image.new("RGB", (tile * len(tiles), tile + 22), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for i, (name, arr) in enumerate(tiles):
        img.paste(Image.fromarray(arr).resize((tile, tile), Image.NEAREST), (i * tile, 22))
        draw.text((i * tile + 4, 4), name[:28], fill=(0, 0, 0))
    img.save(path)


def run(streams_by_seq, predictor, cfg, out):
    rows = []
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    with ThreadPoolExecutor(cfg["threads"]) as pool:
        for seq, folder, streams in streams_by_seq:
            start = time.monotonic()
            frame_abs, _, gt_path = flow_gt.sequence_files(folder)
            if not gt_path.is_file():
                print(f"{seq}: no ground-truth flow file {gt_path}; skipped", flush=True)
                continue
            gt = flow_gt.GroundTruth(gt_path)
            frame_rel = data.frame_times(folder)
            region = crop(flow_gt.region(H, W, seq, crop=True))
            jobs = []
            for dt in cfg["dts"]:
                wins = flow_gt.windows(seq, frame_abs, gt, dt, cfg["stride"], cfg["intervals"])
                if cfg["max_windows"]:
                    wins = wins[:cfg["max_windows"]]
                jobs += [(seq, dt, k, t0, t1, frame_rel, gt, streams, region, cfg) for k, t0, t1 in wins]
            if not jobs:
                print(f"{seq}: no window inside the ground truth; skipped", flush=True)
                continue
            sample_keys = set()
            for dt in cfg["dts"][:1]:
                ks = [j[2] for j in jobs if j[1] == dt]
                sample_keys |= {(dt, ks[int(i)]) for i in np.linspace(0, len(ks) - 1, min(cfg["samples"], len(ks)))}
            chunks = [jobs[i:i + cfg["batch"]] for i in range(0, len(jobs), cfg["batch"])]
            nxt = pool.map(prepare, chunks[0]) if chunks else []
            for c in range(len(chunks)):
                wins_ = list(nxt)
                if c + 1 < len(chunks):  # cut the next chunk on the CPU while the GPU runs this one
                    nxt = pool.map(prepare, chunks[c + 1])
                items, owners = [], []
                for i, w in enumerate(wins_):
                    for s, (x, y, tn, on) in w["events"].items():
                        items.append(dict(x=x, y=y, t=tn, on=on))
                        owners.append((i, s))
                flows = predictor(items, H, W, TOP, LEFT, CROP)
                preds = [dict() for _ in wins_]
                for (i, s), f in zip(owners, flows):
                    preds[i][s] = f
                for res in pool.map(lambda a: score(*a), zip(wins_, preds)):
                    rows += res
                for w, pr in zip(wins_, preds):
                    if (w["dt"], w["k"]) in sample_keys:
                        draw_sample(figures / f"{seq}_dt{w['dt']}_{w['k']:06d}.png", folder, w, pr)
            print(f"{seq}: {len(jobs)} windows x {len(streams)} sources in {time.monotonic() - start:.0f} s",
                  flush=True)
    return rows


def summarize(run_dir):
    """summary.csv, gate.csv and ci.csv from windows.csv."""
    import pandas as pd
    run_dir = Path(run_dir)
    df = pd.read_csv(run_dir / "windows.csv")
    cols = [c for c in METRICS if c in df]
    g = df.groupby(["dt", "sequence", "source"], sort=False)
    per = g[cols].mean()
    per.insert(0, "windows", g.size())
    per = per.reset_index()
    real_ev = per[per.source == REAL].set_index(["dt", "sequence"])["events"]
    key = pd.MultiIndex.from_frame(per[["dt", "sequence"]])
    per["events_vs_real"] = per["events"] / real_ev.reindex(key).to_numpy()
    cols = cols + ["events_vs_real"]
    means = per.groupby(["dt", "source"], sort=False)[cols].mean().reset_index()  # every sequence weighted equally
    means.insert(1, "sequence", "mean over sequences")
    means.insert(3, "windows", per.groupby(["dt", "source"], sort=False)["windows"].sum().to_numpy())
    order = {s: i for i, s in enumerate(dict.fromkeys([REAL, *df.source, ZERO]))}
    out = pd.concat([per, means], ignore_index=True)
    out = out.sort_values(["dt", "sequence", "source"], key=lambda c: c.map(order) if c.name == "source" else c)
    out.to_csv(run_dir / "summary.csv", index=False)
    gate = []
    for _, r in out[out.source == REAL].iterrows():
        dt, seq, aee = int(r["dt"]), r["sequence"], r.get("epe_own", np.nan)
        paper = FRACEVENT_REAL.get(dt, {}).get(seq)
        gate.append(dict(dt=dt, sequence=seq, aee=aee, fracevent_aee=paper[0] if paper else np.nan,
                         outlier=r.get("outlier_own", np.nan), fracevent_outlier=paper[1] if paper else np.nan,
                         aee_ratio=aee / paper[0] if paper else np.nan, windows=r["windows"]))
    gate = pd.DataFrame(gate, columns=["dt", "sequence", "aee", "fracevent_aee", "outlier", "fracevent_outlier",
                                       "aee_ratio", "windows"])
    gate.to_csv(run_dir / "gate.csv", index=False)
    ci = [flow_stats.paired_intervals(df, m, "dt", ["frame"], "frame") for m in ("epe_real", "epe_to_real")
          if m in df and df[m].notna().any()]
    if ci:
        pd.concat(ci, ignore_index=True).rename(columns={"group": "dt"}).to_csv(run_dir / "ci.csv", index=False)
    return out, gate


def print_summary(summary, gate):
    import pandas as pd
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("Gate: real events vs FracEvent's real-event control (AEE at the events' pixels, outliers %):")
        print(gate.round(3).to_string(index=False))
        m = summary[summary.sequence == "mean over sequences"]
        cols = [c for c in ("epe_real", "outlier_real", "epe_own", "epe_to_real", "events_vs_real") if c in m]
        print("Mean over sequences:")
        print(m.set_index(["dt", "source"])[cols].round(3).to_string())


def main(argv=None, predictor_factory=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", nargs="?", default="mvsec")
    p.add_argument("--split", default="test")
    p.add_argument("--checkpoint", help="Default: reports/optical_flow/evflownet/<dataset>/real/seed0/final.pt")
    p.add_argument("--methods", nargs="+", help="Method folders to score (default: all; 'real' = real events only)")
    p.add_argument("--sequences", nargs="+")
    p.add_argument("--dts", nargs="+", type=int, default=[1, 4], help="Window lengths in APS frames")
    p.add_argument("--same-count", action="store_true", help="Thin each method to the real event count per window")
    p.add_argument("--stride", type=int, default=1, help="Use every n-th window (1 = all, as FracEvent)")
    p.add_argument("--max-windows", type=int, default=0, help="At most this many windows per sequence and dt")
    p.add_argument("--interval", nargs="*", metavar="SEQ=START:FRAMES",
                   help="Evaluation section (s from the first frame : frames); default outdoor_day1=222.4:800")
    p.add_argument("--events-root", help="Default: data_test_evt/<dataset>/<split>")
    p.add_argument("--data-root", help="Prepared MVSEC root (default $EVTWEEN_DATA/<dataset>)")
    p.add_argument("--batch", type=int, default=32, help="Windows per GPU step (x number of sources)")
    p.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4), help="CPU threads cutting windows")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--samples", type=int, default=3, help="Figure windows per sequence (first dt)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="Report folder")
    p.add_argument("--resummarize", metavar="RUN_DIR", help="Only rebuild summary.csv / gate.csv / ci.csv of a run")
    args = p.parse_args(argv)
    if args.resummarize:
        out = Path(args.resummarize)
        print_summary(*summarize(out))
        return out

    ev_root = Path(args.events_root) if args.events_root else data.events_root(args.dataset) / args.split
    streams, methods = find_streams(args.dataset, args.split, ev_root, args.data_root, args.methods, args.sequences)
    intervals = dict(flow_gt.INTERVALS)
    for item in args.interval or []:
        name, _, rng_ = item.partition("=")
        a, _, b = rng_.partition(":")
        intervals[name] = (float(a), int(b))
    ckpt = Path(args.checkpoint) if args.checkpoint else default_checkpoint(args.dataset)
    if predictor_factory is None:
        if not ckpt.is_file():
            raise FileNotFoundError(f"No checkpoint {ckpt}: train it first (train_evflownet.py --source real)")
        import evflownet
        predictor = evflownet.Predictor(ckpt, args.device)
        trained = dict(source=predictor.config.get("source"), step=predictor.step, seed=predictor.config.get("seed"))
    else:
        predictor, trained = predictor_factory(ckpt), dict(source="test", step=None, seed=None)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + ("-same-count" if args.same_count else "")
    out = Path(args.out) if args.out else (data.PROJECT / "reports" / "optical_flow" / "option3a_evflownet" /
                                           args.dataset / args.split / stamp)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(dts=args.dts, same_count=args.same_count, stride=args.stride, max_windows=args.max_windows,
               intervals=intervals, batch=args.batch, threads=args.threads, samples=args.samples, seed=args.seed)
    (out / "config.json").write_text(json.dumps(dict(
        cfg, intervals={k: list(v) for k, v in intervals.items()}, option="Option 3a: frozen real-trained EV-FlowNet",
        dataset=args.dataset, split=args.split, checkpoint=str(ckpt), trained=trained, methods=methods,
        sequences=[s for s, _, _ in streams], events_root=str(ev_root),
        time=datetime.now().isoformat(timespec="seconds")), indent=2))
    rows = run(streams, predictor, cfg, out)
    if not rows:
        raise SystemExit("No windows scored")
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "windows.csv", index=False)
    print_summary(*summarize(out))
    print(f"Report: {out} (summary.csv, gate.csv, ci.csv, windows.csv, figures/)")
    return out


if __name__ == "__main__":
    main()

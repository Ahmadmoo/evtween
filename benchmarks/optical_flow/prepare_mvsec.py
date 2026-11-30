"""MVSEC hdf5 -> the event generator's dataset layout (frames, timestamps, real events), one folder per sequence.

Input:  <src>/mvsec_raw/<seq>_data.hdf5 (download_mvsec.py)
Output: $EVTWEEN_DATA/mvsec/<split>/<seq>/          (without EVTWEEN_DATA: <lab>/evtween/data/mvsec/<split>/)
          frames/000000.png ...    left DAVIS346 APS frames, 346x260, gray stored as three equal channels
          frame_ts.npy             frame times in seconds, 0 = first kept frame
          ev_t.npy ev_x.npy ev_y.npy ev_p.npy   real left-camera events between the first and last frame,
                                   same clock as frame_ts (float64 s, int16, int16, int8 +-1), sorted by time
          prepare.json             settings, absolute time origin (MVSEC clock), counts, ground-truth flow file
Splits (FracEvent's protocol): train = outdoor_day2; test = outdoor_day1, indoor_flying1-3.

Every simulator then gets exactly the same input: the camera's own APS frames at their own times, native
resolution, no crop, no resizing and no frame interpolation (each simulator's own interpolation, if any, is
part of that simulator). Frames whose timestamp does not increase are dropped (counted in prepare.json).
--window SEQ=START:END keeps only that time range (seconds from the sequence's first frame), e.g. to generate
events only around an evaluation interval; by default whole sequences are prepared.

Ground-truth flow is not copied (several GB per sequence): prepare.json records its file and the time origin;
flow timestamps minus t0_absolute are on the frame_ts clock.

Resumable: each sequence is written to a temporary folder and renamed when complete; sequences already
prepared with the same settings are skipped.

Example:
  python benchmarks/optical_flow/prepare_mvsec.py --src /u/marmary/airlab_v2e/evtween/data
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LAB = PROJECT.parent
TRAIN = ("outdoor_day2",)
TEST = ("outdoor_day1", "indoor_flying1", "indoor_flying2", "indoor_flying3")
CHUNK = 20_000_000  # events per block (640 MB read at once)
FRAME_BLOCK = 256


def default_root():
    return Path(os.environ.get("EVTWEEN_DATA", LAB / "evtween" / "data")).expanduser() / "mvsec"


def open_h5(path):
    import h5py
    return h5py.File(path, "r")


def save_frames(job):
    """Write one block of frames: (array of uint8 HxW, first index, folder)."""
    images, first, folder = job
    for k, img in enumerate(images):
        Image.fromarray(np.ascontiguousarray(img)).convert("RGB").save(
            Path(folder) / f"{first + k:06d}.png", compress_level=1)
    return len(images)


def increasing(ts):
    """Indices of frames whose timestamp is larger than every earlier kept one."""
    keep, last = [], -np.inf
    for i, t in enumerate(ts):
        if np.isfinite(t) and t > last:
            keep.append(i)
            last = t
    return np.asarray(keep, dtype=np.int64)


def parse_windows(items):
    out = {}
    for item in items or []:
        seq, sep, rng = item.partition("=")
        a, sep2, b = rng.partition(":")
        if not sep or not sep2:
            raise ValueError(f"--window expects SEQ=START:END, got {item!r}")
        out[seq] = (float(a), float(b))
        if out[seq][1] <= out[seq][0]:
            raise ValueError(f"--window {item}: END must be after START")
    return out


def bisect_time(ev, value, side="left"):
    """Binary search on the time column of a time-ordered (N, 4) event table, reading ~30 single rows
    instead of the whole column (reading one column of an hdf5 table touches the entire file)."""
    lo, hi = 0, ev.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        t = float(ev[mid, 2])
        if t < value or (side == "right" and t == value):
            lo = mid + 1
        else:
            hi = mid
    return lo


def write_events(ev, a, b, origin, folder, label="", report_every=60.0):
    """Rows [a, b) of the (N, 4) [x, y, t, p] event table -> ev_*.npy, time relative to origin, sorted."""
    n = b - a
    start = last_report = time.monotonic()
    arrays = {k: np.lib.format.open_memmap(folder / f"ev_{k}.npy", mode="w+", dtype=d, shape=(n,))
              for k, d in (("t", np.float64), ("x", np.int16), ("y", np.int16), ("p", np.int8))}
    ordered, last = True, -np.inf
    for s in range(0, n, CHUNK):
        block = np.asarray(ev[a + s:a + min(n, s + CHUNK)], dtype=np.float64)
        t = block[:, 2] - origin
        if t.size:
            ordered &= bool(t[0] >= last) and bool(np.all(np.diff(t) >= 0))
            last = t[-1]
        arrays["t"][s:s + len(t)] = t
        arrays["x"][s:s + len(t)] = block[:, 0]
        arrays["y"][s:s + len(t)] = block[:, 1]
        arrays["p"][s:s + len(t)] = np.where(block[:, 3] > 0, 1, -1)
        now = time.monotonic()
        if label and now - last_report >= report_every:
            done = s + len(t)
            print(f"  {label}: {done:,} / {n:,} events ({100 * done / max(n, 1):.0f}%), "
                  f"{done / (now - start) / 1e6:.1f} M/s", flush=True)
            last_report = now
    if not ordered:  # MVSEC is time-ordered; keep the guarantee of the ev_*.npy layout anyway
        order = np.argsort(np.asarray(arrays["t"]), kind="stable")
        for arr in arrays.values():
            arr[:] = np.asarray(arr)[order]
    for arr in arrays.values():
        arr.flush()
    return n, ordered


def problems(target, info):
    """What is missing or inconsistent in a prepared sequence folder (empty list = complete)."""
    out = []
    try:
        n_png = sum(1 for _ in (target / "frames").glob("*.png"))
        n_ts = len(np.load(target / "frame_ts.npy", mmap_mode="r"))
    except (OSError, ValueError) as exc:
        return [f"frames: {exc}"]
    if not n_png == n_ts == info.get("frames"):
        out.append(f"{n_png} PNG frames, {n_ts} timestamps, {info.get('frames')} expected")
    for k in "txyp":
        try:
            n = len(np.load(target / f"ev_{k}.npy", mmap_mode="r"))
        except (OSError, ValueError) as exc:
            out.append(f"ev_{k}.npy: {type(exc).__name__}")
            continue
        if n != info.get("events"):
            out.append(f"ev_{k}.npy: {n:,} events, {info.get('events'):,} expected")
    return out


class SequenceLock:
    """Exclusive per-sequence lock, so two prepare runs never work on the same folder at once."""

    def __init__(self, root, split, seq):
        folder = root / ".locks"
        folder.mkdir(parents=True, exist_ok=True)
        self.stream = (folder / f"{split}_{seq}.lock").open("a")
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.close()
            raise

    def release(self):
        fcntl.flock(self.stream, fcntl.LOCK_UN)
        self.stream.close()


def settings(args, seq, window):
    return dict(camera=args.camera, window_s=list(window) if window else None,
                frames="APS image_raw, native 346x260, gray replicated to RGB, no crop/resize/interpolation",
                events="davis/<camera>/events [x, y, t, p] between first and last kept frame",
                time_origin="first kept frame", source=str(Path(args.src).expanduser() / "mvsec_raw" /
                                                           f"{seq}_data.hdf5"))


def prepare_sequence(seq, split, args, pool, window):
    src = Path(args.src).expanduser() / "mvsec_raw" / f"{seq}_data.hdf5"
    if not src.is_file():
        raise FileNotFoundError(f"{src} (run download_mvsec.py first)")
    root = Path(args.out).expanduser() if args.out else default_root()
    target = root / split / seq
    stamp = settings(args, seq, window)
    meta_path = target / "prepare.json"
    if meta_path.is_file() and not args.force:
        old = json.loads(meta_path.read_text())
        if old.get("settings") == stamp:
            broken = problems(target, old)
            if not broken:
                return target, old, True
            print(f"{split}/{seq}: incomplete ({'; '.join(broken)}); preparing it again", flush=True)
    tmp = root / f".{split}_tmp" / seq  # outside <split>/: the generator treats every folder there as a sequence
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "frames").mkdir(parents=True)
    start = time.monotonic()
    with open_h5(src) as f:
        cam = f["davis"][args.camera]
        images, ts_all, ev = cam["image_raw"], np.asarray(cam["image_raw_ts"], dtype=np.float64), cam["events"]
        if images.shape[0] != ts_all.shape[0]:
            raise ValueError(f"{seq}: {images.shape[0]} images but {ts_all.shape[0]} timestamps")
        keep = increasing(ts_all)
        if window:
            rel = ts_all[keep] - ts_all[keep[0]]
            keep = keep[(rel >= window[0]) & (rel <= window[1])]
        if len(keep) < 2:
            raise ValueError(f"{seq}: fewer than 2 frames to keep")
        origin = float(ts_all[keep[0]])
        # frames: read contiguous blocks from the file, write PNGs in parallel
        futures, out_index = [], 0
        for s in range(0, len(keep), FRAME_BLOCK):
            idx = keep[s:s + FRAME_BLOCK]
            lo, hi = int(idx[0]), int(idx[-1]) + 1
            block = np.asarray(images[lo:hi])[idx - lo]
            futures.append(pool.submit(save_frames, (block, out_index, str(tmp / "frames"))))
            out_index += len(idx)
        np.save(tmp / "frame_ts.npy", ts_all[keep] - origin)
        # events: binary search for [first frame, last frame] (MVSEC events are time-ordered), then one
        # sequential pass in large blocks; the pass verifies the order
        t_first, t_last = ts_all[keep[0]], ts_all[keep[-1]]
        a, b = bisect_time(ev, t_first, "left"), bisect_time(ev, t_last, "right")
        print(f"{split}/{seq}: copying {b - a:,} events", flush=True)
        n, ordered = write_events(ev, a, b, origin, tmp, f"{split}/{seq}")
        sorted_t = ordered
        if not ordered:  # not time-ordered after all: the binary search was not valid; select by mask instead
            print(f"{split}/{seq}: events are not time-ordered; selecting by time mask (slower)", flush=True)
            t_col = np.asarray(ev[:, 2], dtype=np.float64)
            sel = np.flatnonzero((t_col >= t_first) & (t_col <= t_last))
            table = np.asarray(ev[int(sel[0]):int(sel[-1]) + 1])[sel - sel[0]] if sel.size else np.zeros((0, 4))
            n, _ = write_events(table, 0, len(table), origin, tmp, f"{split}/{seq}")
        shape = tuple(int(v) for v in images.shape[1:])
        for fut in futures:
            fut.result()
        print(f"{split}/{seq}: {len(keep)} frames written", flush=True)
    dt = np.diff(ts_all[keep])
    flow = Path(args.src).expanduser() / "mvsec_raw" / f"{seq}_gt_flow_dist.npz"
    info = dict(settings=stamp, split=split, sequence=seq, t0_absolute=origin,
                frames=int(len(keep)), frames_in_file=int(len(ts_all)),
                frames_dropped_non_increasing=int(len(ts_all) - len(increasing(ts_all))),
                height=shape[0], width=shape[1], duration_s=float(ts_all[keep[-1]] - origin),
                frame_interval_ms=dict(median=float(np.median(dt) * 1e3), min=float(dt.min() * 1e3),
                                       max=float(dt.max() * 1e3)),
                aps_rate_hz=float(1 / np.median(dt)), events=int(n), events_were_sorted=bool(ordered and sorted_t),
                ground_truth_flow=str(flow) if flow.is_file() else None,
                ground_truth_flow_note="flow 'timestamps' are on the MVSEC clock: subtract t0_absolute",
                time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                seconds=round(time.monotonic() - start, 1))
    (tmp / "prepare.json").write_text(json.dumps(info, indent=2))
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, target)
    try:
        tmp.parent.rmdir()
    except OSError:
        pass
    return target, info, False


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=str(LAB / "evtween" / "data"), help="Folder given to download_mvsec.py --dest")
    p.add_argument("--out", help="Output root (default: $EVTWEEN_DATA/mvsec); <split>/<seq> below it")
    p.add_argument("--train", nargs="*", default=list(TRAIN), help="Sequences for the train split")
    p.add_argument("--test", nargs="*", default=list(TEST), help="Sequences for the test split")
    p.add_argument("--camera", default="left", choices=("left", "right"))
    p.add_argument("--window", nargs="+", metavar="SEQ=START:END",
                   help="Keep only this range (s from the first frame) for a sequence")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    p.add_argument("--force", action="store_true", help="Redo sequences that are already prepared")
    args = p.parse_args(argv)
    windows = parse_windows(args.window)
    jobs = [(s, "train") for s in args.train] + [(s, "test") for s in args.test]
    if len({s for s, _ in jobs}) != len(jobs):
        raise SystemExit("A sequence is listed in both splits")
    rows, absent, busy = [], [], []
    raw = Path(args.src).expanduser() / "mvsec_raw"
    with ProcessPoolExecutor(args.workers) as pool:
        for seq, split in jobs:
            if not (raw / f"{seq}_data.hdf5").is_file():  # not downloaded yet: do the others, rerun later
                absent.append(seq)
                print(f"{split}/{seq}: skipped, {raw / (seq + '_data.hdf5')} not downloaded yet", flush=True)
                continue
            root = Path(args.out).expanduser() if args.out else default_root()
            try:
                lock = SequenceLock(root, split, seq)
            except BlockingIOError:
                busy.append(seq)
                print(f"{split}/{seq}: being prepared by another run right now; skipped", flush=True)
                continue
            try:
                target, info, skipped = prepare_sequence(seq, split, args, pool, windows.get(seq))
            finally:
                lock.release()
            rows.append(info)
            print(f"{split}/{seq}: {info['frames']} frames at {info['aps_rate_hz']:.1f} Hz "
                  f"({info['height']}x{info['width']}), {info['duration_s']:.1f} s, {info['events']:,} events"
                  + ("  (already prepared)" if skipped else f"  in {info['seconds']} s"), flush=True)
    missing_flow = [r["sequence"] for r in rows if not r.get("ground_truth_flow")]
    if missing_flow:
        print(f"Note: no ground-truth flow file yet for {missing_flow} (needed later, not for generating events)")
    if absent:
        print(f"Not prepared yet (download first, then rerun this command): {absent}")
    if busy:
        print(f"Skipped, another prepare run is working on them (rerun when it has finished): {busy}")
    print(f"Done: {Path(args.out).expanduser() if args.out else default_root()}")
    return rows


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

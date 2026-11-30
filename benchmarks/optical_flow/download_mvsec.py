"""Download the MVSEC sequences used by the optical-flow benchmark (FracEvent's protocol).

Files (left DAVIS346 camera is used later; the hdf5 holds both):
  <seq>_data.hdf5          APS frames + timestamps + events     http://visiondata.cis.upenn.edu/mvsec/<scene>/
  <seq>_gt_flow_dist.npz   ground-truth optical flow (EV-FlowNet, Zhu et al. 2018)
Default sequences: outdoor_day2 (training) and outdoor_day1, indoor_flying1-3 (evaluation).

  * resumable: rerun the same command after an interruption, partial files continue (.part);
  * sizes come from the server (HTTP Content-Length) and are checked; MVSEC publishes no checksums, so
    each file is also opened once (hdf5 groups / npz keys) before it is accepted;
  * files already in place are not downloaded again. If a flow file cannot be fetched (the server
    layout changes from time to time), download it by hand from https://daniilidis-group.github.io/mvsec/download/
    into <dest>/mvsec_raw/ and rerun: it is then only checked.

Example:
  python benchmarks/optical_flow/download_mvsec.py --dest /u/marmary/airlab_v2e/evtween/data
  -> /u/marmary/airlab_v2e/evtween/data/mvsec_raw/outdoor_day2_data.hdf5, outdoor_day2_gt_flow_dist.npz, ...
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LAB = PROJECT.parent
BASE = "http://visiondata.cis.upenn.edu/mvsec"
TRAIN = ("outdoor_day2",)
TEST = ("outdoor_day1", "indoor_flying1", "indoor_flying2", "indoor_flying3")
CHUNK = 8 << 20


def scene(seq):
    """outdoor_day2 -> outdoor_day, indoor_flying1 -> indoor_flying."""
    return seq.rstrip("0123456789")


def candidates(seq, kind, base=BASE):
    """URLs tried in order for one file."""
    if kind == "data":
        return [f"{base}/{scene(seq)}/{seq}_data.hdf5"]
    if kind == "gt":
        return [f"{base}/{scene(seq)}/{seq}_gt.hdf5"]
    if kind == "flow":
        return [f"{base}/gt_flow/{seq}_gt_flow_dist.npz", f"{base}/{scene(seq)}/{seq}_gt_flow_dist.npz",
                f"{base}/{scene(seq)}/gt_flow/{seq}_gt_flow_dist.npz"]
    raise ValueError(kind)


def filename(seq, kind):
    return {"data": f"{seq}_data.hdf5", "gt": f"{seq}_gt.hdf5", "flow": f"{seq}_gt_flow_dist.npz"}[kind]


def human(n):
    if n is None:
        return "unknown size"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024


def remote_size(url, timeout=30):
    """Content-Length of url (None if the server does not say); raises if the file is not there."""
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "evtween-benchmark"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            length = resp.headers.get("Content-Length")
            return int(length) if length else None
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 405, 501):  # HEAD not allowed: ask for the first byte instead
            request = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "evtween-benchmark"})
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                total = (resp.headers.get("Content-Range") or "").rpartition("/")[2]
                return int(total) if total.isdigit() else None
        raise


def find_url(seq, kind, base):
    errors = []
    for url in candidates(seq, kind, base):
        try:
            return url, remote_size(url)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError) as exc:
            errors.append(f"{url}: {exc}")
    raise FileNotFoundError("not found on the server:\n    " + "\n    ".join(errors))


def download(url, dest, size, retries=20, timeout=60, report_every=30.0):
    """Resumable download into dest (through dest.part). size None: read until the server stops."""
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.is_file() else 0
        if size is not None and have == size:
            break
        if size is not None and have > size:
            part.unlink()
            have = 0
        headers = {"User-Agent": "evtween-benchmark"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as resp:
                mode = "ab" if have and resp.status == 206 else "wb"
                if have and mode == "wb":
                    print("  server does not support resume; restarting", flush=True)
                    have = 0
                print(f"{dest.name}: {'resuming at ' + human(have) if have else 'starting'} ({human(size)})",
                      flush=True)
                start = last = time.monotonic()
                got = 0
                with part.open(mode) as out:
                    while True:
                        block = resp.read(CHUNK)
                        if not block:
                            break
                        out.write(block)
                        got += len(block)
                        now = time.monotonic()
                        if now - last >= report_every:
                            rate = got / (now - start)
                            done = have + got
                            tail = (f" ({100 * done / size:.1f}%), ETA {int((size - done) / rate // 60)} min"
                                    if size and rate else "")
                            print(f"  {human(done)}{tail}, {human(rate)}/s", flush=True)
                            last = now
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            wait = min(60, 5 * attempt)
            print(f"  interrupted ({exc}); retry {attempt}/{retries} in {wait}s", flush=True)
            time.sleep(wait)
            continue
        if size is None or part.stat().st_size == size:
            break
    else:
        raise RuntimeError(f"Download incomplete after {retries} attempts; rerun to resume ({part})")
    if size is not None and part.stat().st_size != size:
        raise RuntimeError(f"{part}: {part.stat().st_size} bytes, expected {size}; rerun to resume")
    os.replace(part, dest)
    return dest


def check_file(path, kind):
    """Open the file once: hdf5 groups (if h5py is installed) or npz keys. Returns a short summary."""
    path = Path(path)
    if kind == "flow":
        import numpy as np
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
        need = {"timestamps", "x_flow_dist", "y_flow_dist"}
        if not need <= keys:
            raise ValueError(f"{path.name}: keys {sorted(keys)}, expected {sorted(need)}")
        return f"keys {sorted(keys)}"
    try:
        import h5py
    except ImportError:
        return "h5py not installed: not opened (pip install h5py)"
    with h5py.File(path, "r") as f:
        if kind == "data":
            left = f["davis"]["left"]
            for key in ("image_raw", "image_raw_ts", "events"):
                if key not in left:
                    raise ValueError(f"{path.name}: davis/left/{key} missing")
            return (f"{left['image_raw'].shape[0]} frames {tuple(left['image_raw'].shape[1:])}, "
                    f"{left['events'].shape[0]:,} events")
        return f"groups {sorted(f.keys())}"


def fetch(seq, kind, folder, base, dry_run=False):
    target = folder / filename(seq, kind)
    if target.is_file():
        print(f"{target.name}: already here; checking ... {check_file(target, kind)}", flush=True)
        return target
    url, size = find_url(seq, kind, base)
    print(f"{target.name}: {url} ({human(size)})", flush=True)
    if dry_run:
        return None
    download(url, target, size)
    try:
        print(f"{target.name}: {check_file(target, kind)}", flush=True)
    except Exception:
        bad = target.with_name(target.name + ".bad")
        os.replace(target, bad)
        print(f"{target.name}: could not be opened; moved to {bad.name}. Rerun to download it again.", flush=True)
        raise
    return target


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", default=str(LAB / "evtween" / "data"),
                   help="Data root; files go to <dest>/mvsec_raw/ (default: <lab>/evtween/data)")
    p.add_argument("--sequences", nargs="+", default=[*TRAIN, *TEST])
    p.add_argument("--kinds", nargs="+", default=["data", "flow"], choices=("data", "flow", "gt"),
                   help="data: frames+events; flow: ground-truth flow; gt: depth/pose hdf5 (not needed here)")
    p.add_argument("--base-url", default=BASE)
    p.add_argument("--dry-run", action="store_true", help="Only find the files and their sizes")
    args = p.parse_args(argv)
    folder = Path(args.dest).expanduser() / "mvsec_raw"
    folder.mkdir(parents=True, exist_ok=True)

    plan, missing = [], []
    for seq in args.sequences:
        for kind in args.kinds:
            target = folder / filename(seq, kind)
            if target.is_file():
                plan.append((seq, kind, 0))
                continue
            try:
                _, size = find_url(seq, kind, args.base_url)
                part = target.with_name(target.name + ".part")
                plan.append((seq, kind, (size or 0) - (part.stat().st_size if part.is_file() else 0)))
            except FileNotFoundError as exc:
                missing.append(f"{target.name}: {exc}")
    need, free = sum(n for *_, n in plan), shutil.disk_usage(folder).free
    print(f"{folder}: {human(free)} free, about {human(need)} to download", flush=True)
    if free < need:
        raise SystemExit(f"Not enough free space in {folder}")
    failures = list(missing)
    for seq, kind, _ in plan:
        try:
            fetch(seq, kind, folder, args.base_url, args.dry_run)
        except Exception as exc:
            failures.append(f"{filename(seq, kind)}: {exc}")
    (folder / "download.json").write_text(json.dumps(dict(
        sequences=args.sequences, kinds=args.kinds, base_url=args.base_url,
        files=sorted(p.name for p in folder.iterdir() if p.suffix in (".hdf5", ".npz")),
        time=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=2))
    if failures:
        print("\nNot downloaded:\n  " + "\n  ".join(failures), file=sys.stderr)
        print("Download these by hand from https://daniilidis-group.github.io/mvsec/download/ into "
              f"{folder} and rerun this command (they are then only checked).", file=sys.stderr)
        return None
    print(f"Done: {folder}")
    return folder


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

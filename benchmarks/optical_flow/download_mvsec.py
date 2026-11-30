"""Download the MVSEC sequences used by the optical-flow benchmark (FracEvent's protocol).

Data (frames + events), default --source bag: the ROS bags on the MVSEC lab server (no download quota,
resumable), https://visiondata.cis.upenn.edu/mvsec/<scene>/<seq>_data.bag, converted by mvsec_bag.py into
<seq>_data.hdf5 with the layout of MVSEC's own HDF5 files (the bag is deleted afterwards unless --keep-bag).
--source drive takes MVSEC's HDF5 files from Google Drive instead (often throttled for large files).

Ground-truth flow (<seq>_gt_flow_dist.npz, EV-FlowNet, Zhu et al. 2018) exists only on Google Drive:
  https://drive.google.com/drive/folders/1XS0AQTuCwUaWOmtjyJWRHkbXjj_igJLp   (listed with gdown >= 5)
It is needed only for the evaluation sequences (training is self-supervised, as in FracEvent), so by default
it is fetched for outdoor_day1 and indoor_flying1-3 only (--flow-sequences).

Default sequences: outdoor_day2 (training) and outdoor_day1, indoor_flying1-3 (evaluation).
  * files already in place are not downloaded again, only opened once (hdf5 groups / npz keys);
  * interrupted downloads resume (rerun the same command); a file that cannot be opened is moved aside (.bad);
  * Google Drive sometimes refuses a file for a while ("too many users have viewed or downloaded"): rerun
    later, or sign in (gdown reads ~/.cache/gdown/cookies.txt), or download it in a browser into
    <dest>/mvsec_raw/ and rerun: it is then only checked.

Example:
  pip install rosbags h5py "gdown>=5"
  python benchmarks/optical_flow/download_mvsec.py --dest /u/marmary/airlab_v2e/evtween/data
  -> /u/marmary/airlab_v2e/evtween/data/mvsec_raw/outdoor_day2_data.hdf5, outdoor_day1_gt_flow_dist.npz, ...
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
FOLDERS = {"data": "1rwyRk26wtWeRgrAx_fgPc-ubUzTFThkV", "flow": "1XS0AQTuCwUaWOmtjyJWRHkbXjj_igJLp"}
PAGE = "https://daniilidis-group.github.io/mvsec/download/"
TRAIN = ("outdoor_day2",)
TEST = ("outdoor_day1", "indoor_flying1", "indoor_flying2", "indoor_flying3")
BAGS = "https://visiondata.cis.upenn.edu/mvsec"
CHUNK = 8 << 20


def folder_url(folder_id):
    return f"https://drive.google.com/drive/folders/{folder_id}"


def filename(seq, kind):
    return {"data": f"{seq}_data.hdf5", "flow": f"{seq}_gt_flow_dist.npz"}[kind]


def import_gdown():
    try:
        import gdown
    except ImportError as exc:
        raise SystemExit('gdown is needed for the Google Drive folders: pip install "gdown>=5"') from exc
    return gdown


def supported(function, **kwargs):
    """Only the keyword arguments this gdown version accepts (its API changes between versions)."""
    import inspect
    try:
        params = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def item_fields(item):
    """(path, id) of one listed file, whatever form this gdown version returns it in."""
    if isinstance(item, dict):
        return item.get("path") or item.get("name"), item.get("id")
    if isinstance(item, (tuple, list)) and not hasattr(item, "id"):
        return item[1], item[0]
    return getattr(item, "path", None) or getattr(item, "name", None), getattr(item, "id", None)


def list_folder(folder_id):
    """{file name: Drive file id} for every file in the folder and its subfolders (gdown >= 5)."""
    gdown = import_gdown()
    kwargs = supported(gdown.download_folder, id=folder_id, url=folder_url(folder_id), skip_download=True,
                       quiet=True, remaining_ok=True)
    if "skip_download" not in kwargs:
        raise SystemExit(f"gdown {getattr(gdown, '__version__', '?')} cannot list a folder without downloading it "
                         f"(download_folder{__import__('inspect').signature(gdown.download_folder)})")
    if "id" in kwargs:
        kwargs.pop("url", None)
    items = gdown.download_folder(**kwargs)
    if not items:
        raise RuntimeError(f"Could not list {folder_url(folder_id)} (empty answer from Google Drive)")
    out = {}
    for item in items:
        path, fid = item_fields(item)
        if path and fid:
            out[Path(path).name] = fid
    if not out:
        raise RuntimeError(f"Unexpected listing format from gdown: {items[:2]!r}")
    return out


def scene(seq):
    """outdoor_day2 -> outdoor_day, indoor_flying1 -> indoor_flying."""
    return seq.rstrip("0123456789")


def bag_url(seq, base=BAGS):
    return f"{base}/{scene(seq)}/{seq}_data.bag"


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
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        length = resp.headers.get("Content-Length")
        return int(length) if length else None


def http_download(url, dest, size, retries=30, timeout=60, report_every=60.0):
    """Resumable download into dest (through dest.part)."""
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
                    print("  server ignored the resume request; restarting", flush=True)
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
                            print(f"  {dest.name}: {human(done)}{tail}, {human(rate)}/s", flush=True)
                            last = now
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            wait = min(60, 5 * attempt)
            print(f"  {dest.name}: interrupted ({exc}); retry {attempt}/{retries} in {wait}s", flush=True)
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


def fetch_bag(seq, target, base=BAGS, keep_bag=False, camera="left"):
    """<seq>_data.bag from the lab server -> target (<seq>_data.hdf5)."""
    sys.path.insert(0, str(HERE))
    import mvsec_bag
    bag = target.with_name(f"{seq}_data.bag")
    if not bag.is_file():
        url = bag_url(seq, base)
        size = remote_size(url)
        free = shutil.disk_usage(target.parent).free
        print(f"{bag.name}: {url} ({human(size)}; {human(free)} free)", flush=True)
        if size and free < 2 * size:  # bag + converted hdf5 (smaller than the bag)
            raise RuntimeError(f"not enough free space in {target.parent} for {bag.name} and its conversion")
        http_download(url, bag, size)
    print(f"{bag.name}: converting {camera} camera -> {target.name}", flush=True)
    summary = mvsec_bag.convert(bag, target, camera)
    print(f"{target.name}: {summary['images']} images {summary['shape']}, {summary['events']:,} events "
          f"({summary['seconds']} s)", flush=True)
    check_one(target, "data")
    if not keep_bag:
        bag.unlink()
    return target


def check_one(target, kind):
    try:
        print(f"{target.name}: {check_file(target, kind)}", flush=True)
    except Exception:
        bad = target.with_name(target.name + ".bad")
        os.replace(target, bad)
        print(f"{target.name}: could not be opened; moved to {bad.name}. Rerun to make it again.", flush=True)
        raise


def check_file(path, kind):
    """Open the file once: npz keys, or hdf5 groups if h5py is installed. Returns a short summary."""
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
        return "h5py not installed: not opened (pip install h5py; prepare_mvsec.py needs it)"
    with h5py.File(path, "r") as f:
        left = f["davis"]["left"]
        for key in ("image_raw", "image_raw_ts", "events"):
            if key not in left:
                raise ValueError(f"{path.name}: davis/left/{key} missing")
        return f"{left['image_raw'].shape[0]} frames {tuple(left['image_raw'].shape[1:])}, " \
               f"{left['events'].shape[0]:,} events"


def fetch(file_id, target, kind):
    """Download one Drive file to target (resumable through target.part), then open it once."""
    gdown = import_gdown()
    part = target.with_name(target.name + ".part")
    print(f"{target.name}: downloading (Drive id {file_id})", flush=True)
    kwargs = supported(gdown.download, id=file_id, output=str(part), quiet=False, resume=True)
    if "id" not in kwargs:
        kwargs = supported(gdown.download, url=f"https://drive.google.com/uc?id={file_id}", output=str(part),
                           quiet=False, resume=True)
    got = gdown.download(**kwargs)
    if not got or not part.is_file() or part.stat().st_size == 0:
        raise RuntimeError("Google Drive did not return the file (quota or permission); rerun later or download "
                           "it in a browser")
    with part.open("rb") as f:
        head = f.read(512).lstrip().lower()
    if head.startswith((b"<!doctype html", b"<html")):  # Drive's warning page instead of the file
        part.unlink()
        raise RuntimeError("Google Drive returned a web page instead of the file (download quota); rerun later")
    os.replace(part, target)
    check_one(target, kind)
    return target


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", default=str(LAB / "evtween" / "data"),
                   help="Data root; files go to <dest>/mvsec_raw/ (default: <lab>/evtween/data)")
    p.add_argument("--sequences", nargs="+", default=[*TRAIN, *TEST], help="Sequences whose data to get")
    p.add_argument("--flow-sequences", nargs="*", default=list(TEST),
                   help="Sequences whose ground-truth flow to get (default: the evaluation sequences)")
    p.add_argument("--kinds", nargs="+", default=["data", "flow"], choices=("data", "flow"),
                   help="data: frames + events; flow: ground-truth flow (npz)")
    p.add_argument("--source", default="bag", choices=("bag", "drive"),
                   help="where the data comes from: bag = lab server + conversion (default), drive = Google Drive")
    p.add_argument("--keep-bag", action="store_true", help="Keep the .bag after converting it")
    p.add_argument("--bag-url", default=BAGS, help="Base URL of the bags")
    p.add_argument("--list", action="store_true", help="Only show what would be downloaded")
    args = p.parse_args(argv)
    folder = Path(args.dest).expanduser() / "mvsec_raw"
    folder.mkdir(parents=True, exist_ok=True)

    failures, todo = [], []
    for kind in args.kinds:
        seqs = args.sequences if kind == "data" else args.flow_sequences
        wanted = [(seq, folder / filename(seq, kind)) for seq in seqs]
        for seq, target in wanted:
            if target.is_file():
                try:
                    print(f"{target.name}: already here; {check_file(target, kind)}", flush=True)
                except Exception as exc:
                    failures.append(f"{target.name}: present but cannot be opened ({exc}); delete it and rerun")
        missing = [(seq, target) for seq, target in wanted if not target.is_file()]
        if not missing:
            continue
        if kind == "data" and args.source == "bag":
            for seq, target in missing:
                try:
                    size = None if target.with_name(f"{seq}_data.bag").is_file() else remote_size(
                        bag_url(seq, args.bag_url))
                    print(f"{target.name}: from {bag_url(seq, args.bag_url)} ({human(size) if size else 'bag here'})",
                          flush=True)
                    todo.append(("bag", seq, target, kind))
                except Exception as exc:
                    failures.append(f"{target.name}: {bag_url(seq, args.bag_url)}: {exc}")
            continue
        try:
            listing = list_folder(FOLDERS[kind])
        except Exception as exc:  # show gdown's own error, whatever it is
            failures += [f"{t.name}: listing {folder_url(FOLDERS[kind])} failed: {type(exc).__name__}: {exc}"
                         for _, t in missing]
            continue
        lower = {name.lower(): (name, fid) for name, fid in listing.items()}
        for seq, target in missing:
            hit = lower.get(target.name.lower())
            if hit is None:
                close = sorted(n for n in listing if seq in n)
                failures.append(f"{target.name}: not in {folder_url(FOLDERS[kind])}"
                                + (f" (similar: {close})" if close else f" ({len(listing)} files listed)"))
            else:
                todo.append((hit[1], seq, target, kind))
                print(f"{target.name}: found in Drive as {hit[0]}", flush=True)
    if args.list:
        return folder
    # Drive files first (small, may be throttled), then the long bag downloads
    for source, seq, target, kind in sorted(todo, key=lambda item: item[0] == "bag"):
        try:
            if source == "bag":
                fetch_bag(seq, target, args.bag_url, args.keep_bag)
            else:
                fetch(source, target, kind)
        except Exception as exc:
            failures.append(f"{target.name}: {type(exc).__name__}: {exc}")
    (folder / "download.json").write_text(json.dumps(dict(
        sequences=args.sequences, flow_sequences=args.flow_sequences, kinds=args.kinds, source=args.source,
        bag_url=args.bag_url, drive_folders={k: folder_url(v) for k, v in FOLDERS.items()},
        files=sorted(p.name for p in folder.iterdir() if p.suffix in (".hdf5", ".npz")),
        time=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=2))
    if failures:
        print("\nNot downloaded:\n  " + "\n  ".join(failures), file=sys.stderr)
        print(f"Rerun the same command to resume. Drive files: rerun later, sign in (~/.cache/gdown/cookies.txt), "
              f"or download them in a browser from the folders listed on {PAGE} into {folder}.", file=sys.stderr)
        return None
    print(f"Done: {folder}")
    return folder


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

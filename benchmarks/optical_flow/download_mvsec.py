"""Download the MVSEC sequences used by the optical-flow benchmark (FracEvent's protocol).

The MVSEC download page (https://daniilidis-group.github.io/mvsec/download/) serves ROS bags from
visiondata.cis.upenn.edu, but the HDF5 versions and the optical-flow ground truth only from Google Drive:
  HDF5 files (all sequences)          https://drive.google.com/drive/folders/1rwyRk26wtWeRgrAx_fgPc-ubUzTFThkV
  flow ground truth (*_gt_flow_dist)  https://drive.google.com/drive/folders/1XS0AQTuCwUaWOmtjyJWRHkbXjj_igJLp
This script lists those folders with gdown (pip install "gdown>=5"), then downloads only the files needed:
  <seq>_data.hdf5          APS frames + timestamps + events
  <seq>_gt_flow_dist.npz   ground-truth optical flow (EV-FlowNet, Zhu et al. 2018)
Default sequences: outdoor_day2 (training) and outdoor_day1, indoor_flying1-3 (evaluation).

  * files already in place are not downloaded again, only opened once (hdf5 groups / npz keys);
  * interrupted downloads resume (gdown resume); a file that cannot be opened is moved aside as .bad;
  * Google Drive sometimes refuses large files for a while ("too many users have viewed or downloaded");
    then rerun later, or download the file in a browser into <dest>/mvsec_raw/ and rerun: it is then only
    checked.

Example:
  pip install "gdown>=5" h5py
  python benchmarks/optical_flow/download_mvsec.py --dest /u/marmary/airlab_v2e/evtween/data
  -> /u/marmary/airlab_v2e/evtween/data/mvsec_raw/outdoor_day2_data.hdf5, outdoor_day2_gt_flow_dist.npz, ...
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LAB = PROJECT.parent
FOLDERS = {"data": "1rwyRk26wtWeRgrAx_fgPc-ubUzTFThkV", "flow": "1XS0AQTuCwUaWOmtjyJWRHkbXjj_igJLp"}
PAGE = "https://daniilidis-group.github.io/mvsec/download/"
TRAIN = ("outdoor_day2",)
TEST = ("outdoor_day1", "indoor_flying1", "indoor_flying2", "indoor_flying3")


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
    p.add_argument("--kinds", nargs="+", default=["data", "flow"], choices=("data", "flow"),
                   help="data: frames + events (hdf5); flow: ground-truth flow (npz)")
    p.add_argument("--list", action="store_true", help="Only list the Drive folders and what would be downloaded")
    args = p.parse_args(argv)
    folder = Path(args.dest).expanduser() / "mvsec_raw"
    folder.mkdir(parents=True, exist_ok=True)

    failures, todo = [], []
    for kind in args.kinds:
        wanted = [(seq, folder / filename(seq, kind)) for seq in args.sequences]
        for seq, target in wanted:
            if target.is_file():
                try:
                    print(f"{target.name}: already here; {check_file(target, kind)}", flush=True)
                except Exception as exc:
                    failures.append(f"{target.name}: present but cannot be opened ({exc}); delete it and rerun")
        missing = [(seq, target) for seq, target in wanted if not target.is_file()]
        if not missing:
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
                todo.append((hit[1], target, kind))
                print(f"{target.name}: found in Drive as {hit[0]}", flush=True)
    if args.list:
        return folder
    for file_id, target, kind in todo:
        try:
            fetch(file_id, target, kind)
        except Exception as exc:
            failures.append(f"{target.name}: {exc}")
    (folder / "download.json").write_text(json.dumps(dict(
        sequences=args.sequences, kinds=args.kinds, drive_folders={k: folder_url(v) for k, v in FOLDERS.items()},
        files=sorted(p.name for p in folder.iterdir() if p.suffix in (".hdf5", ".npz")),
        time=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=2))
    if failures:
        print("\nNot downloaded:\n  " + "\n  ".join(failures), file=sys.stderr)
        print(f"Rerun later (Drive quotas reset), or download them in a browser from the folders listed on {PAGE} "
              f"into {folder} and rerun this command (they are then only checked).", file=sys.stderr)
        return None
    print(f"Done: {folder}")
    return folder


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

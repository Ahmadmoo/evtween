"""Generate all requested representations for a complete converted dataset split."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

if __package__:
    from .benchmark import prepare, save_events
else:
    from benchmark import prepare, save_events


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LAB = PROJECT.parent
BASELINES = ("v2e", "iebcs", "dvs_voltmeter", "v2ce", "v2v", "evis_core")
EVTWEEN = {f"evtween_{v}_{mode}": (v, mode)
           for v in ("v5.2", "v5.3") for mode in ("teacher", "student")}
EVTWEEN["evtween_v7_teacher"] = ("v7", "teacher")
EVTWEEN["evtween_v7_student"] = ("v7", "student")
EVTWEEN["evtween_v8_student"] = ("V8", "student")
EVTWEEN["evtween_v8.2_student"] = ("v8.2", "student")


def setting(key, default):
    return Path(os.environ.get(key, default)).expanduser().resolve()


def evtween_weights():
    return setting("EVTWEEN_WEIGHTS", LAB / "evtween-tides-compare" /
                   "benchmarks/event_generation/checkpoints/evtween_versions")


def pairs(text):
    """'a=b, c=d' -> {'a': 'b', 'c': 'd'} (used by the EVTWEEN_* environment settings)."""
    out = {}
    for item in filter(None, (s.strip() for s in (text or "").split(","))):
        key, sep, value = item.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise ValueError(f"Expected NAME=VALUE, got {item!r}")
        out[key.strip()] = value.strip()
    return out


def register_evtween_versions():
    """Any new Evtween version works without editing this file.

    A version is added as evtween_<version>_student / evtween_<version>_teacher when
      * its checkpoint exists: $EVTWEEN_WEIGHTS/<version>/student.pt (or model.pt for the teacher), or
      * it is listed in EVTWEEN_VERSIONS (comma separated, e.g. "v8.5,v9").
    Its code checkout is found by evtween_checkout(version) (see there).
    """
    found = []
    weights = evtween_weights()
    if weights.is_dir():
        for folder in sorted(p for p in weights.iterdir() if p.is_dir()):
            for name, mode in (("student.pt", "student"), ("model.pt", "teacher")):
                if (folder / name).is_file():
                    found.append((folder.name, mode))
    for version in filter(None, (s.strip() for s in os.environ.get("EVTWEEN_VERSIONS", "").split(","))):
        found += [(version, "student"), (version, "teacher")]
    known = set(EVTWEEN.values())
    for version, mode in found:
        name = f"evtween_{version}_{mode}"
        if (version, mode) not in known and name not in EVTWEEN and "/" not in version:
            EVTWEEN[name] = (version, mode)


register_evtween_versions()
METHODS = (*BASELINES, "fracevent", *EVTWEEN)


def evtween_checkout(version):
    """Code checkout used to run an Evtween version.

    Order: the fixed settings below; EVTWEEN_CHECKOUTS="v8.5=/path/to/repo,..."; otherwise
    <lab>/evtween_bnchmark-<version> (the convention of the existing checkouts).
    """
    paths = {
        "v5.2": ("EVTWEEN_V52_ROOT", LAB / "evtween_bnchmark-v5.2"),
        "v5.3": ("EVTWEEN_V53_ROOT", PROJECT),
        "v7": ("EVTWEEN_V7_ROOT", LAB / "evtween_bnchmark-v7"),
        "V8": ("EVTWEEN_V8_ROOT", LAB / "evtween_bnchmark-v8"),
        "v8.2": ("EVTWEEN_V82_ROOT", LAB / "evtween_bnchmark-v8.2"),
    }
    extra = pairs(os.environ.get("EVTWEEN_CHECKOUTS"))
    if version in extra:
        return Path(extra[version]).expanduser().resolve()
    if version in paths:
        return setting(*paths[version])
    return (LAB / f"evtween_bnchmark-{version}").resolve()


def evtween_sensor(dataset):
    """Which learned sensor row of the checkpoint Evtween uses for `dataset`.

    A checkpoint holds one learned camera row per training dataset (e.g. hqevfi, bsergb, eds). For a
    dataset it was not trained on (gopro, mvsec, ...), EVTWEEN_SENSOR maps it to one of those rows,
    e.g. EVTWEEN_SENSOR="mvsec=eds,gopro=eds". Unmapped datasets use their own name, as before.
    """
    return pairs(os.environ.get("EVTWEEN_SENSOR")).get(dataset, dataset)


def run_logged(command, log):
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 3000))
            detail = stream.read().decode(errors="replace")
        raise RuntimeError(f"Exit {result.returncode}: {detail}")


def generate_one(method, dataset, run, assets, work, log):
    inputs = run / "input"
    raw = work / "raw.npz"
    if method in BASELINES:
        python = json.loads((assets / "interpreters.json").read_text())[method]
        folder = run / method
        folder.mkdir()
        if method == "v2ce":
            command = [python, HERE / "v2ce_interval_worker.py", assets, run]
        else:
            command = [python, assets / "worker.py", method, run, '{"seed":123}']
        run_logged(command, log)
        return folder / ("voxels.npz" if method == "v2v" else "events.npz")
    if method == "fracevent":
        simulator = setting("FRACEVENT_ROOT", LAB / "evtween_bnchmark/FracEvent")
        python = setting("FRACEVENT_PYTHON", sys.executable)
        command = [python, simulator / "main.py", "simulate", "--config",
                   setting("FRACEVENT_CONFIG", simulator / "configs/davis346.yaml"),
                   "--input", inputs / "frames", "--timestamps", inputs / "frame_ts.npy",
                   "--device", os.getenv("FRACEVENT_DEVICE", "cpu"), "--output", raw]
    else:
        version, mode = EVTWEEN[method]
        checkout = evtween_checkout(version)
        checkpoint = evtween_weights() / version / ("model.pt" if mode == "teacher" else "student.pt")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        seq = work / "sequence"
        seq.mkdir()
        for name in ("frames", "frame_ts.npy", "evaluation_meta.json"):
            (seq / name).symlink_to(inputs / name)
        if mode == "teacher":
            gt = run / "ground_truth.npz"
            if not gt.is_file():
                raise ValueError("Teacher requires recorded ground truth")
            (seq / "teacher_gt.npz").symlink_to(gt)
        command = [setting("EVTWEEN_PYTHON", sys.executable), HERE / "evtween_worker.py",
                   checkout, checkpoint, seq, raw, evtween_sensor(dataset), "123", mode]
    run_logged(command, log)
    return raw


def publish(source, output, meta, times):
    if not source.is_file():
        raise FileNotFoundError(source)
    with np.load(source, allow_pickle=False) as z:
        if output.name == "voxels.npz":
            if not np.array_equal(z["edges_s"], times) or z["voxels"].shape != (
                    len(times)-1, meta["height"], meta["width"]):
                raise ValueError("V2V voxel shape or time edges do not match the input")
            os.replace(source, output)
            return
        normalized = source.parent / "normalized.npz"
        arrays = [z[key] for key in "txyp"]
        if any(a.ndim != 1 or a.shape != arrays[0].shape or not np.isfinite(a).all()
               for a in arrays):
            raise ValueError("Invalid event arrays")
        save_events(normalized, *arrays, meta["duration"], meta["width"], meta["height"])
    os.replace(normalized, output)


def generate_event_streams(dataset, split, *, methods=None, data_root=None):
    """Run every sequence, record failures independently, and return artifact paths."""
    if not dataset or Path(dataset).name != dataset or dataset in (".", ".."):
        raise ValueError("Expected a dataset name")
    if split not in ("test", "train"):
        raise ValueError("Expected test or train")
    methods = tuple(METHODS if methods is None else methods)
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError(f"Select distinct methods from {METHODS}")
    data = Path(data_root or setting("EVTWEEN_DATA", LAB / "evtween/data"))
    sequences = sorted(p for p in (data / dataset / split).iterdir() if p.is_dir())
    if not sequences:
        raise ValueError("No sequences found")
    dest = PROJECT / "data_test_evt" / dataset / split
    dest.mkdir(parents=True, exist_ok=True)
    assets = setting("BENCHMARK_INSTALL", LAB / "evtween/evtween-benchmark/benchmarks/event_generation")
    results, errors = [], []
    for sequence in sequences:
        try:
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                run = Path(tmp) / "run"
                count = len(np.load(sequence / "frame_ts.npy", mmap_mode="r"))
                first = next(iter(sorted((sequence / "frames").glob("*.png"))), None)
                if first is None:
                    raise ValueError("No PNG frames")
                with Image.open(first) as image:
                    width, height = image.size
                # Original resolution, no crop (V2CE needs 260x346 and fails on larger frames).
                prepare(sequence, run, count=count, crop_size=(height, width))
                meta = json.loads((run / "input.json").read_text())
                times = np.load(run / "input/frame_ts.npy")
                (run / "input/evaluation_meta.json").write_text(json.dumps(
                    {"evaluation_window_in_run_s": [0, meta["duration"]]}))
                for method in methods:
                    folder = dest / method / sequence.name
                    folder.mkdir(parents=True, exist_ok=True)
                    print(f"{dataset}/{split}/{method}/{sequence.name}", flush=True)
                    name = "voxels.npz" if method == "v2v" else "events.npz"
                    try:
                        with tempfile.TemporaryDirectory(dir=tmp) as work:
                            source = generate_one(method, dataset, run, assets, Path(work),
                                                  folder / "run.log")
                            publish(source, folder / name, meta, times)
                        (folder / "input.json").write_text(json.dumps(meta, indent=2))
                        results.append(folder / name)
                    except Exception as exc:
                        errors.append(f"{sequence.name}/{method}: {exc}")
                        print(errors[-1], file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append(f"{sequence.name}: {exc}")
            print(errors[-1], file=sys.stderr, flush=True)
    if errors:
        raise RuntimeError(f"{len(results)} outputs generated; failures:\n" + "\n".join(errors))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset")
    cli.add_argument("split", choices=("train", "test"))
    cli.add_argument("--methods", nargs="+", choices=METHODS)
    cli.add_argument("--data-root", type=Path)
    generate_event_streams(**vars(cli.parse_args()))

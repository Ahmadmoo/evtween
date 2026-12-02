"""EV-FlowNet data access, numpy only (shared by train_evflownet.py and option3a_evflownet.py).

Event sources
  "real"     the camera's events of the prepared MVSEC folders: $EVTWEEN_DATA/mvsec/<split>/<seq>/ev_{t,x,y,p}.npy
  <method>   a generated stream: data_test_evt/<dataset>/<split>/<method>/<seq>/events.npz
All streams use the prepared folder's clock (seconds, 0 = first APS frame of the folder) and are read through
memory-mapped .npy files: the real events as prepared; a method's events.npz is unpacked once into
<seq>/npy/ next to it (an .npz cannot be memory-mapped, and every data-loader worker would otherwise hold whole
streams in memory). The APS frames always come from the prepared folder: every source is trained against the
same real grayscale frames, as in FracEvent.

Event image (EV-FlowNet, Zhu et al., RSS 2018, released data_loader.py; FracEvent Table S8), per pixel of the
window between two APS frames: ON count, OFF count, latest ON timestamp, latest OFF timestamp. Timestamps are
relative to the window start and divided by their maximum in the sample (EV-FlowNet:
`event_time_image /= reduce_max(event_time_image)`, i.e. before any crop). Counts are not normalised.

Training sample (FracEvent Table S8): APS frames k and k + gap with gap drawn from {2, 4, 6, 8, 10, 12} for every
sample, the events between them, a random 256 x 256 crop and a random horizontal flip applied to the events and
both frames alike (no rotation), grayscale frames kept in 0-255.
Test window (EV-FlowNet test protocol): frames k and k + dt (dt = 1 or 4), full-frame event image, then the
central 256 x 256 crop (TF resize_image_with_crop_or_pad: rows 2..257, columns 45..300).
"""
import json
import os
from pathlib import Path
import zlib

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LAB = PROJECT.parent
REAL = "real"
H, W, CROP = 260, 346, 256
TOP, LEFT = (H - CROP) // 2, (W - CROP) // 2  # 2, 45: central crop used at test time
GAPS = (2, 4, 6, 8, 10, 12)  # FracEvent Table S8: shared random training gaps (APS frames)


def prepared_root(dataset="mvsec"):
    """$EVTWEEN_DATA/<dataset> (as prepare_mvsec.py writes it)."""
    return Path(os.environ.get("EVTWEEN_DATA", LAB / "evtween" / "data")).expanduser() / dataset


def events_root(dataset="mvsec"):
    return PROJECT / "data_test_evt" / dataset


# ------------------------------------------------------------------------------------------- event streams

def npz_to_npy(npz):
    """Unpack events.npz once into <folder>/npy/ev_{t,x,y,p}.npy (redone when the .npz changes)."""
    npz = Path(npz)
    folder = npz.parent / "npy"
    st = npz.stat()
    stamp = dict(source=npz.name, size=st.st_size, mtime_ns=st.st_mtime_ns)
    stamp_file = folder / "stamp.json"
    if stamp_file.is_file() and json.loads(stamp_file.read_text()) == stamp and \
            all((folder / f"ev_{k}.npy").is_file() for k in "txyp"):
        return folder
    tmp = npz.parent / f".npy_tmp_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    with np.load(npz, allow_pickle=False) as z:
        for k, dtype in (("t", np.float64), ("x", np.int16), ("y", np.int16)):
            np.save(tmp / f"ev_{k}.npy", np.asarray(z[k]).astype(dtype, copy=False))
        np.save(tmp / "ev_p.npy", np.where(np.asarray(z["p"]) > 0, 1, -1).astype(np.int8))
    (tmp / "stamp.json").write_text(json.dumps(stamp))
    if folder.exists():
        for f in folder.iterdir():
            f.unlink()
        folder.rmdir()
    try:
        os.replace(tmp, folder)
    except OSError:  # another process finished first
        for f in tmp.iterdir():
            f.unlink()
        tmp.rmdir()
    return folder


class Stream:
    """Time-sorted events of one sequence of one source, memory-mapped (opened lazily, also after a fork)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self._arrays = None

    def _open(self):
        if self._arrays is None:
            self._arrays = {k: np.load(self.folder / f"ev_{k}.npy", mmap_mode="r") for k in "txyp"}
        return self._arrays

    def __len__(self):
        return len(self._open()["t"])

    def cut(self, t0, t1):
        """(t, x, y, on) of the events with t0 <= t < t1."""
        a = self._open()
        i, j = np.searchsorted(a["t"], [t0, t1])
        return (np.asarray(a["t"][i:j], np.float64), np.asarray(a["x"][i:j], np.int64),
                np.asarray(a["y"][i:j], np.int64), np.asarray(a["p"][i:j]) > 0)

    def __getstate__(self):  # pickled into data-loader workers without the memory maps
        return dict(folder=self.folder, _arrays=None)


def stream_for(source, prepared_folder, npz=None):
    if source == REAL:
        return Stream(prepared_folder)
    if npz is None or not Path(npz).is_file():
        raise FileNotFoundError(f"No events for {source}: {npz}")
    return Stream(npz_to_npy(npz))


def normalize_times(t, t0):
    """EV-FlowNet's time-channel value of each event: (t - t0) / max(t - t0) over the sample."""
    rel = np.asarray(t, np.float64) - t0
    top = rel.max() if len(rel) else 0.0
    return ((rel / top) if top > 0 else np.zeros_like(rel)).astype(np.float32)


def window_events(stream, t0, t1):
    """Events of [t0, t1) as (x, y, time-channel value, on)."""
    t, x, y, on = stream.cut(t0, t1)
    return x, y, normalize_times(t, t0), on


def event_image_np(x, y, tn, on, h=H, w=W):
    """Reference (4, h, w) event image: ON count, OFF count, latest ON time, latest OFF time."""
    img = np.zeros((4, h, w), np.float32)
    ch = np.where(on, 0, 1)
    np.add.at(img, (ch, y, x), 1.0)
    np.maximum.at(img, (ch + 2, y, x), tn)
    return img


def thin(arrays, n, key):
    """Random subset of n events (kept in time order), reproducible from key; unchanged if n or fewer."""
    if len(arrays[0]) <= n:
        return arrays
    rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
    idx = np.sort(rng.choice(len(arrays[0]), size=n, replace=False))
    return tuple(a[idx] for a in arrays)


# ------------------------------------------------------------------------------------------- sequences

def load_frame(folder, k):
    """APS frame k of a prepared folder as uint8 (H, W), values 0-255 (the PNGs repeat the gray value in RGB)."""
    return np.asarray(Image.open(Path(folder) / "frames" / f"{k:06d}.png").convert("L"))


def frame_times(folder):
    """Frame times of a prepared folder, s from its first frame."""
    t = np.load(Path(folder) / "frame_ts.npy").astype(np.float64)
    return t - t[0]


def prepared_sequences(dataset, split, data_root=None):
    root = Path(data_root) if data_root else prepared_root(dataset)
    folder = root / split
    seqs = sorted(p for p in folder.iterdir() if (p / "prepare.json").is_file()) if folder.is_dir() else []
    if not seqs:
        raise FileNotFoundError(f"No prepared sequences under {folder} (run prepare_mvsec.py)")
    return seqs


def source_files(source, dataset, split, data_root=None, ev_root=None):
    """[(name, prepared folder, events.npz or None)] of every prepared sequence of the split for one source.
    ev_root: generated events of the split (default data_test_evt/<dataset>/<split>), as in Options 1-3a."""
    ev_root = Path(ev_root) if ev_root else events_root(dataset) / split
    out, missing = [], []
    for folder in prepared_sequences(dataset, split, data_root):
        npz = None if source == REAL else ev_root / source / folder.name / "events.npz"
        if npz is not None and not npz.is_file():
            missing.append(folder.name)
        out.append((folder.name, folder, npz))
    if missing:
        raise FileNotFoundError(f"{source}: no events.npz for {len(missing)} of {len(out)} {split} sequences "
                                f"under {ev_root / source} (first: {missing[:3]}); generate them first")
    return out


# ------------------------------------------------------------------------------------------- training samples

class TrainSet:
    """All (sequence, frame k) training samples of one source; sample(epoch, i) draws gap, crop and flip."""

    def __init__(self, source, dataset="mvsec", split="train", data_root=None, ev_root=None, gaps=GAPS,
                 crop=CROP, flip=True, seed=0):
        self.source, self.gaps, self.crop, self.flip, self.seed = source, tuple(gaps), crop, flip, seed
        self.parts = []
        for name, folder, npz in source_files(source, dataset, split, data_root, ev_root):
            self.parts.append(dict(name=name, folder=folder, times=frame_times(folder),
                                   stream=stream_for(source, folder, npz)))
        # every frame k whose largest gap still fits in the sequence (EV-FlowNet: n_images - _MAX_SKIP_FRAMES)
        self.index = [(p, k) for p, part in enumerate(self.parts)
                      for k in range(len(part["times"]) - max(self.gaps))]
        if not self.index:
            raise ValueError(f"No training samples for {source}")

    def __len__(self):
        return len(self.index)

    def draw(self, epoch, i):
        """(gap, top, left, flip) of sample i in this epoch, reproducible (also after a resume)."""
        rng = np.random.default_rng([self.seed, epoch, i])
        gap = int(rng.choice(self.gaps))
        top = int(rng.integers(0, H - self.crop + 1))
        left = int(rng.integers(0, W - self.crop + 1))
        flip = bool(self.flip and rng.random() < 0.5)
        return gap, top, left, flip

    def sample(self, epoch, i):
        p, k = self.index[i]
        part = self.parts[p]
        gap, top, left, flip = self.draw(epoch, i)
        times = part["times"]
        x, y, tn, on = window_events(part["stream"], times[k], times[k + gap])
        c = self.crop
        keep = (x >= left) & (x < left + c) & (y >= top) & (y < top + c)
        x, y, tn, on = x[keep] - left, y[keep] - top, tn[keep], on[keep]
        prev = load_frame(part["folder"], k)[top:top + c, left:left + c]
        nxt = load_frame(part["folder"], k + gap)[top:top + c, left:left + c]
        if flip:
            x = c - 1 - x
            prev, nxt = prev[:, ::-1], nxt[:, ::-1]
        return dict(x=x.astype(np.int16), y=y.astype(np.int16), t=tn, on=on,
                    prev=np.ascontiguousarray(prev), next=np.ascontiguousarray(nxt),
                    gap=gap, sequence=part["name"], frame=k)

    def events_total(self):
        return int(sum(len(part["stream"]) for part in self.parts))

"""MVSEC ground-truth optical flow for any window between two APS frames (shared by Option 1, Option 2, training).

Ground truth: <seq>_gt_flow_dist.npz (Zhu et al. 2018), arrays `timestamps` (N,), `x_flow_dist`, `y_flow_dist`
(N, 260, 346). Entry i is the pixel displacement between timestamps[i] and timestamps[i + 1]. The flow over an
arbitrary window [t0, t1] (e.g. dt = 1 or dt = 4 APS frames) is obtained exactly as in EV-FlowNet's released
evaluation code (`estimate_corresponding_gt_flow` / `prop_flow`): scaled if the window lies inside one
ground-truth interval, otherwise chained through the intervals it spans by moving every pixel along the flow
(nearest-neighbour lookup); pixels whose path meets zero flow or leaves the image get zero flow, i.e. invalid.

Valid ground truth (as in EV-FlowNet's flow_error_dense): finite and non-zero flow.
Evaluation region (as in EV-FlowNet's test code): the central 256 x 256 crop (rows 2..257, columns 45..300 of the
346 x 260 image) and, for outdoor (driving) sequences, only the first 190 rows of that crop, which leaves out the
car hood.
outdoor_day1 is evaluated on its standard section: 800 frames from 222.4 s after the first frame (EV-FlowNet /
Zhu et al. 2019 convention; FracEvent's "official interval" -- its figures use frames 10342-10712, inside it).
Indoor sequences are used where ground truth exists.
"""
import json
from pathlib import Path

import numpy as np

CROP = 256
HOOD_ROWS = 190  # rows of the 256 x 256 crop kept for outdoor sequences (EV-FlowNet: is_car -> max_row = 190)
INTERVALS = {"outdoor_day1": (222.4, 800)}  # start in s from the first frame, number of frames


def is_outdoor(sequence):
    return sequence.startswith("outdoor")


def region(height, width, sequence, crop=True):
    """Boolean (H, W) mask of the pixels that are scored."""
    mask = np.zeros((height, width), bool)
    if crop and height >= CROP and width >= CROP:
        top, left = (height - CROP) // 2, (width - CROP) // 2
        rows = HOOD_ROWS if is_outdoor(sequence) else CROP
        mask[top:top + rows, left:left + CROP] = True
    else:
        mask[:] = True
        if is_outdoor(sequence):
            mask[min(height, (height - CROP) // 2 + HOOD_ROWS):] = False
    return mask


def valid_flow(u, v):
    """Pixels with usable ground truth: finite and non-zero (EV-FlowNet)."""
    finite = np.isfinite(u) & np.isfinite(v)
    return finite & ((np.where(finite, u, 0) != 0) | (np.where(finite, v, 0) != 0))


def _remap_nearest(img, xs, ys):
    """cv2.remap(img, xs, ys, INTER_NEAREST) with a constant 0 border."""
    xi, yi = np.rint(xs).astype(np.int64), np.rint(ys).astype(np.int64)
    h, w = img.shape
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    out = np.zeros(xs.shape, img.dtype)
    out[inside] = img[yi[inside], xi[inside]]
    return out


def _prop_flow(xf, yf, xs, ys, xmask, ymask, scale=1.0):
    fx, fy = _remap_nearest(xf, xs, ys), _remap_nearest(yf, xs, ys)
    xmask[fx == 0] = False
    ymask[fy == 0] = False
    xs += fx * scale
    ys += fy * scale


class GroundTruth:
    """One sequence's ground-truth flow; `between(t0, t1)` gives the (u, v) displacement from t0 to t1."""

    def __init__(self, path):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as z:
            self.ts = np.asarray(z["timestamps"], dtype=np.float64)
            self.x = np.asarray(z["x_flow_dist"], dtype=np.float32)
            self.y = np.asarray(z["y_flow_dist"], dtype=np.float32)
        if not (self.x.shape == self.y.shape and self.x.shape[0] == len(self.ts) and len(self.ts) >= 2):
            raise ValueError(f"{self.path}: timestamps {self.ts.shape}, flow {self.x.shape} / {self.y.shape}")
        self.shape = self.x.shape[1:]

    def covers(self, t0, t1):
        i = int(np.searchsorted(self.ts, t0, side="right")) - 1
        return i >= 0 and t1 > t0 and t1 < self.ts[-1]

    def between(self, t0, t1):
        """EV-FlowNet's estimate_corresponding_gt_flow; None if [t0, t1] is not covered by the ground truth."""
        if not self.covers(t0, t1):
            return None
        ts = self.ts
        i = int(np.searchsorted(ts, t0, side="right")) - 1
        gt_dt = ts[i + 1] - ts[i]
        xf, yf = self.x[i], self.y[i]
        dt = t1 - t0
        if gt_dt > dt:  # inside one ground-truth interval: scale
            return xf * np.float32(dt / gt_dt), yf * np.float32(dt / gt_dt)
        h, w = self.shape
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        x0, y0 = xs.copy(), ys.copy()
        xmask, ymask = np.ones((h, w), bool), np.ones((h, w), bool)
        _prop_flow(xf, yf, xs, ys, xmask, ymask, np.float32((ts[i + 1] - t0) / gt_dt))
        i += 1
        while ts[i + 1] < t1:
            _prop_flow(self.x[i], self.y[i], xs, ys, xmask, ymask)
            i += 1
        _prop_flow(self.x[i], self.y[i], xs, ys, xmask, ymask, np.float32((t1 - ts[i]) / (ts[i + 1] - ts[i])))
        u, v = xs - x0, ys - y0
        u[~xmask] = 0
        v[~ymask] = 0
        return u, v


def sequence_files(source):
    """(frame times on the MVSEC clock, prepare.json, ground-truth file) of a prepared sequence folder."""
    source = Path(source)
    info = json.loads((source / "prepare.json").read_text())
    frame_ts = np.load(source / "frame_ts.npy").astype(np.float64)
    gt = info.get("ground_truth_flow")
    if not gt or not Path(gt).is_file():  # downloaded after prepare: look next to the data file
        raw = Path(info["settings"]["source"]).parent
        name = info.get("parent_sequence", info["sequence"])
        gt = raw / f"{name}_gt_flow_dist.npz"
    return frame_ts + info["t0_absolute"], info, Path(gt)


def windows(sequence, frame_t, gt, dt, stride=1, intervals=None):
    """[(k, t0, t1)] for frame pairs (k, k + dt) inside the evaluation section and the ground truth."""
    intervals = INTERVALS if intervals is None else intervals
    first, last = 0, len(frame_t) - 1
    if sequence in intervals:
        start_s, n_frames = intervals[sequence]
        first = int(np.searchsorted(frame_t - frame_t[0], start_s - 1e-9))
        last = min(last, first + int(n_frames) - 1)
    out = []
    for k in range(first, last - dt + 1, stride):
        t0, t1 = float(frame_t[k]), float(frame_t[k + dt])
        if gt.covers(t0, t1):
            out.append((k, t0, t1))
    return out


def flow_to_color(u, v, valid=None, max_mag=None):
    """Standard flow colouring (hue = direction, brightness = magnitude) as uint8 RGB; invalid pixels black."""
    mag = np.hypot(u, v)
    if valid is None:
        valid = np.isfinite(mag)
    if max_mag is None:
        max_mag = float(np.percentile(mag[valid], 95)) if valid.any() else 1.0
    hue = (np.arctan2(-v, -u) / np.pi + 1) / 2  # 0..1
    val = np.clip(mag / max(max_mag, 1e-6), 0, 1)
    h6 = hue * 6
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    p, q, t = np.zeros_like(val), val * (1 - f), val * f
    rgb = np.select([i[..., None] == k for k in range(6)],
                    [np.stack(c, -1) for c in ((val, t, p), (q, val, p), (p, val, t), (p, q, val),
                                               (t, p, val), (val, p, q))])
    rgb[~valid] = 0
    return (rgb * 255).astype(np.uint8)

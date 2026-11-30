"""Tests for flow_gt.py:  python -m pytest benchmarks/optical_flow/test_flow_gt.py -q"""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flow_gt  # noqa: E402

H, W = 260, 346


def write_gt(path, ts, vx, vy, field=None):
    """Ground truth for a constant velocity (px/s); entry i = displacement from ts[i] to ts[i + 1]."""
    gdt = np.diff(ts, append=ts[-1] + (ts[-1] - ts[-2]))
    x = np.ones((len(ts), H, W), np.float32) * (vx * gdt).astype(np.float32)[:, None, None]
    y = np.ones((len(ts), H, W), np.float32) * (vy * gdt).astype(np.float32)[:, None, None]
    if field is not None:
        x, y = x * field, y * field
    np.savez(path, timestamps=ts, x_flow_dist=x, y_flow_dist=y)
    return path


def test_scaled_and_chained_match_constant_motion(tmp_path):
    rng = np.random.default_rng(0)
    ts = 1000.0 + np.cumsum(rng.uniform(0.04, 0.06, 60))  # irregular ~20 Hz ground truth
    gt = flow_gt.GroundTruth(write_gt(tmp_path / "gt.npz", ts, vx=30.0, vy=-12.0))
    # inside one interval: scaled
    t0 = ts[10] + 0.005
    u, v = gt.between(t0, t0 + 0.02)
    assert np.allclose(u, 30 * 0.02, atol=1e-5) and np.allclose(v, -12 * 0.02, atol=1e-5)
    # across several intervals: chained, exact for constant motion away from the borders
    t0, t1 = ts[10] + 0.013, ts[16] + 0.021
    u, v = gt.between(t0, t1)
    assert u[130, 170] == pytest.approx(30 * (t1 - t0), abs=1e-3)
    assert v[130, 170] == pytest.approx(-12 * (t1 - t0), abs=1e-3)
    # pixels carried out of the image are invalid (zero), as in EV-FlowNet
    assert u[130, W - 1] == 0 and not flow_gt.valid_flow(u, v)[130, W - 1]
    assert not gt.covers(ts[0] - 1, ts[1]) and not gt.covers(ts[5], ts[-1] + 1)
    assert gt.between(ts[-2], ts[-1] + 1) is None


def test_zero_flow_blocks_propagation(tmp_path):
    ts = np.arange(0, 3, 0.05)
    field = np.ones((H, W))
    field[:, 200:] = 0  # right part has no ground truth
    gt = flow_gt.GroundTruth(write_gt(tmp_path / "gt.npz", ts, vx=100.0, vy=0.0, field=field))
    u, v = gt.between(0.51, 0.69)  # several intervals; pixels moving into the right part lose their flow
    valid = flow_gt.valid_flow(u, v)
    assert valid[100, 50] and not valid[100, 195] and not valid[100, 250]


def test_region_and_intervals(tmp_path):
    indoor = flow_gt.region(H, W, "indoor_flying1")
    outdoor = flow_gt.region(H, W, "outdoor_day1")
    assert indoor.sum() == 256 * 256 and outdoor.sum() == 190 * 256
    assert indoor[2, 45] and not indoor[1, 45] and not indoor[2, 44] and indoor[257, 300] and not indoor[258, 300]
    assert outdoor[191, 100] and not outdoor[192, 100]
    frame_t = 5000.0 + np.arange(0, 300, 1 / 45)
    gt = flow_gt.GroundTruth(write_gt(tmp_path / "gt.npz", 5000.0 + np.arange(0, 302, 2.0), 1.0, 1.0))
    w1 = flow_gt.windows("outdoor_day1", frame_t, gt, 1)
    w4 = flow_gt.windows("outdoor_day1", frame_t, gt, 4)
    assert len(w1) == 799 and len(w4) == 796
    assert w1[0][1] - frame_t[0] == pytest.approx(222.4, abs=1 / 45)
    assert len(flow_gt.windows("indoor_flying1", frame_t, gt, 1, stride=10)) == len(range(0, len(frame_t) - 1, 10))


def test_flow_colors():
    u, v = np.ones((4, 5)), np.zeros((4, 5))
    rgb = flow_gt.flow_to_color(u, v)
    assert rgb.shape == (4, 5, 3) and rgb.dtype == np.uint8 and rgb.max() == 255
    rgb = flow_gt.flow_to_color(u, v, valid=np.zeros((4, 5), bool))
    assert rgb.max() == 0

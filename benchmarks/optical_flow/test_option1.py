"""Tests for Option 1 (option1_warp.py) on a synthetic sequence with known motion:
    python -m pytest benchmarks/optical_flow/test_option1.py -q
real and "good" events come from points moving at a known velocity; "bad" has the same events with their
timestamps shuffled inside each window (wrong timing); "dense" is "good" with 3x the events.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import option1_warp as o1  # noqa: E402
from test_flow_gt import H, W, write_gt  # noqa: E402

VX, VY = 120.0, -40.0  # px/s


def moving_points(rng, n_points, n_events, t_end):
    """Events of the same n_points scene points (fixed positions) at random times drawn from rng."""
    pts = np.random.default_rng(99)
    p0 = np.stack([pts.uniform(60, 280, n_points), pts.uniform(30, 230, n_points)], 1)
    which = rng.integers(0, n_points, n_events)
    t = np.sort(rng.uniform(0, t_end, n_events))
    x = np.rint(p0[which, 0] + VX * t).astype(np.int64)
    y = np.rint(p0[which, 1] + VY * t).astype(np.int64)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    return t[ok], x[ok], y[ok], rng.choice(np.array([-1, 1], np.int8), ok.sum())


def make_dataset(tmp_path, seq="indoor_flying1", n_frames=40, rate=30.0):
    rng = np.random.default_rng(3)
    t0_abs = 1500.0
    frame_ts = np.arange(n_frames) / rate
    src = tmp_path / "data" / "mvsec" / "test" / seq
    (src / "frames").mkdir(parents=True)
    for k in range(n_frames):
        Image.fromarray(np.full((H, W, 3), 40 + k, np.uint8)).save(src / "frames" / f"{k:06d}.png")
    np.save(src / "frame_ts.npy", frame_ts)
    gt = write_gt(tmp_path / f"{seq}_gt_flow_dist.npz", t0_abs - 0.2 + np.arange(0, frame_ts[-1] + 0.5, 0.05), VX, VY)
    (src / "prepare.json").write_text(json.dumps(dict(
        sequence=seq, t0_absolute=t0_abs, ground_truth_flow=str(gt),
        settings=dict(source=str(tmp_path / "mvsec_raw" / f"{seq}_data.hdf5")))))
    t, x, y, p = moving_points(rng, 300, 40000, frame_ts[-1])
    for k, arr in zip("txyp", (t, x.astype(np.int16), y.astype(np.int16), p)):
        np.save(src / f"ev_{k}.npy", arr)
    meta = dict(source=str(src), width=W, height=H, duration=float(frame_ts[-1]))
    root = tmp_path / "evt"

    def save(method, t, x, y, p):
        folder = root / method / seq
        folder.mkdir(parents=True)
        o = np.argsort(t, kind="stable")
        np.savez(folder / "events.npz", t=t[o], x=x[o].astype(np.int32), y=y[o].astype(np.int32), p=p[o])
        (folder / "input.json").write_text(json.dumps(meta))

    good = moving_points(np.random.default_rng(4), 300, 40000, frame_ts[-1])
    save("good", *good)
    tb, xb, yb, pb = good
    win = np.searchsorted(frame_ts, tb, side="right")  # shuffle times inside each frame window
    tb = tb.copy()
    for w_ in np.unique(win):
        idx = np.flatnonzero(win == w_)
        tb[idx] = np.random.default_rng(int(w_)).permutation(tb[idx])
    save("bad", tb, xb, yb, pb)
    save("dense", *moving_points(np.random.default_rng(5), 300, 120000, frame_ts[-1]))
    tf = frame_ts[np.clip(np.searchsorted(frame_ts, good[0], side="right") - 1, 0, n_frames - 1)]
    save("framestamp", tf, *good[1:])  # every event carries the time of the frame before it (no timing)
    return root


def test_ranking_on_known_motion(tmp_path):
    root = make_dataset(tmp_path)
    out = o1.main(["mvsec", "--events-root", str(root), "--out", str(tmp_path / "rep"), "--workers", "1",
                   "--samples", "2"])
    s = pd.read_csv(out / "summary.csv")
    mean = s[s.sequence == "mean over sequences"].set_index(["dt", "source"])
    for dt in (1, 4):
        real, good, bad, dense, fs = (mean.loc[(dt, m)] for m in ("real", "good", "bad", "dense", "framestamp"))
        floor = 1.1 if dt == 1 else 2.0                           # ~4 px of motion at dt = 1, ~16 px at dt = 4
        assert real.fwl_mean > floor and good.fwl_mean > floor    # correct timing: sharper after warping
        assert bad.fwl_mean < 0.75 * good.fwl_mean                # shuffled timing: much less
        assert good.similarity_to_real_mean > 0.5 and good.similarity_to_real_mean > bad.similarity_to_real_mean
        assert dense.events_vs_real_mean == pytest.approx(3, rel=0.1)
        # with the same number of events, good and dense are alike (dense not favoured for its count)
        assert dense.fwl_same_count_mean == pytest.approx(good.fwl_same_count_mean, rel=0.15)
        assert good.fwl_vs_real_mean == pytest.approx(1, rel=0.2)
        # share of the real sharpening gain: ~1 for correct timing, lower when timing is wrong
        assert good.gain_share_same_count_mean == pytest.approx(1, abs=0.15)
        assert dense.gain_share_same_count_mean == pytest.approx(1, abs=0.15)
        assert bad.gain_share_mean < 0.5 and real.gain_share_mean == pytest.approx(1)
    assert mean.loc[(1, "framestamp")].fwl_mean == pytest.approx(1)  # all events of a frame at one time
    assert mean.loc[(1, "framestamp")].gain_share_mean == pytest.approx(0, abs=1e-6)
    assert set(mean.index.get_level_values("dt")) == {1, 4, 8}
    timing = pd.read_csv(out / "timing.csv").set_index("source")
    assert timing.loc["framestamp", "tenth_1"] == pytest.approx(100)
    assert timing.loc["framestamp", "unique_timestamps"] <= 40
    assert timing.loc["real", ["tenth_1", "tenth_5", "tenth_10"]].between(7, 13).all()
    w = pd.read_csv(out / "windows.csv")
    assert set(w.source) == {"real", "good", "bad", "dense", "framestamp"} and set(w.dt) == {1, 4, 8}
    assert (w.groupby(["dt", "frame"]).same_count_n.nunique() == 1).all()
    assert len(list((out / "figures").glob("*.png"))) == 2
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["option"].startswith("Option 1") and cfg["methods"] == ["bad", "dense", "framestamp", "good"]
    ci = pd.read_csv(out / "ci.csv")
    gb = ci[(ci.dt == 8) & (ci.a == "bad") & (ci.b == "good") & (ci.metric == "fwl_same_count")].iloc[0]
    assert gb["diff"] < 0 and gb["significant"]  # shuffled timing is clearly less sharp
    # rebuilding the summary from windows.csv gives the same table
    before = (out / "summary.csv").read_text()
    o1.main(["--resummarize", str(out)])
    assert (out / "summary.csv").read_text() == before


def test_stride_methods_and_missing_gt(tmp_path, capsys):
    root = make_dataset(tmp_path)
    out = o1.main(["mvsec", "--events-root", str(root), "--out", str(tmp_path / "rep"), "--workers", "1",
                   "--methods", "good", "--dts", "1", "--stride", "5", "--samples", "0"])
    w = pd.read_csv(out / "windows.csv")
    assert set(w.source) == {"real", "good"} and set(w.dt) == {1} and set(w.frame % 5) == {0}
    (tmp_path / "indoor_flying1_gt_flow_dist.npz").unlink()
    with pytest.raises(SystemExit, match="no ground-truth flow file"):
        o1.main(["mvsec", "--events-root", str(root), "--out", str(tmp_path / "rep2"), "--workers", "1"])


def test_splat_and_fwl():
    img = o1.splat(np.array([1.5, 3.0]), np.array([2.0, 2.25]), 5, 6)
    assert img.sum() == pytest.approx(2) and img[2, 1] == pytest.approx(0.5) and img[2, 3] == pytest.approx(0.75)
    mask = np.ones((5, 6), bool)
    flat, peak = np.ones((5, 6)), np.zeros((5, 6))
    peak[2, 2] = 30
    assert o1.fwl(flat + np.eye(5, 6), peak, mask) > 1
    assert o1.blur(peak).sum() == pytest.approx(30)

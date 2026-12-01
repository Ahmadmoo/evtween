"""Tests for Option 2 (option2_eraft.py) without torch: a stand-in predictor replaces E-RAFT.
    python -m pytest benchmarks/optical_flow/test_option2.py -q
The stand-in returns the ground-truth flow for real and "good" events and zero flow otherwise, and checks
that every stream gets back its own warm-start state, also when one sequence ends before the others.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import option2_eraft as o2  # noqa: E402
from test_option1 import make_dataset  # noqa: E402


class FakePredictor:
    bins = 2

    def __init__(self, model):
        self.model = model
        self.codes = {}
        self.steps = 0

    def code(self, m):
        return self.codes.setdefault((m["sequence"], m["source"]), float(len(self.codes) + 1))

    def cpu_part(self, t, x, y, p):
        return None if len(t) == 0 else (np.asarray(x, int), np.asarray(y, int), np.asarray(p, int))

    def gpu_part(self, obj):
        vol = np.zeros((self.bins, o2.CROP, o2.CROP), np.float32)
        if obj is not None:
            x, y, p = obj
            m = (y >= o2.TOP) & (y < o2.TOP + o2.CROP) & (x >= o2.LEFT) & (x < o2.LEFT + o2.CROP)
            np.add.at(vol, ((p[m] > 0).astype(int), y[m] - o2.TOP, x[m] - o2.LEFT), 1)
        return vol

    def stack(self, volumes):
        return np.stack(volumes)

    def step(self, old, new, flow_init, meta):
        assert old.shape == new.shape == (len(meta), self.bins, o2.CROP, o2.CROP)
        codes = np.array([self.code(m) for m in meta])
        if self.steps == 0:
            assert flow_init is None
        else:  # warm start must belong to the same stream
            assert np.array_equal(flow_init[:, 0, 0, 0], codes), (flow_init[:, 0, 0, 0], codes)
        self.steps += 1
        flows = np.stack([m["gt"] if m["source"] in ("real", "good") else np.zeros_like(m["gt"]) for m in meta])
        state = np.zeros((len(meta), 2, 32, 32))
        state[:, 0, 0, 0] = codes
        return flows, state

    @staticmethod
    def select(state, keep):
        return state[keep]


def two_sequences(tmp_path):
    root = make_dataset(tmp_path, "indoor_flying1", n_frames=40)
    make_dataset(tmp_path, "indoor_flying2", n_frames=25)  # shorter: ends first
    return root


def test_end_to_end_with_stand_in(tmp_path):
    root = two_sequences(tmp_path)
    out = o2.main(["mvsec", "--events-root", str(root), "--out", str(tmp_path / "rep"), "--samples", "2",
                   "--threads", "4"], predictor_factory=FakePredictor)
    w = pd.read_csv(out / "windows.csv")
    assert set(w.model) == {45, 20} and set(w.sequence) == {"indoor_flying1", "indoor_flying2"}
    assert set(w.source) == {"real", "good", "bad", "dense", "framestamp"}
    # 45 Hz: one window per APS frame pair k -> k+1 with a previous window (k >= 1)
    n45 = w[(w.model == 45) & (w.source == "real")].groupby("sequence").size().to_dict()
    assert n45 == {"indoor_flying1": 38, "indoor_flying2": 23}
    s = pd.read_csv(out / "summary.csv")
    mean = s[s.sequence == "mean over sequences"].set_index(["model", "source"])
    for m in (45, 20):
        assert mean.loc[(m, "real"), "epe_dense_mean"] == pytest.approx(0, abs=1e-6)
        assert mean.loc[(m, "good"), "epe_to_real_dense_mean"] == pytest.approx(0, abs=1e-6)
        # zero flow: error = |ground truth| = speed x window length (VX, VY from test_option1)
        speed = np.hypot(120.0, -40.0)
        win = w[(w.model == m) & (w.source == "bad")].window_ms.mean() / 1e3
        assert mean.loc[(m, "bad"), "epe_dense_mean"] == pytest.approx(speed * win, rel=0.02)
        assert mean.loc[(m, "bad"), "epe_to_real_dense_mean"] == pytest.approx(speed * win, rel=0.02)
    assert (w[w.source == "real"].pixels_sparse_real == w[w.source == "real"].pixels_sparse_own).all()
    assert (w.pixels_sparse_real <= w.pixels_dense).all()
    assert len(list((out / "figures").glob("eraft45_*.png"))) == 4
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["option"].startswith("Option 2") and cfg["crop"] == {"top": 2, "left": 45, "size": 256}
    before = (out / "summary.csv").read_text()
    o2.main(["--resummarize", str(out)])
    assert (out / "summary.csv").read_text() == before


def test_same_count(tmp_path):
    root = two_sequences(tmp_path)
    out = o2.main(["mvsec", "--events-root", str(root), "--out", str(tmp_path / "rep"), "--samples", "0",
                   "--same-count", "--models", "45"], predictor_factory=FakePredictor)
    assert json.loads((out / "config.json").read_text())["same_count"] is True
    w = pd.read_csv(out / "windows.csv")
    real = w[w.source == "real"].set_index(["sequence", "index"]).events
    for src in ("dense", "good", "bad", "framestamp"):
        s = w[w.source == src].set_index(["sequence", "index"])
        assert (s.events == np.minimum(s.events_original, real.reindex(s.index))).all()
    dense = w[w.source == "dense"]
    assert (dense.events_original > dense.events).all()  # 3x the events: thinned
    assert (w[w.source == "real"].events == w[w.source == "real"].events_original).all()
    ci = pd.read_csv(out / "ci.csv")
    good_bad = ci[(ci.a == "bad") & (ci.b == "good") & (ci.metric == "epe_dense") &
                  (ci.sequence == "mean over sequences")].iloc[0]
    assert good_bad["diff"] > 0 and good_bad["significant"]  # zero flow is worse than ground truth


def test_windows_and_ranges(tmp_path):
    from test_flow_gt import write_gt
    import flow_gt
    frame_rel = np.arange(12000) / 45.0
    origin = 1000.0
    gt = flow_gt.GroundTruth(write_gt(tmp_path / "gt.npz", origin - 0.3 + np.arange(0, 270, 2.0), 1.0, 1.0))
    w45 = o2.model_windows("45", "outdoor_day1", frame_rel, frame_rel + origin, gt, origin)
    assert [w["index"] for w in w45] == list(range(10167, 10954))
    assert w45[0]["new"] == (frame_rel[10167], frame_rel[10168]) and w45[0]["old"][1] == w45[0]["new"][0]
    w20 = o2.model_windows("20", "outdoor_day1", frame_rel, frame_rel + origin, gt, origin)
    assert all(4356 <= w["index"] < 4706 for w in w20)  # only those inside this short synthetic ground truth
    w_in = o2.model_windows("45", "indoor_flying1", frame_rel[:50], frame_rel[:50] + origin, gt, origin)
    assert [w["index"] for w in w_in] == list(range(1, 49))


def test_metrics_and_cut():
    gt = np.zeros((2, 4, 4))
    gt[0] = 4.0
    pred = np.zeros((2, 4, 4))
    pred[0, :, :2] = 4.0  # half the pixels exact, half off by 4 px
    m = o2.flow_metrics(pred, gt, {"dense": np.ones((4, 4), bool)})
    assert m["epe_dense"] == pytest.approx(2) and m["pe3_dense"] == pytest.approx(50)
    assert m["pe1_dense"] == pytest.approx(50) and m["outlier_dense"] == pytest.approx(50)

    class G(o2.Group):
        def __init__(self):
            self.events = {"real": (np.array([0.1, 0.2, 0.2, 0.3]), np.arange(4), np.arange(4), np.ones(4))}
    t = G().cut("real", 0.1, 0.2)[0]
    assert list(t) == [0.2, 0.2]  # events in (a, b], as E-RAFT's event files

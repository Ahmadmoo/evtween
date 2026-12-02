"""Tests for the EV-FlowNet step (evflownet_data.py, train_evflownet.py, evflownet.py, option3a_evflownet.py).
    python -m pytest benchmarks/optical_flow/test_evflownet.py -q
The numpy parts (data, sampling, Option 3a scoring with a stand-in network) always run; the PyTorch parts
(network, loss, event images on the GPU path, a few training steps, the frozen predictor) run where torch is
installed and are skipped otherwise.
"""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evflownet_data as data  # noqa: E402
import option3a_evflownet as o3  # noqa: E402
import train_evflownet as tr  # noqa: E402
from test_option1 import VX, VY, make_dataset  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="PyTorch not installed")


def train_split(tmp_path, seq="outdoor_day2_s00", n_frames=40):
    """The synthetic sequence of test_option1 moved to a train split: prepared root + events root."""
    make_dataset(tmp_path, seq, n_frames=n_frames)
    prepared = tmp_path / "data" / "mvsec"
    (prepared / "train").mkdir(parents=True, exist_ok=True)
    shutil.move(str(prepared / "test" / seq), str(prepared / "train" / seq))
    ev_root = tmp_path / "evroot" / "train"  # generated events of the split, as data_test_evt/mvsec/train
    for method_dir in (tmp_path / "evt").iterdir():
        dest = ev_root / method_dir.name / seq
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(method_dir / seq), str(dest))
    return prepared, ev_root


def coded_frames(folder, n):
    """Frames whose value encodes the column (x % 251) and the row parity, to check crop / flip alignment."""
    ys, xs = np.mgrid[0:data.H, 0:data.W]
    img = ((xs % 251) + 0 * ys).astype(np.uint8)
    for k in range(n):
        Image.fromarray(np.repeat(img[..., None], 3, -1)).save(Path(folder) / "frames" / f"{k:06d}.png")


# ------------------------------------------------------------------------------------------- data

def test_trainset_samples(tmp_path):
    prepared, ev_root = train_split(tmp_path)
    folder = prepared / "train" / "outdoor_day2_s00"
    coded_frames(folder, 40)
    ts = data.TrainSet("real", data_root=prepared, ev_root=ev_root, seed=1)
    assert len(ts) == 40 - max(data.GAPS)  # every frame whose largest gap still fits
    times = data.frame_times(folder)
    flips = set()
    for i in range(len(ts)):
        s = ts.sample(3, i)
        gap, top, left, flip = ts.draw(3, i)
        flips.add(flip)
        assert s["gap"] == gap in data.GAPS
        assert s["prev"].shape == s["next"].shape == (data.CROP, data.CROP) and s["prev"].dtype == np.uint8
        assert ((0 <= s["x"]) & (s["x"] < data.CROP) & (0 <= s["y"]) & (s["y"] < data.CROP)).all()
        assert ((0 <= s["t"]) & (s["t"] <= 1)).all()
        # frames and events are cropped / flipped alike: the frame value at each event is its original column
        orig_x = left + (data.CROP - 1 - s["x"].astype(int) if flip else s["x"].astype(int))
        assert np.array_equal(s["prev"][s["y"], s["x"]], (orig_x % 251).astype(np.uint8))
        # the events are those of [frame k, frame k + gap), with their original count inside the crop
        t, x, y, on = data.Stream(folder).cut(times[s["frame"]], times[s["frame"] + gap])
        inside = (x >= left) & (x < left + data.CROP) & (y >= top) & (y < top + data.CROP)
        assert len(s["x"]) == inside.sum()
        if inside.any():  # normalised by the latest time of the whole (uncropped) window
            t0 = times[s["frame"]]
            assert s["t"].max() == pytest.approx((t[inside].max() - t0) / (t.max() - t0), rel=1e-5)
    assert flips == {True, False}
    # reproducible draws (resume), different per epoch
    assert ts.draw(3, 5) == ts.draw(3, 5)
    assert [ts.draw(e, 5) for e in range(6)] != [ts.draw(0, 5)] * 6


def test_method_source_and_npy_cache(tmp_path):
    prepared, ev_root = train_split(tmp_path)
    ts = data.TrainSet("dense", data_root=prepared, ev_root=ev_root)
    npy = ev_root / "dense" / "outdoor_day2_s00" / "npy"
    assert (npy / "ev_t.npy").is_file() and json.loads((npy / "stamp.json").read_text())["source"] == "events.npz"
    with np.load(ev_root / "dense" / "outdoor_day2_s00" / "events.npz") as z:
        assert ts.events_total() == len(z["t"])
        assert np.array_equal(np.load(npy / "ev_x.npy"), z["x"])
        assert np.array_equal(np.load(npy / "ev_p.npy") > 0, z["p"] > 0)
    mtime = (npy / "ev_t.npy").stat().st_mtime_ns
    data.npz_to_npy(ev_root / "dense" / "outdoor_day2_s00" / "events.npz")  # unchanged: not redone
    assert (npy / "ev_t.npy").stat().st_mtime_ns == mtime
    with pytest.raises(FileNotFoundError):
        data.TrainSet("nonexistent", data_root=prepared, ev_root=ev_root)


def test_event_image_and_thin():
    x, y = np.array([3, 3, 3, 5]), np.array([1, 1, 1, 2])
    t = np.array([0.1, 0.7, 0.4, 1.0], np.float32)
    on = np.array([True, True, False, False])
    img = data.event_image_np(x, y, t, on, 4, 8)
    assert img[0, 1, 3] == 2 and img[1, 1, 3] == 1 and img[1, 2, 5] == 1
    assert img[2, 1, 3] == pytest.approx(0.7) and img[3, 1, 3] == pytest.approx(0.4)
    assert img.sum() == pytest.approx(4 + 0.7 + 0.4 + 1.0)
    arrays = (np.arange(100.0), np.arange(100))
    a = data.thin(arrays, 30, "k")
    assert len(a[0]) == 30 and np.all(np.diff(a[0]) > 0) and np.array_equal(a[0], data.thin(arrays, 30, "k")[0])
    assert data.thin(arrays, 200, "k")[0] is arrays[0]
    assert np.allclose(data.normalize_times(np.array([2.0, 2.5, 3.0]), 2.0), [0, 0.5, 1])


def test_epoch_sampler_resume():
    full = [k for _, k in zip(range(25), tr.EpochSampler(10, seed=7))]
    resumed = [k for _, k in zip(range(17), tr.EpochSampler(10, seed=7, start=8))]
    assert resumed == full[8:]
    assert sorted(i for e, i in full[:10]) == list(range(10)) and {e for e, _ in full} == {0, 1, 2}


# ------------------------------------------------------------------------------------------- Option 3a

class FakePredictor:
    """Stand-in network: flow = (number of input events in the crop / 1000, 0) everywhere."""

    def __init__(self, ckpt):
        self.calls = 0

    def __call__(self, items, h, w, top, left, crop):
        self.calls += 1
        out = np.zeros((len(items), 2, crop, crop), np.float32)
        for i, it in enumerate(items):
            assert ((0 <= it["x"]) & (it["x"] < w) & (0 <= it["y"]) & (it["y"] < h)).all()
            if len(it["t"]):  # latest event = 1, or all 0 when every event sits at the window start
                assert it["t"].min() >= 0 and it["t"].max() in (pytest.approx(1.0), 0.0)
            img = data.event_image_np(it["x"], it["y"], it["t"], it["on"], h, w)[:, top:top + crop, left:left + crop]
            out[i, 0] = img[:2].sum() / 1000
        return out


def test_option3a_end_to_end(tmp_path):
    root = make_dataset(tmp_path, "indoor_flying1", n_frames=40)
    make_dataset(tmp_path, "indoor_flying2", n_frames=25)
    args = ["mvsec", "--events-root", str(root), "--data-root", str(tmp_path / "data" / "mvsec"),
            "--samples", "2", "--threads", "4", "--batch", "7"]
    out = o3.main(args + ["--out", str(tmp_path / "rep")], predictor_factory=FakePredictor)
    w = pd.read_csv(out / "windows.csv")
    assert set(w.source) == {"real", "good", "bad", "dense", "framestamp", "zero_flow"}
    n = w[w.source == "real"].groupby(["dt", "sequence"]).size().to_dict()
    assert n == {(1, "indoor_flying1"): 39, (1, "indoor_flying2"): 24, (4, "indoor_flying1"): 36,
                 (4, "indoor_flying2"): 21}
    real = w[w.source == "real"]
    assert (real.epe_to_real == 0).all() and (real.pixels_own == real.pixels_real).all()
    assert (w.pixels_real <= w.pixels_dense).all()
    s = pd.read_csv(out / "summary.csv")
    mean = s[s.sequence == "mean over sequences"].set_index(["dt", "source"])
    speed = np.hypot(VX, VY)
    for dt in (1, 4):  # zero flow: error = |ground truth| = speed x window length (30 Hz frames)
        assert mean.loc[(dt, "zero_flow"), "epe_dense"] == pytest.approx(speed * dt / 30, rel=0.02)
    assert mean.loc[(1, "dense"), "events_vs_real"] > 2
    gate = pd.read_csv(out / "gate.csv")
    g = gate.set_index(["dt", "sequence"])
    assert g.loc[(1, "indoor_flying1"), "fracevent_aee"] == 1.03
    assert g.loc[(4, "indoor_flying2"), "fracevent_aee"] == 5.49
    assert g.loc[(1, "mean over sequences"), "fracevent_aee"] == 1.17
    assert (pd.read_csv(out / "ci.csv").metric.isin(["epe_real", "epe_to_real"])).all()
    assert len(list((out / "figures").glob("*.png"))) == 4  # 2 per sequence at the first dt
    # same count: every method thinned to the real count of each window
    out2 = o3.main(args + ["--out", str(tmp_path / "rep2"), "--same-count", "--dts", "1"],
                   predictor_factory=FakePredictor)
    w2 = pd.read_csv(out2 / "windows.csv")
    ev = w2[w2.source != "zero_flow"].pivot_table(index=["sequence", "frame"], columns="source", values="events")
    assert (ev["dense"] == ev["real"]).all() and (ev["good"] <= ev["real"]).all()
    # real events only (gate run) and resummarize
    out3 = o3.main(args + ["--out", str(tmp_path / "rep3"), "--methods", "real", "--dts", "4", "--max-windows", "5"],
                   predictor_factory=FakePredictor)
    assert set(pd.read_csv(out3 / "windows.csv").source) == {"real", "zero_flow"}
    assert o3.main(["--resummarize", str(out3)]) == out3


# ------------------------------------------------------------------------------------------- PyTorch parts

@needs_torch
def test_network_shapes_and_event_images():
    import evflownet as net
    model = net.EVFlowNet()
    flows = model(torch.zeros(2, 4, 256, 256))
    assert [tuple(f.shape) for f in flows] == [(2, 2, 32, 32), (2, 2, 64, 64), (2, 2, 128, 128), (2, 2, 256, 256)]
    assert 10e6 < sum(p.numel() for p in model.parameters()) < 20e6
    rng = np.random.default_rng(0)
    items = []
    for n in (0, 50, 500):
        items.append(dict(x=rng.integers(0, 40, n), y=rng.integers(0, 30, n), t=rng.random(n).astype(np.float32),
                          on=rng.random(n) < 0.5))
    ev = net.collate_events(items, "cpu")
    img = net.event_images(ev["x"], ev["y"], ev["t"], ev["on"], ev["batch"], 3, 30, 40).numpy()
    for i, it in enumerate(items):
        assert np.allclose(img[i], data.event_image_np(it["x"], it["y"], it["t"], it["on"], 30, 40))


@needs_torch
def test_warp_and_loss():
    import evflownet as net
    rng = np.random.default_rng(1)
    base = torch.tensor(rng.random((1, 1, 40, 60)) * 255, dtype=torch.float32)
    nxt = torch.roll(base, shifts=(2, 3), dims=(2, 3))  # content moves by (u, v) = (3, 2)
    flow = torch.zeros(1, 2, 40, 60)
    flow[:, 0], flow[:, 1] = 3, 2
    warped = net.warp(nxt, flow)
    assert torch.allclose(warped[..., :35, :55], base[..., :35, :55], atol=1e-3)
    true = net.photometric_loss(base, nxt, [flow])
    none = net.photometric_loss(base, nxt, [torch.zeros_like(flow)])
    assert true < none
    assert net.smoothness_loss([flow]) < net.smoothness_loss([torch.randn(1, 2, 40, 60) * 5])


@needs_torch
def test_train_steps_and_frozen_predictor(tmp_path):
    import evflownet as net
    prepared, ev_root = train_split(tmp_path)
    run = tmp_path / "run"
    common = ["--source", "real", "--data-root", str(prepared), "--events-root", str(ev_root), "--device", "cpu",
              "--workers", "0", "--batch", "2", "--log-every", "1", "--save-every", "2", "--out", str(run)]
    tr.main(common + ["--steps", "3"])
    assert (run / "final.pt").is_file() and (run / "last.pt").is_file()
    log = pd.read_csv(run / "log.csv")
    assert list(log.step) == [1, 2, 3] and np.isfinite(log.loss).all()
    tr.main(common + ["--steps", "4"])  # resumes from step 3
    assert list(pd.read_csv(run / "log.csv").step)[-1] == 4
    pred = net.Predictor(run / "final.pt", "cpu")
    assert pred.step == 4 and pred.config["source"] == "real"
    flows = pred([dict(x=np.array([50, 60]), y=np.array([20, 30]), t=np.array([0.5, 1.0], np.float32),
                       on=np.array([True, False]))], data.H, data.W, data.TOP, data.LEFT, data.CROP)
    assert flows.shape == (1, 2, 256, 256) and np.isfinite(flows).all()
    # Option 3a with the real (frozen) network on the synthetic test sequence
    root = make_dataset(tmp_path / "t", "indoor_flying1", n_frames=12)
    out = o3.main(["mvsec", "--events-root", str(root), "--data-root", str(tmp_path / "t" / "data" / "mvsec"),
                   "--checkpoint", str(run / "final.pt"), "--device", "cpu", "--max-windows", "3",
                   "--out", str(tmp_path / "rep")])
    assert len(pd.read_csv(out / "windows.csv")) == 2 * 3 * 6

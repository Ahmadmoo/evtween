"""Offline tests for the optical-flow Phase 1 scripts (no internet, no h5py, no GPU):
    python -m pytest benchmarks/optical_flow/test_phase1.py -q
"""
import http.server
import importlib
import json
import os
from pathlib import Path
import sys
import threading
import types

import numpy as np
from PIL import Image
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "event_generation"))
import download_mvsec as dm  # noqa: E402
import prepare_mvsec as pm  # noqa: E402
import check_flow_events as cf  # noqa: E402


# ---------------------------------------------------------------- a fake MVSEC file (h5py replaced by numpy)

def fake_h5py(monkeypatch):
    """h5py.File(path) -> nested dicts of numpy arrays read from an .npz written by write_fake."""
    class File(dict):
        def __init__(self, path, mode="r"):
            with np.load(path, allow_pickle=False) as z:
                left = {k: z[k] for k in z.files}
            super().__init__(davis={"left": left})

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    module = types.SimpleNamespace(File=File)
    monkeypatch.setitem(sys.modules, "h5py", module)


def write_fake(path, n_frames=12, rate=40.0, events=5000, seed=0, duplicate=3, shuffle=False):
    rng = np.random.default_rng(seed)
    t0 = 1.5e9  # MVSEC uses Unix-time seconds
    ts = t0 + np.arange(n_frames) / rate
    ts[duplicate] = ts[duplicate - 1]  # one repeated timestamp: that frame must be dropped
    images = rng.integers(0, 255, (n_frames, 26, 34), dtype=np.uint8)
    t = np.sort(rng.uniform(t0 - 0.05, ts[-1] + 0.05, events))
    ev = np.stack([rng.integers(0, 34, events), rng.integers(0, 26, events), t,
                   rng.choice([-1.0, 1.0], events)], axis=1)
    if shuffle:
        ev = ev[rng.permutation(events)]
    # np.savez adds ".npz" unless the name already ends with it: write to a temp name and rename
    tmp = Path(str(path) + ".npz")
    np.savez(tmp, image_raw=images, image_raw_ts=ts, events=ev)
    os.replace(tmp, path)
    return images, ts, ev


def args_for(src, out, **kw):
    ns = types.SimpleNamespace(src=str(src), out=str(out), camera="left", force=False)
    ns.__dict__.update(kw)
    return ns


class InlinePool:
    def submit(self, fn, *a):
        class F:
            def __init__(self, v):
                self.v = v

            def result(self):
                return self.v
        return F(fn(*a))


def test_prepare_layout_times_events(tmp_path, monkeypatch):
    fake_h5py(monkeypatch)
    raw = tmp_path / "data" / "mvsec_raw"
    raw.mkdir(parents=True)
    images, ts, ev = write_fake(raw / "indoor_flying1_data.hdf5")
    out = tmp_path / "data" / "mvsec"
    target, info, skipped = pm.prepare_sequence("indoor_flying1", "test", args_for(tmp_path / "data", out),
                                                InlinePool(), None)
    assert not skipped and target == out / "test" / "indoor_flying1"
    frame_ts = np.load(target / "frame_ts.npy")
    keep = [i for i in range(len(ts)) if i != 3]
    assert np.allclose(frame_ts, ts[keep] - ts[0]) and frame_ts[0] == 0
    assert info["frames_dropped_non_increasing"] == 1 and info["frames"] == len(keep)
    pngs = sorted((target / "frames").glob("*.png"))
    assert len(pngs) == len(keep)
    with Image.open(pngs[4]) as im:  # frame 4 of the output = frame 5 of the file
        arr = np.asarray(im)
    assert arr.shape == (26, 34, 3) and np.array_equal(arr[..., 0], images[5]) and np.array_equal(arr[..., 2], images[5])
    t = np.load(target / "ev_t.npy")
    inside = (ev[:, 2] >= ts[0]) & (ev[:, 2] <= ts[-1])
    assert len(t) == inside.sum() and np.all(np.diff(t) >= 0)
    assert np.allclose(t, ev[inside, 2] - ts[0])
    assert np.array_equal(np.load(target / "ev_x.npy"), ev[inside, 0].astype(np.int16))
    assert set(np.unique(np.load(target / "ev_p.npy"))) <= {-1, 1}
    assert np.load(target / "ev_x.npy").dtype == np.int16 and np.load(target / "ev_p.npy").dtype == np.int8
    assert not (out / ".test_tmp").exists()
    # the generator's reader accepts the folder
    import generate_event_streams_v2 as v2
    files, ts2, times, meta, size = v2.sequence_info(target)
    assert size == (34, 26) and len(files) == len(keep)
    # rerun: skipped
    _, _, skipped = pm.prepare_sequence("indoor_flying1", "test", args_for(tmp_path / "data", out), InlinePool(), None)
    assert skipped


def test_prepare_window_and_unsorted(tmp_path, monkeypatch):
    fake_h5py(monkeypatch)
    raw = tmp_path / "mvsec_raw"
    raw.mkdir()
    _, ts, ev = write_fake(raw / "outdoor_day1_data.hdf5", n_frames=40, shuffle=True, duplicate=1)
    out = tmp_path / "prepared"
    target, info, _ = pm.prepare_sequence("outdoor_day1", "test", args_for(tmp_path, out), InlinePool(),
                                          (0.2, 0.5))
    frame_ts = np.load(target / "frame_ts.npy")
    rel = ts - ts[0]
    kept = [i for i in range(40) if i != 1 and 0.2 - 1e-9 <= rel[i] <= 0.5 + 1e-9]
    assert len(frame_ts) == len(kept) and frame_ts[0] == 0
    origin = ts[kept[0]]
    t = np.load(target / "ev_t.npy")
    expect = np.sort(ev[(ev[:, 2] >= origin) & (ev[:, 2] <= ts[kept[-1]]), 2]) - origin
    assert np.allclose(t, expect) and np.all(np.diff(t) >= 0)
    assert info["settings"]["window_s"] == [0.2, 0.5]


def test_parse_windows():
    assert pm.parse_windows(["outdoor_day1=222.4:282.4"]) == {"outdoor_day1": (222.4, 282.4)}
    with pytest.raises(ValueError):
        pm.parse_windows(["outdoor_day1=5:1"])


# ---------------------------------------------------------------- downloader against a local server

class Handler(http.server.BaseHTTPRequestHandler):
    files = {}

    def _body(self):
        return self.files.get(self.path)

    def do_HEAD(self):  # noqa: N802
        data = self._body()
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()

    def do_GET(self):  # noqa: N802
        data = self._body()
        if data is None:
            self.send_error(404)
            return
        start = 0
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0])
        body = data[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def npz_bytes(path, **arrays):
    np.savez(path, **arrays)
    return Path(path).read_bytes()


def test_download_resume_and_flow_fallback(tmp_path, server, monkeypatch):
    fake_h5py(monkeypatch)
    write_fake(tmp_path / "src_data.hdf5")
    data = (tmp_path / "src_data.hdf5").read_bytes()
    flow = npz_bytes(tmp_path / "flow.npz", timestamps=np.arange(3.0), x_flow_dist=np.zeros((3, 2, 2)),
                     y_flow_dist=np.zeros((3, 2, 2)))
    # the flow file is only at the second candidate URL
    Handler.files = {"/indoor_flying/indoor_flying1_data.hdf5": data,
                     "/indoor_flying/indoor_flying1_gt_flow_dist.npz": flow}
    dest = tmp_path / "dest"
    # half a file left from an interrupted run: must be resumed, not restarted
    (dest / "mvsec_raw").mkdir(parents=True)
    (dest / "mvsec_raw" / "indoor_flying1_data.hdf5.part").write_bytes(data[:1000])
    folder = dm.main(["--dest", str(dest), "--sequences", "indoor_flying1", "--base-url", server])
    assert folder == dest / "mvsec_raw"
    assert (folder / "indoor_flying1_data.hdf5").read_bytes() == data
    assert (folder / "indoor_flying1_gt_flow_dist.npz").read_bytes() == flow
    assert "indoor_flying1_data.hdf5" in json.loads((folder / "download.json").read_text())["files"]
    # second run: nothing downloaded, files only checked
    Handler.files = {}
    assert dm.main(["--dest", str(dest), "--sequences", "indoor_flying1", "--base-url", server]) == folder


def test_download_missing_flow_reports(tmp_path, server, monkeypatch, capsys):
    fake_h5py(monkeypatch)
    Handler.files = {}
    assert dm.main(["--dest", str(tmp_path), "--sequences", "outdoor_day1", "--kinds", "flow",
                    "--base-url", server]) is None
    assert "by hand" in capsys.readouterr().err


def test_bad_flow_file_rejected(tmp_path):
    bad = tmp_path / "x_gt_flow_dist.npz"
    np.savez(bad, timestamps=np.arange(2.0))
    with pytest.raises(ValueError):
        dm.check_file(bad, "flow")


def test_scene_names():
    assert dm.scene("outdoor_day2") == "outdoor_day" and dm.scene("indoor_flying3") == "indoor_flying"
    assert dm.candidates("outdoor_day1", "data", "B") == ["B/outdoor_day/outdoor_day1_data.hdf5"]


# ---------------------------------------------------------------- generator: new Evtween versions, sensor rows

def reload_generator(monkeypatch, weights, **env):
    monkeypatch.setenv("EVTWEEN_WEIGHTS", str(weights))
    for key in ("EVTWEEN_VERSIONS", "EVTWEEN_SENSOR", "EVTWEEN_CHECKOUTS"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    import generate_event_streams as old
    old = importlib.reload(old)
    import generate_event_streams_v2 as v2
    importlib.reload(v2)
    import generate_event_streams_v3 as v3
    importlib.reload(v3)
    import generate_event_streams_v3_fast as fast
    return old, importlib.reload(fast)


def test_new_versions_registered(tmp_path, monkeypatch):
    weights = tmp_path / "w"
    (weights / "v9.1").mkdir(parents=True)
    (weights / "v9.1" / "student.pt").write_bytes(b"x")
    (weights / "v8.2").mkdir()
    (weights / "v8.2" / "student.pt").write_bytes(b"x")
    old, fast = reload_generator(monkeypatch, weights, EVTWEEN_VERSIONS="v10")
    assert "evtween_v9.1_student" in old.METHODS and "evtween_v9.1_teacher" not in old.METHODS
    assert "evtween_v10_student" in old.METHODS and old.EVTWEEN["evtween_v10_teacher"] == ("v10", "teacher")
    assert list(old.METHODS).count("evtween_v8.2_student") == 1
    assert fast.persistent("evtween_v9.1_student")
    assert old.evtween_checkout("v9.1") == (old.LAB / "evtween_bnchmark-v9.1").resolve()
    monkeypatch.setenv("EVTWEEN_CHECKOUTS", f"v9.1={tmp_path}")
    assert old.evtween_checkout("v9.1") == tmp_path.resolve()
    reload_generator(monkeypatch, tmp_path / "none")  # leave the modules as they were


def test_sensor_rows_and_stamps(tmp_path, monkeypatch):
    weights = tmp_path / "w"
    (weights / "v8.2").mkdir(parents=True)
    (weights / "v8.2" / "student.pt").write_bytes(b"abc")
    old, fast = reload_generator(monkeypatch, weights, EVTWEEN_SENSOR="mvsec=eds, gopro=hqevfi")
    assert old.evtween_sensor("mvsec") == "eds" and old.evtween_sensor("eds") == "eds"
    assert old.evtween_sensor("gopro") == "hqevfi"
    assert fast.evtween_stamp("v2e", "mvsec") is None
    stamp = fast.evtween_stamp("evtween_v8.2_student", "mvsec")
    assert stamp["sensor_row"] == "eds" and stamp["checkpoint_bytes"] == 3
    folder = tmp_path / "out"
    folder.mkdir()
    assert not fast.stamp_matches(folder, stamp)  # no sensor.json and a mapped row: must be generated
    (folder / "sensor.json").write_text(json.dumps(stamp))
    assert fast.stamp_matches(folder, stamp)
    (weights / "v8.2" / "student.pt").write_bytes(b"abcd")  # a newer checkpoint: redo
    assert not fast.stamp_matches(folder, fast.evtween_stamp("evtween_v8.2_student", "mvsec"))
    # old outputs without sensor.json on a dataset the checkpoint knows stay valid
    assert fast.stamp_matches(tmp_path, fast.evtween_stamp("evtween_v8.2_student", "eds"))
    with pytest.raises(ValueError):
        old.pairs("mvsec")
    reload_generator(monkeypatch, tmp_path / "none")


# ---------------------------------------------------------------- check script on a tiny generated dataset

def test_check_flow_events(tmp_path, monkeypatch):
    fake_h5py(monkeypatch)
    raw = tmp_path / "data" / "mvsec_raw"
    raw.mkdir(parents=True)
    write_fake(raw / "indoor_flying1_data.hdf5", n_frames=20, events=20000)
    out = tmp_path / "data" / "mvsec"
    seq, _, _ = pm.prepare_sequence("indoor_flying1", "test", args_for(tmp_path / "data", out), InlinePool(), None)
    import generate_event_streams_v2 as v2
    _, _, times, meta, _ = v2.sequence_info(seq)
    t = np.load(seq / "ev_t.npy")
    keep = t < times[-1]
    root = tmp_path / "evt"
    for method, factor in (("v2e", 2), ("fracevent", 1)):
        folder = root / method / "indoor_flying1"
        folder.mkdir(parents=True)
        idx = np.repeat(np.flatnonzero(keep), factor)
        np.savez(folder / "events.npz", t=t[idx], x=np.load(seq / "ev_x.npy")[idx].astype(np.int32),
                 y=np.load(seq / "ev_y.npy")[idx].astype(np.int32), p=np.load(seq / "ev_p.npy")[idx])
        (folder / "input.json").write_text(json.dumps(meta))
    report = cf.main(["mvsec", "test", "--events-root", str(root), "--out", str(tmp_path / "rep"),
                      "--samples", "2"])
    import pandas as pd
    per = pd.read_csv(report / "per_method.csv", index_col=0)
    assert per.loc["real", "events"] == keep.sum()
    assert per.loc["v2e", "events_vs_real"] == pytest.approx(2.0)
    assert per.loc["fracevent", "dt1_corr_real"] == pytest.approx(1.0)
    assert len(list((report / "samples").glob("*.png"))) == 2

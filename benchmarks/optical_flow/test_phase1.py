"""Offline tests for the optical-flow Phase 1 scripts (no internet, no h5py, no GPU):
    python -m pytest benchmarks/optical_flow/test_phase1.py -q
"""
import http.server
import importlib
import json
import os
from pathlib import Path
import struct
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
import mvsec_bag as mb  # noqa: E402


# ---------------------------------------------------------------- a fake MVSEC file (h5py replaced by numpy)

class _WData:
    def __init__(self, arr):
        self.arr = arr
        self.shape = arr.shape

    def resize(self, n, axis=0):
        grown = np.zeros((n, *self.arr.shape[1:]), self.arr.dtype)
        grown[:len(self.arr)] = self.arr
        self.arr, self.shape = grown, grown.shape

    def __setitem__(self, key, value):
        self.arr[key] = value


class _WGroup(dict):
    def create_dataset(self, name, shape=None, maxshape=None, dtype=None, chunks=None, data=None):
        self[name] = _WData(np.asarray(data) if data is not None else np.zeros(shape, dtype))
        return self[name]


def fake_h5py(monkeypatch):
    """h5py replaced by .npz files: File(path) reads {image_raw, image_raw_ts, events} as davis/<cam>/...,
    File(path, "w") writes what create_group("davis/<cam>") / create_dataset received."""
    class File(dict):
        def __init__(self, path, mode="r"):
            super().__init__()
            self.path, self.mode, self.attrs, self.groups = str(path), mode, {}, {}
            if mode == "r":
                with np.load(path, allow_pickle=False) as z:
                    left = {k: z[k] for k in z.files}
                self["davis"] = {"left": left}

        def create_group(self, name):
            self.groups[name] = _WGroup()
            return self.groups[name]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            if self.mode == "w" and not exc[0]:
                (group,) = self.groups.values()
                np.savez(self.path + ".npz", **{k: d.arr for k, d in group.items()})
                os.replace(self.path + ".npz", self.path)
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


def prep(*a, **k):
    """prepare_sequence for an unsegmented sequence: its single (folder, info, skipped)."""
    (result,) = pm.prepare_sequence(*a, **k)
    return result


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
    target, info, skipped = prep("indoor_flying1", "test", args_for(tmp_path / "data", out),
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
    _, _, skipped = prep("indoor_flying1", "test", args_for(tmp_path / "data", out), InlinePool(), None)
    assert skipped


def test_prepare_redoes_incomplete_and_locks(tmp_path, monkeypatch):
    fake_h5py(monkeypatch)
    raw = tmp_path / "data" / "mvsec_raw"
    raw.mkdir(parents=True)
    write_fake(raw / "indoor_flying3_data.hdf5", n_frames=20)
    out = tmp_path / "data" / "mvsec"
    args = args_for(tmp_path / "data", out)
    target, info, _ = prep("indoor_flying3", "test", args, InlinePool(), None)
    assert pm.problems(target, info) == []
    # what the collision left behind: frames and an event file missing, prepare.json present
    for png in sorted((target / "frames").glob("*.png"))[:5]:
        png.unlink()
    (target / "ev_x.npy").unlink()
    assert len(pm.problems(target, info)) == 2
    target, info, skipped = prep("indoor_flying3", "test", args, InlinePool(), None)
    assert not skipped and pm.problems(target, info) == []
    # a second run while the first holds the sequence's lock: skipped, nothing touched
    lock = pm.SequenceLock(out, "test", "indoor_flying3")
    with pytest.raises(BlockingIOError):
        pm.SequenceLock(out, "test", "indoor_flying3")
    rows = pm.main(["--src", str(tmp_path / "data"), "--out", str(out), "--train", "--test", "indoor_flying3",
                    "--workers", "1"])
    assert rows == []
    lock.release()
    rows = pm.main(["--src", str(tmp_path / "data"), "--out", str(out), "--train", "--test", "indoor_flying3",
                    "--workers", "1"])
    assert len(rows) == 1


def test_prepare_window_and_unsorted(tmp_path, monkeypatch):
    fake_h5py(monkeypatch)
    raw = tmp_path / "mvsec_raw"
    raw.mkdir()
    _, ts, ev = write_fake(raw / "outdoor_day1_data.hdf5", n_frames=40, shuffle=True, duplicate=1)
    out = tmp_path / "prepared"
    target, info, _ = prep("outdoor_day1", "test", args_for(tmp_path, out), InlinePool(),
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


def test_segments_partition_frames_and_events(tmp_path, monkeypatch):
    fake_h5py(monkeypatch)
    raw = tmp_path / "data" / "mvsec_raw"
    raw.mkdir(parents=True)
    _, ts, ev = write_fake(raw / "outdoor_day2_data.hdf5", n_frames=230, rate=40.0, events=40000, duplicate=50)
    out = tmp_path / "data" / "mvsec"
    args = args_for(tmp_path / "data", out)
    whole = prep("outdoor_day2", "train", args, InlinePool(), None)[0]  # unsegmented first
    results = pm.prepare_sequence("outdoor_day2", "train", args, InlinePool(), None, 1.0)
    assert not whole.exists()  # the whole-sequence folder of the other setting is removed
    names = [r[0].name for r in results]
    assert names == [f"outdoor_day2_s{k:02d}" for k in range(len(names))] and len(names) == 6  # 5.7 s: last part 0.7 s >= half a segment
    keep = [i for i in range(230) if i != 50]
    # neighbouring parts share their boundary frame; together they cover every kept frame once
    frames, events, prev_last = [], [], None
    for folder, info, skipped in results:
        assert not skipped and pm.problems(folder, info) == []
        f_ts = np.load(folder / "frame_ts.npy") + info["t0_absolute"]
        if prev_last is not None:
            assert f_ts[0] == prev_last
            f_ts = f_ts[1:]
        prev_last = f_ts[-1]
        frames.append(f_ts)
        events.append(np.load(folder / "ev_t.npy") + info["t0_absolute"])
        assert info["settings"]["segment"]["parent"] == "outdoor_day2"
    assert np.array_equal(np.concatenate(frames), ts[keep])
    all_t = np.concatenate(events)
    inside = np.sort(ev[(ev[:, 2] >= ts[keep[0]]) & (ev[:, 2] <= ts[keep[-1]]), 2])
    assert len(all_t) == len(inside) and np.allclose(all_t, inside) and np.all(np.diff(all_t) >= 0)
    # rerun: all parts skipped; turning segmentation off again removes the parts
    again = pm.prepare_sequence("outdoor_day2", "train", args, InlinePool(), None, 1.0)
    assert all(skipped for *_, skipped in again)
    prep("outdoor_day2", "train", args, InlinePool(), None)
    assert sorted(p.name for p in (out / "train").iterdir()) == ["outdoor_day2"]


def test_parse_windows():
    assert pm.parse_windows(["outdoor_day1=222.4:282.4"]) == {"outdoor_day1": (222.4, 282.4)}
    with pytest.raises(ValueError):
        pm.parse_windows(["outdoor_day1=5:1"])


# ---------------------------------------------------------------- downloader with a fake gdown (no internet)

def fake_gdown(monkeypatch, folders, blobs, html=()):
    """folders: Drive folder id -> list of (path inside folder, file id); blobs: file id -> bytes."""
    calls = []

    def download_folder(id=None, skip_download=False, quiet=True, remaining_ok=False, **kw):
        assert skip_download
        return [types.SimpleNamespace(id=fid, path=path, local_path=path) for path, fid in folders.get(id, [])]

    def download(id=None, output=None, quiet=False, resume=False, **kw):
        calls.append(id)
        data = b"<!DOCTYPE html><html>quota</html>" if id in html else blobs.get(id)
        if data is None:
            return None
        Path(output).write_bytes(data)
        return output

    monkeypatch.setitem(sys.modules, "gdown", types.SimpleNamespace(download_folder=download_folder,
                                                                    download=download))
    return calls


def npz_bytes(path, **arrays):
    np.savez(path, **arrays)
    return Path(path).read_bytes()


def test_download_from_drive(tmp_path, monkeypatch):
    fake_h5py(monkeypatch)
    write_fake(tmp_path / "src_data.hdf5")
    data = (tmp_path / "src_data.hdf5").read_bytes()
    flow = npz_bytes(tmp_path / "flow.npz", timestamps=np.arange(3.0), x_flow_dist=np.zeros((3, 2, 2)),
                     y_flow_dist=np.zeros((3, 2, 2)))
    folders = {dm.FOLDERS["data"]: [("indoor_flying/indoor_flying1_data.hdf5", "D1"),
                                    ("indoor_flying/indoor_flying1_gt.hdf5", "G1")],
               dm.FOLDERS["flow"]: [("indoor_flying1_gt_flow_dist.npz", "F1")]}
    calls = fake_gdown(monkeypatch, folders, {"D1": data, "F1": flow})
    folder = dm.main(["--dest", str(tmp_path / "dest"), "--sequences", "indoor_flying1", "--source", "drive",
                      "--flow-sequences", "indoor_flying1"])
    assert folder == tmp_path / "dest" / "mvsec_raw"
    assert (folder / "indoor_flying1_data.hdf5").read_bytes() == data
    assert (folder / "indoor_flying1_gt_flow_dist.npz").read_bytes() == flow
    assert sorted(calls) == ["D1", "F1"] and not list(folder.glob("*.part"))
    # second run: nothing downloaded, files only checked
    calls.clear()
    assert dm.main(["--dest", str(tmp_path / "dest"), "--sequences", "indoor_flying1", "--source", "drive",
                    "--flow-sequences", "indoor_flying1"]) == folder and not calls


def test_download_failures_reported(tmp_path, monkeypatch, capsys):
    fake_h5py(monkeypatch)
    folders = {dm.FOLDERS["data"]: [("outdoor_day1_data.hdf5", "D1"), ("outdoor_day2_data_v2.hdf5", "X")],
               dm.FOLDERS["flow"]: [("outdoor_day1_gt_flow_dist.npz", "F1")]}
    fake_gdown(monkeypatch, folders, {}, html={"D1"})
    assert dm.main(["--dest", str(tmp_path), "--sequences", "outdoor_day1", "outdoor_day2", "--source", "drive",
                    "--flow-sequences", "outdoor_day1"]) is None
    err = capsys.readouterr().err
    assert "web page instead of the file" in err          # quota page is not kept as the file
    assert "similar: ['outdoor_day2_data_v2.hdf5']" in err  # name mismatch is shown
    assert "did not return the file" in err               # flow: nothing returned
    assert not list((tmp_path / "mvsec_raw").glob("*.part"))


def test_listing_adapts_to_gdown_signature(monkeypatch):
    # a version without remaining_ok and returning (id, path) tuples
    def download_folder(url=None, *, id=None, quiet=False, skip_download=False):
        assert skip_download and id == "F"
        return [("A1", "sub/x_data.hdf5")]
    monkeypatch.setitem(sys.modules, "gdown", types.SimpleNamespace(download_folder=download_folder))
    assert dm.list_folder("F") == {"x_data.hdf5": "A1"}

    def old(url=None, output=None, quiet=False):
        return []
    monkeypatch.setitem(sys.modules, "gdown", types.SimpleNamespace(download_folder=old, __version__="4.0"))
    with pytest.raises(SystemExit):
        dm.list_folder("F")


def test_bad_flow_file_rejected(tmp_path):
    bad = tmp_path / "x_gt_flow_dist.npz"
    np.savez(bad, timestamps=np.arange(2.0))
    with pytest.raises(ValueError):
        dm.check_file(bad, "flow")


# ---------------------------------------------------------------- ROS bag route

def header(stamp, frame="davis"):
    secs, nsecs = int(stamp), int(round((stamp - int(stamp)) * 1e9))
    return struct.pack("<IIII", 7, secs, nsecs, len(frame)) + frame.encode()


def event_msg(stamp, ev):
    """ev: (N, 4) rows [x, y, t, p] -> raw dvs_msgs/EventArray."""
    body = b"".join(struct.pack("<HHIIB", int(x), int(y), int(t), int(round((t - int(t)) * 1e9)), int(p > 0))
                    for x, y, t, p in ev)
    return header(stamp) + struct.pack("<III", 26, 34, len(ev)) + body


def image_msg(stamp, img, pad=0):
    h, w = img.shape
    rows = np.concatenate([img, np.zeros((h, pad), np.uint8)], axis=1) if pad else img
    enc = b"mono8"
    return (header(stamp) + struct.pack("<III", h, w, len(enc)) + enc
            + struct.pack("<BII", 0, w + pad, rows.size) + rows.tobytes())


def fake_bag_messages(n_images=6, per_msg=50, seed=1):
    rng = np.random.default_rng(seed)
    t0 = 1506117000.0
    images, stamps, events, stream = [], [], [], []
    for k in range(n_images):
        img = rng.integers(0, 255, (26, 34), dtype=np.uint8)
        stamp = t0 + k * 0.03 + 0.0001234
        ev = np.stack([rng.integers(0, 34, per_msg), rng.integers(0, 26, per_msg),
                       np.sort(stamp + rng.uniform(0, 0.03, per_msg)), rng.choice([-1.0, 1.0], per_msg)], 1)
        stream += [("/davis/left/image_raw", image_msg(stamp, img, pad=2 if k == 0 else 0)),
                   ("/davis/left/events", event_msg(stamp, ev)),
                   ("/davis/right/events", event_msg(stamp, ev[:3]))]
        images.append(img)
        stamps.append(stamp)
        events.append(ev)
    return stream, np.stack(images), np.asarray(stamps), np.concatenate(events)


def fake_rosbags(monkeypatch, stream, new_api=True):
    class Conn:
        def __init__(self, topic):
            self.topic = topic

    conns = {t: Conn(t) for t in dict.fromkeys(t for t, _ in stream)}

    class Reader:
        def __init__(self, path):
            assert Path(path).is_file()
            self.connections = list(conns.values())

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        if new_api:
            def messages(self, connections=None):
                keep = {c.topic for c in connections} if connections else set(conns)
                for i, (t, raw) in enumerate(stream):
                    if t in keep:
                        yield conns[t], i, raw
        else:
            def messages(self):
                for i, (t, raw) in enumerate(stream):
                    yield conns[t], i, raw

    rosbag1 = types.SimpleNamespace(Reader=Reader)
    monkeypatch.setitem(sys.modules, "rosbags", types.SimpleNamespace(rosbag1=rosbag1))
    monkeypatch.setitem(sys.modules, "rosbags.rosbag1", rosbag1)


def test_parse_messages():
    stream, images, stamps, events = fake_bag_messages(n_images=2, per_msg=5)
    stamp, img = mb.parse_image(stream[0][1])  # first image has 2 bytes of row padding
    assert np.array_equal(img, images[0]) and abs(stamp - stamps[0]) < 1e-6
    ev = mb.parse_events(stream[1][1])
    assert ev.shape == (5, 4) and np.array_equal(ev[:, :2], events[:5, :2])
    assert np.allclose(ev[:, 2], events[:5, 2], atol=2e-9) and np.array_equal(ev[:, 3], events[:5, 3])
    with pytest.raises(ValueError):
        mb.parse_events(stream[1][1][:-4])


@pytest.mark.parametrize("new_api", [True, False])
def test_convert_and_compare(tmp_path, monkeypatch, new_api):
    fake_h5py(monkeypatch)
    stream, images, stamps, events = fake_bag_messages()
    fake_rosbags(monkeypatch, stream, new_api)
    bag = tmp_path / "x_data.bag"
    bag.write_bytes(b"bag")
    monkeypatch.setattr(mb, "FLUSH", 70)  # several writes
    out = tmp_path / "x_data.hdf5"
    info = mb.convert(bag, out)
    assert info["images"] == 6 and info["events"] == len(events) and not out.with_name(out.name + ".part").exists()
    with np.load(out) as z:
        assert np.array_equal(z["image_raw"], images) and np.allclose(z["image_raw_ts"], stamps, atol=1e-6)
        assert np.allclose(z["events"], events, atol=1e-6)
    # MVSEC's own file of the same data compares equal; a changed one does not
    ref = tmp_path / "ref.hdf5"
    np.savez(str(ref) + ".npz", image_raw=images, image_raw_ts=stamps, events=events)
    os.replace(str(ref) + ".npz", ref)
    assert mb.compare(out, ref) == []
    changed = events.copy()
    changed[5, 0] += 1
    np.savez(str(ref) + ".npz", image_raw=images, image_raw_ts=stamps, events=changed)
    os.replace(str(ref) + ".npz", ref)
    assert mb.compare(out, ref)


def test_convert_missing_topic(tmp_path, monkeypatch):
    fake_h5py(monkeypatch)
    stream, *_ = fake_bag_messages(n_images=1)
    fake_rosbags(monkeypatch, [m for m in stream if m[0] != "/davis/left/image_raw"])
    (tmp_path / "b.bag").write_bytes(b"x")
    with pytest.raises(ValueError, match="not in the bag"):
        mb.convert(tmp_path / "b.bag", tmp_path / "b.hdf5")


class BagHandler(http.server.BaseHTTPRequestHandler):
    files = {}
    cut = None

    def do_HEAD(self):  # noqa: N802
        data = self.files.get(self.path)
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()

    def do_GET(self):  # noqa: N802
        data = self.files.get(self.path)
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
        if BagHandler.cut is not None:  # drop the connection once, half way
            body, BagHandler.cut = body[:BagHandler.cut], None
            self.wfile.write(body)
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def bag_server():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), BagHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_download_bag_route(tmp_path, monkeypatch, bag_server):
    fake_h5py(monkeypatch)
    stream, images, stamps, events = fake_bag_messages()
    fake_rosbags(monkeypatch, stream)
    monkeypatch.setattr(dm.time, "sleep", lambda s: None)
    payload = os.urandom(300_000)
    BagHandler.files = {"/outdoor_day/outdoor_day2_data.bag": payload}
    BagHandler.cut = 100_000
    calls = fake_gdown(monkeypatch, {}, {})
    folder = dm.main(["--dest", str(tmp_path), "--sequences", "outdoor_day2", "--bag-url", bag_server,
                      "--flow-sequences"])
    assert folder == tmp_path / "mvsec_raw"
    target = folder / "outdoor_day2_data.hdf5"
    with np.load(target) as z:
        assert z["image_raw"].shape == (6, 26, 34) and len(z["events"]) == len(events)
    assert not (folder / "outdoor_day2_data.bag").exists()  # deleted after conversion
    # no flow asked for: Drive never called; by default flow is fetched for the evaluation sequences only
    assert calls == [] and "outdoor_day2" not in dm.TEST
    # --keep-bag keeps it; the resumed download gave the exact bytes
    target.unlink()
    BagHandler.cut = None
    dm.main(["--dest", str(tmp_path), "--sequences", "outdoor_day2", "--bag-url", bag_server, "--keep-bag",
             "--flow-sequences"])
    assert (folder / "outdoor_day2_data.bag").read_bytes() == payload and target.is_file()


def test_download_bag_missing(tmp_path, monkeypatch, bag_server, capsys):
    BagHandler.files = {}
    fake_gdown(monkeypatch, {}, {})
    assert dm.main(["--dest", str(tmp_path), "--sequences", "indoor_flying1", "--flow-sequences",
                    "--bag-url", bag_server]) is None
    assert "404" in capsys.readouterr().err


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
    seq, _, _ = prep("indoor_flying1", "test", args_for(tmp_path / "data", out), InlinePool(), None)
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

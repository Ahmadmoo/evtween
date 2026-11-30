"""MVSEC ROS bag -> the HDF5 layout of MVSEC's own *_data.hdf5 files (only what the benchmark uses).

Reads one camera's APS images and events from <seq>_data.bag and writes
  davis/<camera>/image_raw     (N, 260, 346) uint8
  davis/<camera>/image_raw_ts  (N,) float64, image header stamps in seconds
  davis/<camera>/events        (M, 4) float64 rows [x, y, t, p], p = +1 (ON) / -1 (OFF)
so prepare_mvsec.py works the same on converted files and on MVSEC's Google-Drive HDF5 files.

The bag container is read with the rosbags package (pip install rosbags; no ROS install needed). Message
bodies are decoded with numpy straight from their ROS1 serialization, which is fast enough for hundreds of
millions of events:
  dvs_msgs/EventArray: Header, uint32 height, uint32 width, uint32 n, n x (uint16 x, uint16 y,
                       uint32 secs, uint32 nsecs, uint8 polarity)   (13 bytes per event, packed)
  sensor_msgs/Image:   Header, uint32 height, uint32 width, string encoding, uint8 is_bigendian,
                       uint32 step, uint32 n, n bytes
  Header:              uint32 seq, uint32 secs, uint32 nsecs, string frame_id (uint32 length + bytes)

Check a conversion against an MVSEC HDF5 file of the same sequence (e.g. indoor_flying2, which can be
downloaded both ways):
  python benchmarks/optical_flow/mvsec_bag.py convert indoor_flying2_data.bag converted.hdf5
  python benchmarks/optical_flow/mvsec_bag.py compare converted.hdf5 indoor_flying2_data.hdf5
"""
import argparse
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

EVENT = np.dtype([("x", "<u2"), ("y", "<u2"), ("secs", "<u4"), ("nsecs", "<u4"), ("p", "u1")])
assert EVENT.itemsize == 13
FLUSH = 5_000_000  # events buffered before writing


def read_header(buf, off=0):
    """ROS1 std_msgs/Header -> (stamp in seconds, offset after it)."""
    _seq, secs, nsecs, n = struct.unpack_from("<IIII", buf, off)
    return secs + nsecs * 1e-9, off + 16 + n


def parse_events(buf):
    """Raw dvs_msgs/EventArray -> (N, 4) float64 [x, y, t, p]."""
    _, off = read_header(buf)
    _h, _w, n = struct.unpack_from("<III", buf, off)
    off += 12
    if off + 13 * n > len(buf):
        raise ValueError(f"EventArray: {n} events need {13 * n} bytes, {len(buf) - off} left")
    ev = np.frombuffer(buf, dtype=EVENT, count=n, offset=off)
    out = np.empty((n, 4), dtype=np.float64)
    out[:, 0] = ev["x"]
    out[:, 1] = ev["y"]
    out[:, 2] = ev["secs"] + ev["nsecs"] * 1e-9
    out[:, 3] = np.where(ev["p"] > 0, 1.0, -1.0)
    return out


def parse_image(buf):
    """Raw sensor_msgs/Image (mono8) -> (stamp, (H, W) uint8)."""
    stamp, off = read_header(buf)
    h, w, n = struct.unpack_from("<III", buf, off)
    off += 12
    encoding = bytes(buf[off:off + n]).decode()
    off += n
    _big, step, size = struct.unpack_from("<BII", buf, off)
    off += 9
    if encoding not in ("mono8", "8UC1"):
        raise ValueError(f"Image encoding {encoding!r}, expected mono8")
    if size < step * h or step < w:
        raise ValueError(f"Image data: {size} bytes for {h}x{w} (step {step})")
    img = np.frombuffer(buf, dtype=np.uint8, count=step * h, offset=off).reshape(h, step)[:, :w]
    return stamp, img.copy()


def open_bag(path):
    try:
        from rosbags.rosbag1 import Reader
    except ImportError as exc:
        raise SystemExit("Reading ROS bags needs the rosbags package: pip install rosbags") from exc
    return Reader(Path(path))


def messages(reader, topics):
    """(topic, raw bytes) for the given topics, in bag order (works with old and new rosbags APIs)."""
    conns = [c for c in reader.connections if c.topic in topics]
    found = {c.topic for c in conns}
    if found != set(topics):
        available = sorted({c.topic for c in reader.connections})
        raise ValueError(f"Topics {sorted(set(topics) - found)} not in the bag; it has {available}")
    try:
        stream = reader.messages(connections=conns)
    except TypeError:  # older rosbags: no connections argument
        stream = (m for m in reader.messages() if m[0].topic in topics)
    for conn, _timestamp, raw in stream:
        yield conn.topic, raw


def convert(bag, out, camera="left", report_every=60.0):
    """Write out (through out.part) from bag; returns a summary dict."""
    import h5py
    out = Path(out)
    part = out.with_name(out.name + ".part")
    ev_topic, im_topic = f"/davis/{camera}/events", f"/davis/{camera}/image_raw"
    start = last = time.monotonic()
    n_ev = 0
    buffer, buffered = [], 0
    images, stamps = [], []
    with open_bag(bag) as reader, h5py.File(part, "w") as f:
        group = f.create_group(f"davis/{camera}")
        events = group.create_dataset("events", shape=(0, 4), maxshape=(None, 4), dtype="f8", chunks=(1 << 16, 4))

        def flush():
            nonlocal n_ev, buffer, buffered
            if not buffered:
                return
            block = np.concatenate(buffer)
            events.resize(n_ev + len(block), axis=0)
            events[n_ev:] = block
            n_ev += len(block)
            buffer, buffered = [], 0

        for topic, raw in messages(reader, (ev_topic, im_topic)):
            if topic == ev_topic:
                block = parse_events(raw)
                buffer.append(block)
                buffered += len(block)
                if buffered >= FLUSH:
                    flush()
            else:
                stamp, img = parse_image(raw)
                stamps.append(stamp)
                images.append(img)
            now = time.monotonic()
            if now - last >= report_every:
                print(f"  {Path(bag).name}: {n_ev + buffered:,} events, {len(images)} images, "
                      f"{now - start:.0f} s", flush=True)
                last = now
        flush()
        if not images:
            raise ValueError(f"No images on {im_topic}")
        shapes = {im.shape for im in images}
        if len(shapes) != 1:
            raise ValueError(f"Image sizes change inside the bag: {shapes}")
        group.create_dataset("image_raw", data=np.stack(images), chunks=(1, *images[0].shape))
        group.create_dataset("image_raw_ts", data=np.asarray(stamps, dtype=np.float64))
        f.attrs["source"] = str(bag)
        f.attrs["converted_by"] = "benchmarks/optical_flow/mvsec_bag.py"
    os.replace(part, out)
    t = time.monotonic() - start
    return dict(images=len(images), shape=images[0].shape, events=n_ev, seconds=round(t, 1))


def compare(a, b, camera="left", sample=2_000_000):
    """Compare two MVSEC-layout HDF5 files (e.g. a converted bag vs MVSEC's own HDF5). Returns problems."""
    import h5py
    problems = []
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        ga, gb = fa["davis"][camera], fb["davis"][camera]
        ia, ib = ga["image_raw"], gb["image_raw"]
        ta, tb = np.asarray(ga["image_raw_ts"]), np.asarray(gb["image_raw_ts"])
        print(f"images: {ia.shape} vs {ib.shape}")
        if ia.shape != ib.shape:
            problems.append(f"image arrays differ in shape: {ia.shape} vs {ib.shape}")
        else:
            dt = np.abs(ta - tb).max()
            print(f"image timestamps: max difference {dt * 1e6:.3f} us")
            if dt > 1e-5:
                problems.append(f"image timestamps differ by up to {dt:.6f} s")
            for k in np.linspace(0, ia.shape[0] - 1, 5).astype(int):
                if not np.array_equal(ia[k], ib[k]):
                    problems.append(f"image {k} differs")
        ea, eb = ga["events"], gb["events"]
        print(f"events: {ea.shape[0]:,} vs {eb.shape[0]:,}")
        if ea.shape[0] != eb.shape[0]:
            problems.append(f"event counts differ: {ea.shape[0]:,} vs {eb.shape[0]:,}")
        n = min(ea.shape[0], eb.shape[0], sample)
        for s in (0, max(0, min(ea.shape[0], eb.shape[0]) - n)):
            xa, xb = np.asarray(ea[s:s + n]), np.asarray(eb[s:s + n])
            pa, pb = np.sign(xa[:, 3]), np.where(xb[:, 3] > 0, 1.0, -1.0)
            same = (np.array_equal(xa[:, :2], xb[:, :2]) and np.allclose(xa[:, 2], xb[:, 2], rtol=0, atol=1e-6)
                    and np.array_equal(pa, pb))
            print(f"events {s:,}..{s + n:,}: {'identical' if same else 'DIFFERENT'}")
            if not same:
                problems.append(f"events {s}..{s + n} differ")
    print("same data" if not problems else "differences:\n  " + "\n  ".join(problems))
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="bag -> hdf5")
    c.add_argument("bag")
    c.add_argument("out")
    c.add_argument("--camera", default="left", choices=("left", "right"))
    k = sub.add_parser("compare", help="compare two MVSEC-layout hdf5 files")
    k.add_argument("a")
    k.add_argument("b")
    k.add_argument("--camera", default="left", choices=("left", "right"))
    args = p.parse_args(argv)
    if args.cmd == "convert":
        print(convert(args.bag, args.out, args.camera))
        return True
    return not compare(args.a, args.b, args.camera)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

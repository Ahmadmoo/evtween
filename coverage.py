import argparse
import os
import warnings
import numpy as np
import torch
import torch.nn.functional as F
from data import Sequence
from physics import Camera

# v10: support of generated event streams against the real one, per pixel-gap: coverage of the real-active pixels by
# distance from gap-end activity (a proxy for motion through the gap), precision, quiet-region false positives and ordered
# ON/OFF pairs; count matching per gap and polarity; the checkpoint selection rule (README, v10).
# python coverage.py --seqs VAL_SEQ ... --streams STREAMS --ref v923_s0 v923_s1 v923_s2 --cands v10_1k v10_2k ... [--stride 1]
# STREAMS/<run>/<sequence folder name>.npz from generate.py, same stride; --ref: the reference (v9.23) at three seeds
END = 0.1  # gap-end activity: pixels with real events in the first or last 10% of the gap (5 ms of a 50 ms gap).
#            Placeholder: replace with the v9.23 diagnostic definition (the DSEC coverage table)
QUIET = 121  # quiet region: no real event of the gap within 11 px (squared distance)
CHUNK = 16  # gaps per chunk of the distance maps
warnings.filterwarnings("ignore", "Mean of empty slice")


def table(ev, edges, W):
    # events -> per pixel-gap (key = gap * npix + pixel, sorted): count, ordered pair (1: one ON then one OFF, -1: OFF then
    # ON, 0: anything else), first two times; the event total. ev["npix"]: pixels per frame
    t, p = np.asarray(ev["t"], np.float64), np.asarray(ev["p"])
    g = np.searchsorted(edges, t, side="right") - 1
    m = (g >= 0) & (g < len(edges) - 1)
    key = g[m].astype(np.int64) * ev["npix"] + np.asarray(ev["y"])[m].astype(np.int64) * W + np.asarray(ev["x"])[m]
    t, p = t[m], p[m]
    o = np.lexsort((t, key))
    key, t, p = key[o], t[o], p[o]
    k, first, n = np.unique(key, return_index=True, return_counts=True)
    if not len(k):
        z = np.zeros(0)
        return dict(key=k, n=n, order=z.astype(np.int64), t1=z, t2=z, count=0)
    on = np.add.reduceat((p > 0).astype(np.int64), first)
    order = np.where((n == 2) & (on == 1), np.where(p[first] > 0, 1, -1), 0)
    return dict(key=k, n=n, order=order, t1=t[first], t2=t[np.minimum(first + 1, len(t) - 1)], count=len(t))


def member(real, edges, H, W, keys, dev="cpu"):
    # region membership of each sorted key array in keys: bands 3-5, 6-11 and 3-11 px from gap-end activity, and the quiet
    # region; distance maps gap chunk by gap chunk
    npix, G = H * W, len(edges) - 1
    t = np.asarray(real["t"], np.float64)
    g = np.searchsorted(edges, t, side="right") - 1
    m = (g >= 0) & (g < G)
    g, t = g[m], t[m]
    k = g.astype(np.int64) * npix + np.asarray(real["y"])[m].astype(np.int64) * W + np.asarray(real["x"])[m]
    end = (t - edges[g] < END * (edges[g + 1] - edges[g])) | (edges[g + 1] - t <= END * (edges[g + 1] - edges[g]))
    yy, xx = np.mgrid[-11:12, -11:12]
    disk = lambda q: torch.tensor(yy ** 2 + xx ** 2 <= q, dtype=torch.float32, device=dev)[None, None]
    out = [{r: np.zeros(len(ks), bool) for r in ("3-5", "6-11", "3-11", "quiet")} for ks in keys]
    for c0 in range(0, G, CHUNK):
        c1 = min(G, c0 + CHUNK)
        lo, hi = c0 * npix, c1 * npix

        def grid(sel):
            a = np.zeros((c1 - c0) * npix, np.float32)
            a[k[sel & (k >= lo) & (k < hi)] - lo] = 1
            return torch.from_numpy(a).view(c1 - c0, 1, H, W).to(dev)

        ends, act = grid(end), grid(np.ones_like(end))
        near = {q: (F.conv2d(ends, disk(q), padding=11) > 0.5).flatten().cpu().numpy() for q in (8, 25, 121)}
        reg = {"3-5": near[25] & ~near[8], "6-11": near[121] & ~near[25], "3-11": near[121] & ~near[8],
               "quiet": (F.conv2d(act, disk(QUIET), padding=11) < 0.5).flatten().cpu().numpy()}
        for ks, o in zip(keys, out):
            a, b = np.searchsorted(ks, [lo, hi])
            for r, v in reg.items():
                o[r][a:b] = v[ks[a:b] - lo]
    return out


def scores(R, Gt, mR, mG):
    # a generated stream's table Gt against the real table R; mR, mG: region membership of their keys
    nan = float("nan")
    hit_r, hit_g = np.isin(R["key"], Gt["key"], assume_unique=True), np.isin(Gt["key"], R["key"], assume_unique=True)
    out = dict(recall=hit_r.mean() if len(hit_r) else nan, precision=hit_g.mean() if len(hit_g) else nan,
               quiet_fp=mG["quiet"].mean() if len(hit_g) else nan, count_ratio=Gt["count"] / max(R["count"], 1),
               repeat=Gt["n"].mean() if len(hit_g) else nan)
    for b in ("3-5", "6-11", "3-11"):
        out[f"recall_{b}"] = hit_r[mR[b]].mean() if mR[b].any() else nan
        out[f"precision_{b}"] = hit_g[mG[b]].mean() if mG[b].any() else nan
    _, ir, ig = np.intersect1d(R["key"], Gt["key"], assume_unique=True, return_indices=True)
    for o, name in ((1, "on_off"), (-1, "off_on")):
        tp = (R["order"][ir] == o) & (Gt["order"][ig] == o)
        rec, prec = tp.sum() / max((R["order"] == o).sum(), 1), tp.sum() / max((Gt["order"] == o).sum(), 1)
        out[f"pair_recall_{name}"], out[f"pair_precision_{name}"] = rec, prec
        out[f"pair_f1_{name}"] = 2 * rec * prec / max(rec + prec, 1e-12)
        dts = np.r_[Gt["t1"][ig][tp] - R["t1"][ir][tp], Gt["t2"][ig][tp] - R["t2"][ir][tp]]
        out[f"pair_dt_{name}_ms"] = 1e3 * np.median(np.abs(dts)) if len(dts) else nan
    out["pair_f1"] = (out["pair_f1_on_off"] + out["pair_f1_off_on"]) / 2
    return out


def counts(ev, edges):
    # events per gap and polarity (G, 2): ON, OFF
    g = np.searchsorted(edges, np.asarray(ev["t"], np.float64), side="right") - 1
    G = len(edges) - 1
    m = (g >= 0) & (g < G)
    return np.bincount(g[m] * 2 + (np.asarray(ev["p"])[m] < 0), minlength=2 * G).reshape(G, 2)


def thin(ev, budget, edges, seed):
    # keep budget[g, pol] events of each gap and polarity, uniformly without replacement
    t = np.asarray(ev["t"], np.float64)
    g = np.searchsorted(edges, t, side="right") - 1
    grp = np.where((g >= 0) & (g < len(edges) - 1), g * 2 + (np.asarray(ev["p"]) < 0), -1)
    o = np.lexsort((np.random.default_rng(seed).random(len(t)), grp))
    gs = grp[o]
    start = np.r_[True, gs[1:] != gs[:-1]] if len(gs) else np.zeros(0, bool)
    rank = np.arange(len(gs)) - np.maximum.accumulate(np.where(start, np.arange(len(gs)), 0))
    keep = np.zeros(len(t), bool)
    keep[o] = (gs >= 0) & (rank < budget.reshape(-1)[np.maximum(gs, 0)])
    return {k: (np.asarray(v)[keep] if np.ndim(v) else v) for k, v in ev.items()}


def clip_readout(L, P, batch, b, prof, dev):
    # clip b of a ClipDataset batch: its generated stream (fixed camera; the warm-up gap sets the pixel state) and its real
    # stream, scored gaps only -> band recall (3-11 px, count-matched per gap and polarity to min(real, generated)),
    # precision, pair F1, count ratio, native band recall, quiet false positives
    ta, (H, W) = batch["ta"][b].cpu().numpy(), batch["frames"].shape[-2:]
    cam, gen = Camera(prof, H * W, 0, dev), []
    for n in range(L.shape[1]):
        e = cam.run(L[b, n], [q[b, n] for q in P], ta[n], ta[n + 1], W)
        if n:
            gen.append(e)
    gen = {k: np.concatenate([e[k] for e in gen]) for k in "txyp"} | dict(npix=H * W)
    m = (batch["ev_b"] == b) & (batch["ev_gap"] >= 1)
    g, pix = batch["ev_gap"][m].cpu().numpy(), batch["ev_pix"][m].cpu().numpy()
    t = ta[g] + batch["ev_tau"][m].cpu().numpy().astype(np.float64) * (ta[g + 1] - ta[g])
    real = dict(t=t, x=pix % W, y=pix // W, p=batch["ev_pol"][m].cpu().numpy(), npix=H * W)
    edges = ta[1:]
    gen_m = thin(gen, np.minimum(counts(real, edges), counts(gen, edges)), edges, 0)
    R, Gn, Gm = (table(e, edges, W) for e in (real, gen, gen_m))
    mR, mN, mM = member(real, edges, H, W, [R["key"], Gn["key"], Gm["key"]], dev)
    nat, mat = scores(R, Gn, mR, mN), scores(R, Gm, mR, mM)
    return {"recall": mat["recall_3-11"], "precision": mat["precision"], "pair_f1": mat["pair_f1"],
            "count": nat["count_ratio"], "native_recall": nat["recall_3-11"], "quiet_fp": nat["quiet_fp"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", required=True, help="validation sequence folders (real events, frame times)")
    ap.add_argument("--streams", required=True, help="folder with <run>/<sequence name>.npz")
    ap.add_argument("--ref", nargs="+", required=True, help="the reference (v9.23) runs, one per seed")
    ap.add_argument("--cands", nargs="+", required=True, help="candidate checkpoints' runs")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=3, help="thinning seeds")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    runs, per = args.ref + args.cands, {}
    for path in args.seqs:
        seq, name = Sequence(path), os.path.basename(path.rstrip("/"))
        edges = seq.ts[::args.stride]
        H, W = seq.frame(0).shape[1:]
        a, b = np.searchsorted(seq.ev["t"], [edges[0], edges[-1]])
        real = {k: np.asarray(v[a:b]) for k, v in seq.ev.items()} | dict(npix=H * W)
        streams = {r: dict(np.load(os.path.join(args.streams, r, name + ".npz"))) | dict(npix=H * W) for r in runs}
        cr = counts(real, edges)
        cs = {r: counts(e, edges) for r, e in streams.items()}
        b0 = np.minimum(cr, cs[args.ref[0]])  # the smaller of the real and the reference count per gap and polarity
        budget = np.minimum(b0, np.min([cs[r] for r in runs], 0))  # shared feasible budget for every run
        thinned = {(r, s): thin(streams[r], budget, edges, s) for r in runs for s in range(args.seeds)}
        R = table(real, edges, W)
        tabs = {(r, None): table(streams[r], edges, W) for r in runs} | {k: table(v, edges, W) for k, v in thinned.items()}
        mem = member(real, edges, H, W, [R["key"]] + [t["key"] for t in tabs.values()], dev)
        mR, mT = mem[0], dict(zip(tabs, mem[1:]))
        dur = edges[-1] - edges[0]
        for r in runs:
            nat = scores(R, tabs[(r, None)], mR, mT[(r, None)])
            mat = [scores(R, tabs[(r, s)], mR, mT[(r, s)]) for s in range(args.seeds)]
            row = {f"m_{k}": np.nanmean([q[k] for q in mat]) for k in mat[0]}
            row |= {f"n_{k}": v for k, v in nat.items()}
            row["count_err"] = abs(cs[r].sum() / cr.sum() - 1) if cr.sum() else float("nan")
            row["events_per_s"] = cs[r].sum() / dur
            row["retained"] = budget.sum() / max(cs[r].sum(), 1)
            row["deficit"] = (cs[r] < b0)[b0 > 0].mean() if (b0 > 0).any() else 0.0
            row["budget_zero"] = (budget == 0).mean()
            per.setdefault(r, []).append(row)
        print(f"{name}: {len(edges) - 1} gaps, {cr.sum()} real events, budget {budget.sum()} "
              f"({100 * (budget == 0).mean():.1f}% of gap-polarity budgets 0)", flush=True)
        if not cr.sum():  # no real events: count error undefined, generated events per second instead
            print(f"{name}: generated events/s " + ", ".join(f"{r} {cs[r].sum() / dur:.1f}" for r in runs), flush=True)

    agg = {r: {k: np.nanmean([row[k] for row in rows]) for k in rows[0]} for r, rows in per.items()}
    rec, prec, f1, cnt = "m_recall_3-11", "m_precision", "m_pair_f1", "count_err"
    ref = {k: (np.mean([agg[r][k] for r in args.ref]), np.ptp([agg[r][k] for r in args.ref])) for k in (rec, prec, f1, cnt)}
    cols = [rec, "m_recall_3-5", "m_recall_6-11", prec, "m_precision_3-11", "m_quiet_fp", f1, "n_pair_f1", cnt,
            "n_count_ratio", "n_repeat", "retained", "deficit"]
    label = {rec: "recall 3-11", "m_recall_3-5": "recall 3-5", "m_recall_6-11": "recall 6-11", prec: "precision",
             "m_precision_3-11": "prec 3-11", "m_quiet_fp": "quiet FP", f1: "pair F1", "n_pair_f1": "native pair F1",
             cnt: "count error", "n_count_ratio": "native count", "n_repeat": "events/pixel", "retained": "retained",
             "deficit": "deficit"}
    print("run".ljust(16) + "".join(label[c].rjust(15) for c in cols) + "  qualifies")
    ok = {}
    for r in runs:
        a = agg[r]
        ok[r] = (a[prec] >= ref[prec][0] - ref[prec][1] and a[f1] >= ref[f1][0] - ref[f1][1]
                 and a[cnt] <= ref[cnt][0] + ref[cnt][1])
        print(r.ljust(16) + "".join(f"{a[c]:15.4f}" for c in cols) + ("  ref" if r in args.ref else f"  {ok[r]}"))
    print("reference repeatability (mean, range): " + ", ".join(f"{k} {m:.4f} {d:.4f}" for k, (m, d) in ref.items()))
    good = [c for c in args.cands if ok[c]]
    if not good:
        print("no candidate keeps precision, pair F1 and count error within the reference range: keep the reference")
    else:
        best = max(agg[c][rec] for c in good)
        tied = [c for c in good if best - agg[c][rec] <= ref[rec][1]]
        pick = max(tied, key=lambda c: (agg[c][f1], agg[c][prec]))
        print(f"selected {pick}: band recall {agg[pick][rec]:.4f} (best {best:.4f}, ties within {ref[rec][1]:.4f}: {tied})")

"""Paired confidence intervals between event sources (shared by Option 1 and Option 2).

For two sources A and B scored on the same windows, the per-window difference A - B is averaged; its 95 %
interval comes from a block bootstrap: consecutive windows are strongly correlated (overlapping windows, slow
scene changes, E-RAFT's warm start), so windows are resampled in blocks of consecutive windows rather than one
by one (blocks of 50 windows, shorter for sequences with fewer than 500 windows so there are at least ~10
blocks). "mean over sequences" weights every sequence equally and resamples each sequence independently.
An interval that does not contain 0 means the difference is unlikely to be chance at this block length.
"""
import itertools

import numpy as np

BLOCK = 50      # consecutive windows per block (~1-2 s of MVSEC)
REPS = 2000


def block_means(diff, block, reps, rng):
    """Bootstrap distribution (reps,) of the mean of diff (ordered by time) with block resampling."""
    n = len(diff)
    nb = max(1, int(np.ceil(n / block)))
    sums = np.add.reduceat(diff, np.arange(0, n, block))
    counts = np.diff(np.append(np.arange(0, n, block), n))
    pick = rng.integers(0, nb, size=(reps, nb))
    return sums[pick].sum(1) / counts[pick].sum(1)


def paired_intervals(df, metric, group_col, key_cols, order_col, sources=None, block=BLOCK, reps=REPS, seed=0,
                     sequences_mean=True):
    """Rows: group, sequence, a, b, metric, diff (a - b), ci_low, ci_high, windows, significant.

    df: one row per (window, source) with columns group_col, "sequence", "source", key_cols (window id), metric.
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = []
    sources = sources or [s for s in dict.fromkeys(df.source) if df.loc[df.source == s, metric].notna().any()]
    for group, g in df.groupby(group_col, sort=False):
        wide = g.pivot_table(index=["sequence", *key_cols], columns="source", values=metric)
        order = g.drop_duplicates(["sequence", *key_cols]).set_index(["sequence", *key_cols], drop=False)[order_col]
        wide = wide.loc[order.reindex(wide.index).sort_values(kind="stable").index]
        for a, b in itertools.combinations([s for s in sources if s in wide], 2):
            per_seq_boot, per_seq_mean, total = [], [], 0
            for seq, w in wide.groupby(level="sequence", sort=False):
                d = (w[a] - w[b]).to_numpy()
                d = d[np.isfinite(d)]
                if len(d) < 2:
                    continue
                boot = block_means(d, min(block, max(1, len(d) // 10)), reps, rng)  # at least ~10 blocks
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append(dict(group=group, sequence=seq, a=a, b=b, metric=metric, diff=float(d.mean()),
                                 ci_low=float(lo), ci_high=float(hi), windows=len(d),
                                 significant=bool(lo > 0 or hi < 0)))
                per_seq_boot.append(boot)
                per_seq_mean.append(d.mean())
                total += len(d)
            if sequences_mean and len(per_seq_boot) > 1:
                boot = np.mean(per_seq_boot, axis=0)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append(dict(group=group, sequence="mean over sequences", a=a, b=b, metric=metric,
                                 diff=float(np.mean(per_seq_mean)), ci_low=float(lo), ci_high=float(hi),
                                 windows=total, significant=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows, columns=["group", "sequence", "a", "b", "metric", "diff", "ci_low", "ci_high",
                                       "windows", "significant"])


def format_ci(row, digits=3):
    star = " *" if row["significant"] else ""
    return f"{row['diff']:+.{digits}f} [{row['ci_low']:+.{digits}f}, {row['ci_high']:+.{digits}f}]{star}"

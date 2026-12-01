"""Tests for flow_stats.py:  python -m pytest benchmarks/optical_flow/test_flow_stats.py -q"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flow_stats as fs  # noqa: E402


def ar_noise(rng, n, rho=0.9, sd=0.3):
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = rho * e[i - 1] + rng.normal(0, sd)
    return e


def make(rng, n=800):
    rows = []
    for seq in ("s1", "s2"):
        base = ar_noise(rng, n)
        for src, shift in (("A", 0.5), ("B", 0.0), ("C", 0.0)):
            vals = base + shift + ar_noise(rng, n, sd=0.1)
            rows += [dict(group=1, sequence=seq, frame=k, source=src, m=v) for k, v in enumerate(vals)]
    return pd.DataFrame(rows)


def test_intervals_find_real_difference_and_not_a_false_one():
    df = make(np.random.default_rng(0))
    ci = fs.paired_intervals(df, "m", "group", ["frame"], "frame")
    ab = ci[(ci.a == "A") & (ci.b == "B")].set_index("sequence")
    assert ab.loc["mean over sequences", "significant"] and ab.loc["mean over sequences", "diff"] > 0.4
    assert set(ci.sequence) == {"s1", "s2", "mean over sequences"} and (ci.windows > 0).all()
    assert fs.format_ci(ab.loc["s1"]).startswith("+0.")


def test_coverage_over_many_datasets():
    """A 95 % interval should contain the true difference most of the time (true A - B = 0.5, B - C = 0)."""
    hit_ab = hit_bc = 0
    n = 40
    for seed in range(n):
        ci = fs.paired_intervals(make(np.random.default_rng(seed), n=400), "m", "group", ["frame"], "frame",
                                 reps=500, seed=seed)
        m = ci[ci.sequence == "mean over sequences"].set_index(["a", "b"])
        hit_ab += m.loc[("A", "B"), "ci_low"] <= 0.5 <= m.loc[("A", "B"), "ci_high"]
        hit_bc += m.loc[("B", "C"), "ci_low"] <= 0 <= m.loc[("B", "C"), "ci_high"]
    assert hit_ab / n >= 0.8 and hit_bc / n >= 0.8, (hit_ab, hit_bc)


def test_blocks_widen_interval_for_correlated_windows():
    rng = np.random.default_rng(1)
    d = ar_noise(rng, 2000, rho=0.95, sd=0.2)
    narrow = np.percentile(fs.block_means(d, 1, 2000, np.random.default_rng(2)), [2.5, 97.5])
    wide = np.percentile(fs.block_means(d, 100, 2000, np.random.default_rng(2)), [2.5, 97.5])
    assert np.ptp(wide) > 2 * np.ptp(narrow)

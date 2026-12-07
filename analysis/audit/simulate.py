"""Simulation recovery: plant known hotspots, generate counts, check which methods find them.

Recovery is scored three ways at the top 1% of miles: planted runs, the true top 1% by
expected collisions per mile, and the true top 1% by expected collisions per MVMT.
Truth: expected carcasses from an SPF fitted to the real data, times gamma noise (the fitted
overdispersion), times x4 on planted hotspots (1% of miles, in runs of 3 adjacent units).
Scenario B adds maintenance-section recording multipliers (lognormal, sd 0.6), which no
carcass-only method can see. Writes data/audit/simulation.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import A, flag, load  # noqa: E402
from methods import METHODS, fit_spf  # noqa: E402

REPS = 30
EFFECT = 4.0


def plant(u, rng, share=0.01, run=3):
    """Pick runs of `run` adjacent units on the same route until `share` of miles is covered."""
    hot = np.zeros(len(u), bool)
    key = u.reset_index(drop=True)
    pos = {k: i for i, k in enumerate(zip(key.corridor, key.w))}
    L = key.len.to_numpy()
    while L[hot].sum() < share * L.sum():
        i = rng.integers(len(u))
        c, w = key.corridor.iat[i], key.w.iat[i]
        idx = [pos.get((c, w + j)) for j in range(run)]
        if None not in idx:
            hot[idx] = True
    return hot


def main():
    D = load()
    u = D["u"]
    full_y = D["train_y"] + D["test_y"]
    mu10, alpha, _ = fit_spf(u, full_y, years=10)
    base = mu10 / 10  # expected per year
    rows = []
    methods = {k: v for k, v in METHODS.items() if not k.startswith("2")}
    sect = u.maint_sect.fillna("none").astype(str).to_numpy()
    for scen, sd in (("A: uniform recording", 0.0), ("B: section recording sd 0.6", 0.6)):
        for rep in range(REPS):
            rng = np.random.default_rng(rep)
            hot = plant(u, rng)
            noise = rng.gamma(1 / alpha, alpha, len(u))
            codes, inv = np.unique(sect, return_inverse=True)
            rec = np.exp(rng.normal(0, sd, len(codes)) - sd ** 2 / 2)[inv]
            lam = base * noise * np.where(hot, EFFECT, 1.0)
            y = rng.poisson(lam * 6 * rec).astype(float)
            Lm = u.len.to_numpy()
            true_count = flag(lam / Lm, Lm, 0.01)  # truly highest collisions per mile
            true_rate = flag(np.where(D["train_m"] >= 1, lam * 6 / np.maximum(D["train_m"], 1e-9), 0), Lm, 0.01)
            for name, fn in methods.items():
                s = fn(u, y, D["train_m"])
                f = flag(s, u.len.to_numpy(), 0.01)
                rows.append({"scenario": scen, "rep": rep, "method": name,
                             "planted_recall": hot[f].sum() / hot.sum(),
                             "true_top_count": (f & true_count).sum() / true_count.sum(),
                             "true_top_rate": (f & true_rate).sum() / true_rate.sum()})
    t = pd.DataFrame(rows)
    t.to_csv(A / "simulation.csv", index=False)
    s = t.groupby(["scenario", "method"])[["planted_recall", "true_top_count", "true_top_rate"]].agg(["mean", "std"]).round(3)
    print(f"SPF alpha={alpha:.3f}")
    print(s.to_string())


if __name__ == "__main__":
    main()

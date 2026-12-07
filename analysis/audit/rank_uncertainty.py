"""Rank uncertainty from Empirical Bayes posteriors (closed form, no sampler).

Under the NB2 SPF, each unit's true mean is Gamma-distributed a priori; given its count the
posterior is Gamma(shape = 1/alpha + y, rate = 1/(alpha*mu) + 1) on the training-period scale.
Drawing from these gives P(unit is in the top 1% of miles), for the per-mile target and the
per-MVMT target. Uses all years 2016-2025 (this is the list one would publish).
Writes data/audit/rank_uncertainty.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import A, flag, load  # noqa: E402
from methods import fit_spf  # noqa: E402

DRAWS = 1000

if __name__ == "__main__":
    D = load()
    u, L = D["u"], D["u"].len.to_numpy()
    y = D["train_y"] + D["test_y"]
    m = D["train_m"] + D["test_m"]
    mu, alpha, _ = fit_spf(u, y, years=10)
    rng = np.random.default_rng(0)
    shape, rate = 1 / alpha + y, 1 / (alpha * mu) + 1
    out = {"alpha": float(alpha)}
    for target, scale in (("per_mile", 1 / L), ("per_mvmt", np.where(m >= 1, 1 / np.maximum(m, 1e-9), 0))):
        hits = np.zeros(len(u))
        for _ in range(DRAWS):
            lam = rng.gamma(shape, 1 / rate)
            hits += flag(lam * scale, L, 0.01)
        p = hits / DRAWS
        point = flag((shape / rate) * scale, L, 0.01)
        out[target] = {"point_top1_miles": float(L[point].sum()),
                       "miles_P_gt_0.9": float(L[p > 0.9].sum()), "miles_P_gt_0.5": float(L[p > 0.5].sum()),
                       "miles_P_gt_0.1": float(L[p > 0.1].sum()),
                       "mean_P_of_point_list": float(p[point].mean()),
                       "share_of_point_list_with_P_lt_0.5": float((p[point] < 0.5).mean())}
        np.save(A / f"p_top1_{target}.npy", p)
    json.dump(out, open(A / "rank_uncertainty.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

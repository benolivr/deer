"""Specification curve over the analyst's choices, scored on the 2022-2025 holdout.

Choices: unit length (0.5/1/2 mi), kernel sigma (1.25/2.5/5 km), shrinkage prior (0/1/3 MVMT),
terrain scaling (0/0.15), 2017 in/out of training, distance (2D/along-route), and the SPF+EB
alternative. Each spec reports holdout capture and rate lift at the top 1% of miles, and the
overlap of its flagged miles with the current spec (compared on 0.1-mile cells, so different
unit lengths are comparable). Also: residual spatial autocorrelation along routes.
Writes data/audit/spec_curve.csv and data/audit/spatial.json.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import A, flag, load  # noqa: E402
from methods import eb, fit_spf, kernel_rate  # noqa: E402

SHARE = 0.01


def cells(u, f, L):
    """0.1-mile cells covered by flagged units, as a set of (route, cell)."""
    out = set()
    for c, w in zip(u.corridor[f], u.w[f]):
        out.update((c, k) for k in range(int(round(w * L * 10)), int(round((w + 1) * L * 10))))
    return out


def score(D, s):
    u, L = D["u"], D["u"].len.to_numpy()
    f = flag(s, L, SHARE)
    cap = D["test_y"][f].sum() / D["test_y"].sum()
    rl = (D["test_y"][f].sum() / D["test_m"][f].sum()) / (D["test_y"].sum() / D["test_m"].sum())
    return f, cap, rl


def residual_autocorr(D):
    """Lag-1 correlation of SPF Pearson residuals between adjacent 1-mile units on a route."""
    u = D["u"]
    y = D["train_y"]
    mu, alpha, _ = fit_spf(u, y, D["n_train_years"])
    r = (y - mu) / np.sqrt(mu + alpha * mu ** 2)
    k = u.assign(r=r).sort_values(["corridor", "w"])
    same = (k.corridor.to_numpy()[1:] == k.corridor.to_numpy()[:-1]) & (np.diff(k.w.to_numpy()) == 1)
    a, b = k.r.to_numpy()[:-1][same], k.r.to_numpy()[1:][same]
    lag = {}
    for g in (1, 2, 3, 5):
        idx = {kk: i for i, kk in enumerate(zip(k.corridor, k.w))}
        pairs = [(i, idx[(c, w + g)]) for i, (c, w) in enumerate(zip(k.corridor, k.w)) if (c, w + g) in idx]
        p = np.array(pairs)
        lag[g] = float(np.corrcoef(k.r.to_numpy()[p[:, 0]], k.r.to_numpy()[p[:, 1]])[0, 1])
    return {"lag_corr_by_miles": lag, "alpha": float(alpha), "n_pairs_lag1": int(same.sum())}


def main():
    data = {(L, d17): load(L, drop_2017=d17) for L in (0.5, 1.0, 2.0) for d17 in (False, True)}
    base_D = data[(1.0, False)]
    base_f, _, _ = score(base_D, kernel_rate(base_D["u"], base_D["train_y"], base_D["train_m"]))
    base_cells = cells(base_D["u"], base_f, 1.0)
    rows = []
    for (L, d17), D in data.items():
        u = D["u"]
        for sigma, prior, terr, along in itertools.product((1250, 2500, 5000), (0, 1, 3), (0, 0.15), (False, True)):
            s = kernel_rate(u, D["train_y"], D["train_m"], sigma=sigma, prior=prior, terrain=terr, along_route=along)
            f, cap, rl = score(D, s)
            c = cells(u, f, L)
            rows.append({"method": "kernel rate", "unit_mi": L, "drop_2017": d17, "sigma_m": sigma, "prior": prior,
                         "terrain": terr, "along_route": along, "capture": cap, "rate_lift": rl,
                         "overlap_with_current": len(c & base_cells) / len(c | base_cells)})
        for cov in (True, False):
            for sc in ("expected", "excess"):
                s = eb(u, D["train_y"], D["train_m"], years=D["n_train_years"], covariates=cov, score=sc)
                f, cap, rl = score(D, s)
                c = cells(u, f, L)
                rows.append({"method": f"SPF+EB {sc}" + ("" if cov else " (AADT only SPF)"), "unit_mi": L,
                             "drop_2017": d17, "capture": cap, "rate_lift": rl,
                             "overlap_with_current": len(c & base_cells) / len(c | base_cells)})
    t = pd.DataFrame(rows)
    t.to_csv(A / "spec_curve.csv", index=False)
    sp = residual_autocorr(base_D)
    _, _, res = fit_spf(base_D["u"], base_D["train_y"], base_D["n_train_years"])
    sp["spf_coefficients"] = res.params.round(3).to_dict()
    sp["spf_se"] = res.bse.round(3).to_dict()
    json.dump(sp, open(A / "spatial.json", "w"), indent=1)
    print(json.dumps(sp, indent=1))
    k = t[t.method == "kernel rate"]
    print(k.groupby("unit_mi")[["capture", "rate_lift", "overlap_with_current"]].describe().round(3).T.to_string())
    for col in ("sigma_m", "prior", "terrain", "along_route", "drop_2017"):
        print(k.groupby(col)[["capture", "rate_lift", "overlap_with_current"]].mean().round(3).to_string())
    print(t[t.method != "kernel rate"].round(3).to_string())


if __name__ == "__main__":
    main()

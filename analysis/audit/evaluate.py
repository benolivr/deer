"""Out-of-sample comparison of hotspot methods.

Train 2016-2021, test 2022-2025 (carcasses). Second source: reported animal crashes 2016-2024.
Metrics at fixed shares of network miles (top 1% and 5%):
  capture      share of test-period carcasses on the flagged miles (Cheng-Washington site consistency)
  lift         capture / share of miles flagged
  method_cons  overlap of flagged sets when the method is refit on the test period (method consistency)
  rank_diff    mean |train rank - test rank| for flagged units, as % of units (total rank difference)
  crash_cap    share of reported crashes on the flagged miles
  rate_lift    test-period carcasses per MVMT on flagged miles / network rate (the rate target)
Writes data/audit/evaluation.csv.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from methods import METHODS  # noqa: E402

A = Path(__file__).parents[1] / "data" / "audit"
TRAIN, TEST = range(2016, 2022), range(2022, 2026)
SHARES = (0.01, 0.05)


def load(L=1.0, species=None, drop_2017=False):
    o = pickle.load(open(A / f"units_{L:g}mi.pkl", "rb"))
    u, d, c = o["units"], o["deer"], o["crashes"]
    d = d[d.unit >= 0]
    if species:
        d = d[d.species == species]
    tr = [y for y in TRAIN if not (drop_2017 and y == 2017)]
    cnt = lambda yrs, src=d: np.bincount(src.unit[src.year.isin(yrs)], src.Quantity[src.year.isin(yrs)] if "Quantity" in src else None,
                                         minlength=len(u)).astype(float)
    mv = lambda yrs: u[[f"mvmt_{y}" for y in yrs]].sum(axis=1).to_numpy()
    return {"u": u, "train_y": cnt(tr), "train_m": mv(tr), "test_y": cnt(TEST), "test_m": mv(TEST),
            "crash": np.bincount(c.unit[(c.unit >= 0) & c.year.between(2016, 2024)], minlength=len(u)).astype(float),
            "n_train_years": len(tr)}


def flag(score, length, share):
    """Highest-scoring units until `share` of network miles is covered."""
    order = np.argsort(-np.nan_to_num(score, nan=-np.inf), kind="stable")
    cum = np.cumsum(length[order])
    k = np.searchsorted(cum, share * length.sum()) + 1
    out = np.zeros(len(score), bool)
    out[order[:k]] = True
    return out


def rank_pct(score):
    return pd.Series(np.nan_to_num(score, nan=-np.inf)).rank(ascending=False, method="average").to_numpy() / len(score)


def metrics(s_train, s_test, D, share):
    L = D["u"].len.to_numpy()
    f = flag(s_train, L, share)
    g = flag(s_test, L, share) if s_test is not None else None
    cap = D["test_y"][f].sum() / D["test_y"].sum()
    rate_all = D["test_y"].sum() / D["test_m"].sum()
    out = {"capture": cap, "lift": cap / (L[f].sum() / L.sum()),
           "rate_lift": (D["test_y"][f].sum() / D["test_m"][f].sum()) / rate_all,
           "crash_cap": D["crash"][f].sum() / D["crash"].sum(), "miles": L[f].sum()}
    if g is not None:
        out["method_cons"] = (f & g).sum() / f.sum()
        out["rank_diff"] = float(np.mean(np.abs(rank_pct(s_train)[f] - rank_pct(s_test)[f])) * 100)
    return out, f


def run(D, methods=METHODS, label=""):
    rows, flags = [], {}
    u = D["u"]
    for name, fn in methods.items():
        s_tr = fn(u, D["train_y"], D["train_m"])
        s_te = fn(u, D["test_y"], D["test_m"])
        for sh in SHARES:
            m, f = metrics(s_tr, s_te, D, sh)
            rows.append({"set": label, "method": name, "share": sh, **m})
            flags[(name, sh)] = f
    L = u.len.to_numpy()
    for sh in SHARES:  # reference lines
        oracle = flag(D["test_y"] / L, L, sh)
        rmin = np.where(D["test_m"] >= 1, D["test_y"] / np.maximum(D["test_m"], 1e-9), 0)
        orate = flag(rmin, L, sh)
        rows.append({"set": label, "method": "0 oracle (test rate)", "share": sh,
                     "capture": D["test_y"][orate].sum() / D["test_y"].sum(),
                     "rate_lift": (D["test_y"][orate].sum() / D["test_m"][orate].sum()) / (D["test_y"].sum() / D["test_m"].sum()),
                     "crash_cap": D["crash"][orate].sum() / D["crash"].sum(), "miles": L[orate].sum()})
        rows.append({"set": label, "method": "0 oracle (test counts)", "share": sh,
                     "capture": D["test_y"][oracle].sum() / D["test_y"].sum(), "lift": np.nan,
                     "rate_lift": (D["test_y"][oracle].sum() / D["test_m"][oracle].sum()) / (D["test_y"].sum() / D["test_m"].sum()),
                     "crash_cap": D["crash"][oracle].sum() / D["crash"].sum(), "miles": L[oracle].sum()})
        rows.append({"set": label, "method": "0 random", "share": sh, "capture": sh, "lift": 1.0, "rate_lift": 1.0,
                     "crash_cap": sh, "miles": sh * L.sum()})
    return pd.DataFrame(rows), flags


if __name__ == "__main__":
    D = load()
    print(f"units {len(D['u']):,}; train carcasses {D['train_y'].sum():,.0f}; test {D['test_y'].sum():,.0f}; crashes {D['crash'].sum():,.0f}")
    t, flags = run(D, label="all deer")
    t.to_csv(A / "evaluation.csv", index=False)
    with open(A / "flags.pkl", "wb") as fh:
        pickle.dump(flags, fh)
    print(t.round(3).to_string())

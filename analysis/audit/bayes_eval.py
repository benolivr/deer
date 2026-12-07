"""Score the Bayesian models on the same holdout, and summarise rank uncertainty.

Usage: python -B audit/bayes_eval.py [bayes.pkl|bayes_quick.pkl]
Appends rows to data/audit/evaluation_bayes.csv.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import A, SHARES, flag, load  # noqa: E402

if __name__ == "__main__":
    fn = sys.argv[1] if len(sys.argv) > 1 else "bayes.pkl"
    B = pickle.load(open(A / fn, "rb"))
    D = load()
    u, L = D["u"], D["u"].len.to_numpy()
    rows, unc = [], {}
    for name, r in B.items():
        lam = r["mean_lam"]
        for target, s in (("per mile", lam), ("per MVMT", np.where(D["train_m"] >= 1, lam * L * 6 / np.maximum(D["train_m"], 1e-9), 0))):
            for sh in SHARES:
                f = flag(s, L, sh)
                cap = D["test_y"][f].sum() / D["test_y"].sum()
                rows.append({"method": f"5 {name} ({target})", "share": sh, "capture": cap,
                             "lift": cap / (L[f].sum() / L.sum()),
                             "rate_lift": (D["test_y"][f].sum() / D["test_m"][f].sum()) / (D["test_y"].sum() / D["test_m"].sum()),
                             "crash_cap": D["crash"][f].sum() / D["crash"].sum(), "miles": L[f].sum()})
        p1 = r["p_top1"]
        unc[name] = {"diag_rhat_neff": r["diag"], "seconds": r["seconds"],
                     "miles_with_P_top1_gt_0.5": float(L[p1 > 0.5].sum()),
                     "miles_with_P_top1_gt_0.9": float(L[p1 > 0.9].sum()),
                     "miles_with_P_top1_gt_0.1": float(L[p1 > 0.1].sum()),
                     "expected_overlap_point_top1": float(p1[flag(lam, L, 0.01)].mean())}
        if r.get("sect_effect") is not None:
            se = np.exp(r["sect_effect"])
            unc[name]["section_recording_multiplier_p5_p50_p95"] = np.percentile(se, [5, 50, 95]).round(2).tolist()
    t = pd.DataFrame(rows)
    t.to_csv(A / "evaluation_bayes.csv", index=False)
    json.dump(unc, open(A / "bayes_uncertainty.json", "w"), indent=1, default=float)
    print(t.round(3).to_string())
    print(json.dumps(unc, indent=1, default=float))

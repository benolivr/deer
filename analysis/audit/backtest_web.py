"""Backtest what benoliver.dev/deer actually ships: the web classes and headline numbers.

evaluate.py scores *methods* on 1-mile audit units. This scores the page itself: the same
160 m lixels, kernel, breaks and stretch rule as build_web.py, refit on one period and
checked against the other.

  train  2016, 2018-2021 (2017 left out everywhere on the page)
  test   2022-2025
Exposure per period uses each segment's own yearly AADT, not the 10-year average.

Writes data/audit/backtest_web.json (numbers) and data/audit/stretch_halves.pkl
(per-stretch classes in each period, read by build_web.py for the popup).

    uv run --no-sync python -B audit/backtest_web.py      # ~2 min
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
import build_rate_lixels as B  # noqa: E402
import hunting_zones as H  # noqa: E402
import seasonal_swing as S  # noqa: E402

A = ROOT / "data" / "audit"
TRAIN = (2016, 2018, 2019, 2020, 2021)
TEST = (2022, 2023, 2024, 2025)
SHARE = 0.01


def yearly_mvmt(lix):
    """Lixel x year MVMT: the lixel's average-year MVMT scaled by its segment's AADT that year."""
    e = gpd.read_file(B.DATA / "exposure.gpkg", ignore_geometry=True)
    yrs = list(range(2016, 2026))
    a = e[[f"aadt_{y}" for y in yrs]].to_numpy(float)
    rel = a / np.nanmean(a, 1, keepdims=True)
    rel = pd.DataFrame(np.nan_to_num(rel, nan=1.0), columns=yrs)
    rel[["CORRIDOR", "SITE_ID"]] = e[["CORRIDOR", "SITE_ID"]]
    rel = rel.groupby(["CORRIDOR", "SITE_ID"]).mean()  # a site can cover several segments
    k = pd.MultiIndex.from_arrays([lix.corridor, lix.site_id])
    r = rel.reindex(k).fillna(1.0).to_numpy()
    return lix.mvmt_no2017.to_numpy()[:, None] * r, yrs


def counts(deer, years, n):
    d = deer[deer.year.isin(years)]
    return np.bincount(d.lixel, d.Quantity, minlength=n).astype(float)


def fit(W, y, m, n_years):
    """Per-year kernel counts and rates and their 0-5 classes, exactly as build_web does."""
    deer_k, mvmt_k = W @ (y / n_years), W @ (m / n_years)
    drawn = mvmt_k >= B.MIN_MVMT
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(mvmt_k > 0, deer_k / mvmt_k, 0)
    out = {"deer_k": deer_k, "rate": rate, "drawn": drawn}
    for key, v, ok in (("cc", deer_k, np.ones(len(y), bool)), ("rc", rate, drawn)):
        _, br = B.tier(v, ok)
        c = np.searchsorted(br, v, side="left") + 1
        c[~ok | ~(v > 0)] = 0
        out[key], out[key + "_breaks"] = c, br
    return out


def stretch_classes(sid, f):
    """1-mile stretch classes: mean of lixel values against the lixel breaks (build_web.stretch_table)."""
    g = pd.DataFrame({"sid": sid, "deer_k": f["deer_k"], "rate": np.where(f["drawn"], f["rate"], np.nan)}).groupby("sid")
    dk, rt = g.deer_k.mean().to_numpy(), g.rate.mean().to_numpy()
    cc = np.searchsorted(f["cc_breaks"], dk, side="left") + 1
    cc[~(dk > 0)] = 0
    rc = np.searchsorted(f["rc_breaks"], np.nan_to_num(rt), side="left") + 1
    rc[np.isnan(rt) | ~(np.nan_to_num(rt) > 0)] = 0
    return cc, rc


def main():
    SW = S.load()
    lix, mid, deer = SW["lix"], SW["mid"], SW["deer"].reset_index(drop=True).reset_index(names="source_row")
    n = len(lix)
    mi = lix.geometry.length.to_numpy() / 1609.344
    W = S.kernel_matrix(mid, lix.sigma_m.to_numpy())
    M, yrs = yearly_mvmt(lix)
    col = lambda ys: M[:, [yrs.index(y) for y in ys]].sum(1)
    y_tr, y_te = counts(deer, TRAIN, n), counts(deer, TEST, n)
    m_tr, m_te = col(TRAIN), col(TEST)
    full = fit(W, y_tr + y_te, m_tr + m_te, len(TRAIN) + len(TEST))
    tr, te = fit(W, y_tr, m_tr, len(TRAIN)), fit(W, y_te, m_te, len(TEST))
    net_rate_te = y_te.sum() / m_te.sum()

    def capture(flag, y):
        return float(y[flag].sum() / y.sum())

    def rate_lift(flag):
        return float((y_te[flag].sum() / m_te[flag].sum()) / net_rate_te)

    res = {"years": {"train": TRAIN, "test": TEST},
           "carcasses": {"train": int(y_tr.sum()), "test": int(y_te.sum())}}
    # --- map 1: most deer (counts) ---
    f_tr, f_te, f_full = tr["cc"] == 5, te["cc"] == 5, full["cc"] == 5
    res["count_map"] = {
        "miles_flagged_share": float(mi[f_tr].sum() / mi.sum()),
        "in_sample_capture_full": capture(f_full, y_tr + y_te),       # what the page reports
        "in_sample_capture_train": capture(f_tr, y_tr),
        "holdout_capture": capture(f_tr, y_te),                        # the honest number
        "oracle_capture": capture(f_te, y_te),                         # best a 2022-25 map could do
        "top1_kept_in_test": float(mi[f_tr & f_te].sum() / mi[f_tr].sum()),
        "top10_kept_in_test": float(mi[(tr["cc"] >= 4) & (te["cc"] >= 4)].sum() / mi[tr["cc"] >= 4].sum()),
        "top1_in_test_top10": float(mi[f_tr & (te["cc"] >= 4)].sum() / mi[f_tr].sum()),
    }
    # the headline rule (build_web.headline_numbers): top 1% of road miles by kernel count
    def top_miles(v):
        o = np.argsort(-v)
        f = np.zeros(n, bool); f[o[: np.searchsorted(np.cumsum(mi[o]), SHARE * mi.sum())]] = True
        return f
    h_tr, h_te, h_full = top_miles(tr["deer_k"]), top_miles(te["deer_k"]), top_miles(full["deer_k"])
    # capture curve for the figure: share of 2022-2025 deer on the top x% of miles
    def top_share(v, share):
        o = np.argsort(-v)
        f = np.zeros(n, bool); f[o[: np.searchsorted(np.cumsum(mi[o]), share * mi.sum())]] = True
        return f
    xs = [0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1]
    res["capture_curve"] = {"share_of_miles": xs,
                            "picked_2016_2021": [capture(top_share(tr["deer_k"], x), y_te) for x in xs],
                            "best_possible": [capture(top_share(te["deer_k"], x), y_te) for x in xs]}
    res["headline_top1_miles"] = {"page_value": 0.178, "in_sample_full": capture(h_full, y_tr + y_te),
                                  "in_sample_train": capture(h_tr, y_tr), "holdout": capture(h_tr, y_te),
                                  "oracle": capture(h_te, y_te)}
    # --- map 2: risk per mile driven (rates) ---
    g_tr, g_te = tr["rc"] == 5, te["rc"] == 5
    res["rate_map"] = {
        "holdout_rate_lift": rate_lift(g_tr), "oracle_rate_lift": rate_lift(g_te),
        "top1_kept_in_test": float(mi[g_tr & g_te].sum() / mi[g_tr].sum()),
        "top10_kept_in_test": float(mi[(tr["rc"] >= 4) & (te["rc"] >= 4)].sum() / mi[tr["rc"] >= 4].sum()),
        "top1_in_test_top10": float(mi[g_tr & (te["rc"] >= 4)].sum() / mi[g_tr].sum()),
        "holdout_carcasses_per_mvmt_flagged_vs_network": [float(y_te[g_tr].sum() / m_te[g_tr].sum()), float(net_rate_te)],
    }
    # --- 1-mile stretches: what the popup shows ---
    sid = pd.factorize(lix.corridor.astype(str) + ":" + np.floor(lix.mile).astype(int).astype(str))[0]
    halves = {}
    for name, f in (("full", full), ("train", tr), ("test", te)):
        halves[name] = stretch_classes(sid, f)
    s_mi = np.bincount(sid, mi)
    for k, key in ((0, "count"), (1, "rate")):
        a, b, c = halves["train"][k], halves["test"][k], halves["full"][k]
        top = c == 5
        res[f"{key}_map"]["stretches_top1"] = int(top.sum())
        res[f"{key}_map"]["stretch_top1_in_both_halves"] = float(s_mi[top & (a == 5) & (b == 5)].sum() / s_mi[top].sum())
        res[f"{key}_map"]["stretch_top1_both_halves_top10"] = float(s_mi[top & (a >= 4) & (b >= 4)].sum() / s_mi[top].sum())
    pd.to_pickle({"sid": sid, **{f"{h}_{k}": halves[h][i] for h in halves for i, k in enumerate(("cc", "rc"))}},
                 A / "stretch_halves.pkl")

    # --- headline: worst single mile on US-93 at the north end of Flathead Lake ---
    data = json.loads((ROOT / "web" / "data.json").read_text())
    pop = data["stretches"]
    fl = [int(i) for i, r in pop.items() if "US-93" in r[0].split("/") and r[2] in ("Somers", "Lakeside")]
    per = lambda y, ny: np.bincount(sid, y, minlength=sid.max() + 1)[fl] / ny
    res["flathead_max_per_year"] = {"train": float(per(y_tr, len(TRAIN)).max()), "test": float(per(y_te, len(TEST)).max()),
                                    "same_mile": bool(np.argmax(per(y_tr, 1)) == np.argmax(per(y_te, 1)))}

    # --- headline: November ~2x, summer ~2/3 (state monthly rate, own exposure) ---
    def state_month(years):
        d = deer[deer.year.isin(years)]
        g = S.add_groups(d, "month")
        c = np.bincount(g.group - 1, g.Quantity, minlength=12)
        t = SW["mv_month"].sum(0)  # exposure share by month is the same each year (MDT factors)
        return ((c / c.sum()) / (t / t.sum())).round(2).tolist()
    res["state_month"] = {"train": state_month(TRAIN), "test": state_month(TEST)}

    # --- seasonal groups: does a stretch's pattern repeat? ---
    st = S.swing_test(SW)
    lab, cent = S.regimes(SW, 3)
    sig = st.sig.to_numpy()
    prof_ok = SW["D"].sum(1) >= S.MIN_DEER_K
    D_h = {}
    for name, ys in (("train", TRAIN), ("test", TEST)):
        d = deer[deer.year.isin(ys)]
        g = S.add_groups(d, "month")
        C = np.zeros((n, 12)); np.add.at(C, (g.lixel.to_numpy(), g.group.to_numpy() - 1), g.Quantity.to_numpy())
        D_h[name] = W @ C
    # Groups were fit on all years, so this asks: does each period on its own put the stretch back
    # in its group (nearest group centre)? Baseline: stretches with no significant pattern landing there in both periods.
    logc = np.log2(cent)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = {h: S.profiles(D_h[h], SW["T"]) for h in D_h}
    near = {h: np.argmin(((P[h][:, None, :] - logc[None]) ** 2).sum(2), 1) for h in D_h}
    finite = np.isfinite(P["train"]).all(1) & np.isfinite(P["test"]).all(1)
    res["patterns"] = {"patterned_miles": float(mi[sig].sum())}
    for j, nm in enumerate(S.REGIME_NAMES):
        m, base = sig & (lab == j), prof_ok & ~sig & finite
        both = lambda k: (near["train"] == j) & (near["test"] == j) & k
        res["patterns"][nm] = {"miles": float(mi[m].sum()),
                               "own_group_both_periods": float(mi[both(m & finite)].sum() / mi[m].sum()),
                               "chance_baseline": float(mi[both(base)].sum() / mi[base].sum())}
    # swing measured on 2022-2025 alone
    with np.errstate(invalid="ignore", divide="ignore"):
        sw_te, _ = S.swing(D_h["test"], SW["T"])
    res["patterns"]["test_swing_median"] = {"patterned": float(np.nanmedian(sw_te[sig])),
                                            "unpatterned": float(np.nanmedian(sw_te[prof_ok & ~sig]))}

    # --- species: top-1% overlap in each half ---
    sp = {}
    for name, ys in (("train", TRAIN), ("test", TEST)):
        top = {}
        for s in ("mule", "whitetail"):
            d = deer[deer.year.isin(ys) & (deer.species == s)]
            f = fit(W, np.bincount(d.lixel, d.Quantity, minlength=n).astype(float), col(ys), len(ys))
            top[s] = f["rc"] == 5
        sp[name] = {"mule_mi": float(mi[top["mule"]].sum()), "white_mi": float(mi[top["whitetail"]].sum()),
                    "shared_mi": float(mi[top["mule"] & top["whitetail"]].sum())}
    res["species_top1"] = sp

    # --- speed: <=45 vs 65-70, each half ---
    speed, _ = H.speed_limits(lix)
    res["speed_45_vs_65_70"] = {}
    for name, y, m in (("train", y_tr, m_tr), ("test", y_te, m_te)):
        r = H.speed_effect(lix, y, m, speed).loc["45 or less"]
        res["speed_45_vs_65_70"][name] = [round(r.ratio, 2), round(r.lo, 2), round(r.hi, 2)]

    (A / "backtest_web.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else list(o)))
    print(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else list(o)))


if __name__ == "__main__":
    # a flat world: carcasses proportional to traffic gives identical classes in every period
    W = np.eye(5)
    m = np.array([1., 2., 3., 4., 5.]) * 10
    a, b = fit(W, 0.3 * m, m, 1), fit(W, 0.6 * m, 2 * m, 2)
    assert (a["cc"] == b["cc"]).all() and (a["rc"] == b["rc"]).all()
    main()

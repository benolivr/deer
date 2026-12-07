"""Monthly deer-carcass rates per MVMT on the lixel network, and where they swing.

Same kernel and lixels as build_rate_lixels.py. Each month gets its own carcasses (with the
backward 2-day lag from carcass_seasons) and its own traffic (MDT monthly factors by factor
group). 2017 is dropped: its Apr-Sep recording gap would read as a seasonal pattern.

swing = rate in a stretch's worst 3-month window / its own whole-year rate.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import build_rate_lixels as B
from build_exposure import YEARS, season_mult, season_days
from carcass_seasons import LAG_DAYS, add_groups

DATA = Path(__file__).parent / "data"
CACHE = DATA / "seasonal_swing.pkl"
DROP_YEAR = 2017
MIN_DEER_K = 50.0  # least kernel-weighted carcasses (all months) for a profile to count
N_PERM = 200


def kernel_matrix(mid, sigma):
    """Sparse lixel x lixel weights, identical to B.smooth (peak 1, cut at 2 sigma)."""
    tree, rows = cKDTree(mid), []
    for i in range(0, len(mid), 5000):
        sg = sigma[i:i + 5000]
        m = cKDTree(mid[i:i + 5000]).sparse_distance_matrix(
            tree, 2 * sg.max(), output_type="coo_matrix").tocsr()
        rs = np.repeat(sg, np.diff(m.indptr))
        m.data = np.exp(-0.5 * (m.data / rs) ** 2) * (m.data <= 2 * rs)
        rows.append(m)
    return sparse.vstack(rows).tocsr()


def month_share(factor_grp):
    """Share of a lixel's yearly MVMT that falls in each month (+ lag days), rows sum ~1.02."""
    mult = season_mult(pd.read_csv(DATA / "monthly_traffic_factors.csv"))
    days = sum(season_days(y) for y in YEARS if y != DROP_YEAR).sort_index()
    days = days / days.sum() * 365.25
    w = mult[days.index] * (days + LAG_DAYS) / (mult[days.index] * days).sum(axis=1).to_numpy()[:, None]
    return w.reindex(factor_grp).to_numpy()


def build():
    net = B.load_network()
    net = net[net.sys.isin(B.SYSTEMS)]
    lix = B.make_lixels(net)
    n = np.maximum(1, np.ceil(net.geometry.length / B.LIXEL).astype(int))
    lix["factor_grp"] = np.repeat(net.FACTOR_GRP.to_numpy(), n)
    lix["tri"] = B.sample_tri(lix)
    lix = lix[lix.tri.notna()].reset_index(drop=True)
    lix["sigma_m"] = B.terrain_sigma(lix.tri.to_numpy())
    c = lix.geometry.interpolate(0.5, normalized=True)
    mid = np.c_[c.x, c.y]

    deer = B.load_deer_points(lix.crs)
    deer["lixel"] = B.assign(deer, mid, lix.corridor)
    deer = deer[(deer.lixel >= 0) & (deer.date.dt.year != DROP_YEAR)]
    deer["year"] = deer.date.dt.year
    deer["species"] = np.where(deer["Animal Type"].str.upper().str.contains("MULE"), "mule", "whitetail")
    g = add_groups(deer, "month")

    def counts(rows):  # lixel x 12
        return sparse.coo_matrix((rows.Quantity.to_numpy(float), (rows.lixel, rows.group - 1)),
                                 shape=(len(lix), 12)).toarray()

    W = kernel_matrix(mid, lix.sigma_m.to_numpy())
    mv = lix.mvmt_no2017.to_numpy()[:, None] * month_share(lix.factor_grp)
    even = g.year % 2 == 0
    out = {"lix": lix.drop(columns=["mvmt"]), "mid": mid,
           "deer": deer[["lixel", "date", "year", "species", "Quantity", "geometry"]],
           "T": W @ mv, "D": W @ counts(g), "D_even": W @ counts(g[even]), "D_odd": W @ counts(g[~even]),
           "D_mule": W @ counts(g[g.species == "mule"]), "D_white": W @ counts(g[g.species == "whitetail"]),
           "mv_month": mv}
    # permutation null: shuffle months among carcasses, locations fixed
    rng = np.random.default_rng(0)
    perm = []
    for _ in range(N_PERM):
        p = g.assign(group=rng.permutation(g.group.to_numpy()))
        perm.append(swing(W @ counts(p), out["T"])[0])
    out["swing_null"] = np.array(perm)
    pd.to_pickle(out, CACHE)
    return out


def load(rebuild=False):
    return build() if rebuild or not CACHE.exists() else pd.read_pickle(CACHE)


def rates(D, T):
    """Monthly rate relative to the stretch's whole-year rate (1 = average month)."""
    return (D / T) / (D.sum(1, keepdims=True) / T.sum(1, keepdims=True))


def swing(D, T, width=3):
    """Worst circular `width`-month window: (rate there / whole-year rate, first month 1-12)."""
    idx = (np.arange(12)[:, None] + np.arange(width)) % 12
    win = (D[:, idx].sum(2) / T[:, idx].sum(2)) / (D.sum(1) / T.sum(1))[:, None]
    return win.max(1), win.argmax(1) + 1


def profiles(D, T):
    """Monthly relative rate, log2 so 2x and 0.5x are equally far from flat."""
    return np.log2(np.clip(rates(D, T), 1 / 16, 16))


def cluster(X, k, seed=0):
    return KMeans(k, n_init=10, random_state=seed).fit(X)


def swing_test(S, alpha=0.05):
    """Swing, window start, and FDR-significant 'swings more than the state' for profiled lixels."""
    from statsmodels.stats.multitest import fdrcorrection
    ok = S["D"].sum(1) >= MIN_DEER_K
    with np.errstate(invalid="ignore", divide="ignore"):
        sw, start = swing(S["D"], S["T"])
    p = ((S["swing_null"] >= sw).sum(0) + 1) / (len(S["swing_null"]) + 1)
    sig = np.zeros(len(sw), bool)
    sig[ok] = fdrcorrection(p[ok], alpha)[0]
    return pd.DataFrame({"profiled": ok, "swing": sw, "start": start, "p": p, "sig": sig})


REGIME_NAMES = ("Winter-heavy", "November spike", "Statewide shape")


def regimes(S, k=3):
    """k-means labels on profiled lixels (-1 elsewhere), named by centroid shape."""
    ok = S["D"].sum(1) >= MIN_DEER_K
    m = cluster(profiles(S["D"][ok], S["T"][ok]), k)
    c = m.cluster_centers_
    winter = c[:, [0, 1, 2]].mean(1).argmax()
    rest = [i for i in range(k) if i != winter]
    nov = rest[np.argmax(c[rest, 10] - c[rest, 0])]
    order = [winter, nov] + [i for i in rest if i != nov]
    relabel = np.empty(k, int); relabel[order] = np.arange(k)
    lab = np.full(len(ok), -1); lab[ok] = relabel[m.labels_]
    return lab, 2 ** c[order]


def holdout_agreement(S, k):
    """Fit k-means on even years, predict odd-year profiles; ARI vs clusters fit on odd years."""
    ok = (S["D_even"].sum(1) >= MIN_DEER_K / 2) & (S["D_odd"].sum(1) >= MIN_DEER_K / 2)
    Xe, Xo = profiles(S["D_even"][ok], S["T"][ok]), profiles(S["D_odd"][ok], S["T"][ok])
    me, mo = cluster(Xe, k), cluster(Xo, k)
    return adjusted_rand_score(me.predict(Xo), mo.labels_)


if __name__ == "__main__":
    # flat world: carcasses proportional to traffic in every month -> no swing
    T = np.random.default_rng(1).uniform(1, 5, (4, 12))
    s, _ = swing(0.3 * T, T)
    assert np.allclose(s, 1) and np.allclose(rates(0.3 * T, T), 1)
    D = T.copy(); D[:, 9:12] *= 3  # Oct-Dec three times the rate
    s, start = swing(D, T)
    assert (start == 10).all() and (s > 1.5).all()
    print("ok")

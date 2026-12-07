"""Hotspot scoring methods, all on the same 1-mile units.

Every method takes (units, train counts y, train exposure mvmt) and returns a score where
higher = more of a hotspot. Methods never see test-period data.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.spatial import cKDTree

SIGMA = 2500.0  # m, the project's kernel width
MI = 1609.344


def counts_per_mile(u, y, mvmt):
    return y / u.len.to_numpy()


def aadt_only(u, y, mvmt):
    return u.aadt.to_numpy()


def _kernel(points, values, sigma):
    """Gaussian kernel sums (peak 1), cut at 2 sigma; sigma per evaluation point."""
    sigma = np.broadcast_to(np.asarray(sigma, float), len(points))
    tree = cKDTree(points)
    out = np.zeros((len(points), values.shape[1]))
    m = tree.sparse_distance_matrix(tree, 2 * sigma.max(), output_type="coo_matrix").tocsr()
    rs = np.repeat(sigma, np.diff(m.indptr))
    m.data = np.exp(-0.5 * (m.data / rs) ** 2) * (m.data <= 2 * rs)
    m = m + m.__class__((np.ones(len(points)), (np.arange(len(points)), np.arange(len(points)))), shape=m.shape) \
        if m.diagonal().min() == 0 else m
    return m @ values


def terrain_sigma(tri, strength=0.15, sigma=SIGMA):
    t = np.log(np.clip(tri, 1e-3, None))
    lo, hi = np.nanpercentile(t, [5, 95])
    s = np.clip((t - lo) / (hi - lo), 0, 1)
    return sigma * (1 + strength * (1 - 2 * np.nan_to_num(s, nan=0.5)))


def kernel_rate(u, y, mvmt, sigma=SIGMA, terrain=0.15, prior=1.0, along_route=False):
    """The project's current method at unit level: KDE(deer)/KDE(MVMT), shrunk toward the mean."""
    sg = terrain_sigma(u.tri.to_numpy(), terrain, sigma)
    v = np.c_[y, mvmt].astype(float)
    if along_route:
        k = np.zeros_like(v)
        mile = ((u.w + 0.5) * u.len.max()).to_numpy() * MI  # window centre along the route
        for rows in u.groupby("corridor").indices.values():
            k[rows] = _kernel(np.c_[mile[rows], np.zeros(len(rows))], v[rows], sg[rows])
    else:
        k = _kernel(u[["x", "y"]].to_numpy(), v, sg)
    mean = y.sum() / mvmt.sum()
    r = (k[:, 0] + prior * mean) / (k[:, 1] + prior)
    r[k[:, 0] == 0] = 0
    r[k[:, 1] < 1] = 0  # the project's traffic floor: unrated
    return r


def design(u):
    """SPF covariates. log(AADT) enters as an estimated coefficient, not an offset."""
    X = pd.DataFrame({"log_aadt": np.log(u.aadt.clip(lower=10)),
                      "log_tri": np.log(u.tri.fillna(u.tri.median()).clip(lower=0.1)),
                      "lanes4": (u.lanes.fillna(2) >= 3.5).astype(float),
                      "speed": u.speed.fillna(u.speed.median()) / 10,
                      "log_water": np.log(u.dist_water_m.fillna(u.dist_water_m.median()) + 50)})
    X = pd.concat([X, pd.get_dummies(u.sys, prefix="sys", drop_first=True, dtype=float)], axis=1)
    return sm.add_constant(X)


def fit_spf(u, y, years, covariates=True):
    """Negative binomial (NB2) SPF with offset log(length x years). Returns (mu, alpha, result)."""
    X = design(u) if covariates else sm.add_constant(pd.DataFrame({"log_aadt": np.log(u.aadt.clip(lower=10))}))
    off = np.log(u.len.to_numpy() * years)
    res = sm.NegativeBinomial(y, X, offset=off).fit(disp=0, maxiter=200)
    alpha = res.params["alpha"]
    mu = np.exp(X.to_numpy() @ res.params.drop("alpha").to_numpy() + off)
    return mu, alpha, res


def eb(u, y, mvmt, years=6, covariates=True, score="expected"):
    """HSM Empirical Bayes. score='expected' (EB per mile) or 'excess' (EB minus SPF, per mile)."""
    mu, alpha, _ = fit_spf(u, y, years, covariates)
    w = 1 / (1 + alpha * mu)
    est = w * mu + (1 - w) * y
    per_mile = lambda a: a / u.len.to_numpy()
    return per_mile(est) if score == "expected" else per_mile(est - mu)


METHODS = {
    "1 counts per mile": counts_per_mile,
    "2 AADT only": aadt_only,
    "3 current kernel rate": kernel_rate,
    "4a SPF + EB expected": lambda u, y, m: eb(u, y, m, score="expected"),
    "4b SPF + EB excess (HSM)": lambda u, y, m: eb(u, y, m, score="excess"),
    "6 along-route kernel rate": lambda u, y, m: kernel_rate(u, y, m, along_route=True),
}


if __name__ == "__main__":
    # self-checks on toy data
    u = pd.DataFrame({"corridor": ["A"] * 5, "w": range(5), "len": 1.0, "x": np.arange(5) * MI,
                      "y": 0.0, "tri": 5.0})
    y = np.array([0, 0, 10, 0, 0.0])
    m = np.full(5, 10.0)
    r = kernel_rate(u, y, m, prior=0)
    assert r.argmax() == 2 and r[0] < r[2]
    flat = kernel_rate(u, m * 0.5, m, prior=0)
    assert np.allclose(flat, 0.5)
    assert np.allclose(kernel_rate(u, m * 0.5, m, prior=1e9), 0.5)
    print("ok")

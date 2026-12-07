"""Hierarchical Bayesian hotspot model (NumPyro, NUTS).

  log lambda_i = X_i beta + phi_i                  expected collisions per mile per year
  phi: first-order random walk along each route   (spatial smoothing along the road)
  carcasses_i ~ NegBin(len_i * yrs * lambda_i * exp(a_c + s_sect))    recording varies by section
  crashes_i   ~ NegBin(len_i * yrs * lambda_i)                       police reporting assumed uniform

The crash anchor is an assumption: it lets the model separate maintenance-section recording
effects from true risk. With `use_crashes=False` the section effect is not identifiable from
risk and is omitted. Scores: posterior mean lambda per mile, and P(unit in top k).

Run with:  uv run --no-sync --with numpyro --with jax python -B audit/bayes.py
"""
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import A, load  # noqa: E402
from methods import design  # noqa: E402

numpyro.set_host_device_count(4)


def route_structure(u):
    """Index arrays for a random walk: first unit of each route starts at 0 offset."""
    u = u.reset_index(drop=True)
    order = np.lexsort((u.w.to_numpy(), u.corridor.to_numpy()))
    first = np.r_[True, u.corridor.to_numpy()[order][1:] != u.corridor.to_numpy()[order][:-1]]
    return order, first


def model(X, off, y, order, first, seg_id, start_idx, sect, n_sect, crash=None, off_k=None):
    n, p = X.shape
    beta = numpyro.sample("beta", dist.Normal(0, 2).expand([p]))
    s_rw = numpyro.sample("s_rw", dist.HalfNormal(0.5))
    phi_nb = numpyro.sample("phi_nb", dist.HalfNormal(5.0))  # NB concentration: absorbs unit-level noise
    z = numpyro.sample("z", dist.Normal(0, 1).expand([n]))
    steps = jnp.where(first, z * 1.0, z * s_rw)  # route starts: free level ~ N(0,1)
    cs = jnp.cumsum(steps)
    phi_sorted = cs - (cs - steps)[start_idx][seg_id]  # restart the walk at each route
    phi = jnp.zeros(n).at[order].set(phi_sorted)
    loglam = X @ beta + phi
    numpyro.deterministic("loglam", loglam)
    if crash is not None:
        s_s = numpyro.sample("s_sect", dist.HalfNormal(1.0))
        zs = numpyro.sample("zs", dist.Normal(0, 1).expand([n_sect]))
        a_c = numpyro.sample("a_c", dist.Normal(0, 2))
        phi_k = numpyro.sample("phi_k", dist.HalfNormal(5.0))
        numpyro.sample("y", dist.NegativeBinomial2(jnp.exp(loglam + off + a_c + s_s * zs[sect]), phi_nb), obs=y)
        numpyro.sample("k", dist.NegativeBinomial2(jnp.exp(loglam + off_k), phi_k), obs=crash)
    else:
        numpyro.sample("y", dist.NegativeBinomial2(jnp.exp(loglam + off), phi_nb), obs=y)


def fit(D, y, years, crash=None, crash_years=None, warmup=500, samples=500, chains=4, seed=0):
    u = D["u"].reset_index(drop=True)
    X = design(u)
    X = (X - X.mean()) / X.std().replace(0, 1)
    X["const"] = 1.0
    order, first = route_structure(u)
    sect_codes, sect = np.unique(u.maint_sect.fillna("none").astype(str), return_inverse=True)
    off = np.log(u.len.to_numpy() * years)
    kw = dict(X=jnp.asarray(X.to_numpy(float)), off=jnp.asarray(off), y=jnp.asarray(y),
              order=jnp.asarray(order), first=jnp.asarray(first),
              seg_id=jnp.asarray(np.cumsum(first) - 1), start_idx=jnp.asarray(np.where(first)[0]),
              sect=jnp.asarray(sect), n_sect=len(sect_codes))
    if crash is not None:
        kw.update(crash=jnp.asarray(crash), off_k=jnp.asarray(np.log(u.len.to_numpy() * crash_years)))
    mc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=warmup, num_samples=samples,
              num_chains=chains, progress_bar=True)
    t = time.time()
    mc.run(jax.random.PRNGKey(seed), extra_fields=("diverging",), **kw)
    s = mc.get_samples()
    from numpyro.diagnostics import summary
    sm = summary(mc.get_samples(group_by_chain=True), prob=0.9)
    diag = {k: (float(np.nanmax(v["r_hat"])), float(np.nanmin(v["n_eff"])))
            for k, v in sm.items() if k in ("beta", "s_rw", "phi_nb", "phi_k", "s_sect", "a_c", "z")}
    loglam = np.asarray(s["loglam"])
    rec = (np.asarray(s["a_c"])[:, None] + np.asarray(s["s_sect"])[:, None] * np.asarray(s["zs"])[:, sect]
           if crash is not None else 0.0)  # log recording multiplier per draw x unit
    ppc = check_ppc(np.random.default_rng(seed), np.asarray(y), loglam + off + rec, np.asarray(s["phi_nb"]))
    n_div = int(np.asarray(mc.get_extra_fields()["diverging"]).sum())
    return {"loglam": loglam, "diag": diag, "seconds": time.time() - t, "ppc": ppc, "divergences": n_div,
            "sect_codes": sect_codes,
            "sect_effect": (np.asarray(s["s_sect"])[:, None] * np.asarray(s["zs"])).mean(0) if crash is not None else None}


def check_ppc(rng, y, log_mu, conc, n=200):
    """Observed vs replicated carcass counts: share of zero units, variance, top-1% share of carcasses."""
    stat = lambda v: (np.mean(v == 0), np.var(v), np.sort(v)[::-1][: max(1, len(v) // 100)].sum() / max(v.sum(), 1))
    idx = rng.choice(len(log_mu), min(n, len(log_mu)), replace=False)
    rep = []
    for i in idx:
        mu = np.exp(log_mu[i])
        rep.append(stat(rng.poisson(rng.gamma(conc[i], mu / conc[i]))))
    rep = np.array(rep)
    obs = np.array(stat(y))
    return {"names": ["zero share", "variance", "top-1% share"], "obs": obs.tolist(),
            "rep_q05_q50_q95": np.percentile(rep, [5, 50, 95], axis=0).T.tolist(),
            "p_rep_ge_obs": (rep >= obs).mean(0).tolist()}


def top_prob(loglam, length, share):
    """P(unit is among the highest-lambda units covering `share` of miles), per posterior draw."""
    hits = np.zeros(loglam.shape[1])
    for draw in loglam:
        order = np.argsort(-draw)
        k = np.searchsorted(np.cumsum(length[order]), share * length.sum()) + 1
        hits[order[:k]] += 1
    return hits / len(loglam)


if __name__ == "__main__":
    D = load()
    yrs = D["n_train_years"]
    # crashes in the training years only, so the holdout stays clean
    import pickle as pk
    o = pk.load(open(A / "units_1mi.pkl", "rb"))
    c = o["crashes"]
    crash_tr = np.bincount(c.unit[(c.unit >= 0) & c.year.between(2016, 2021)], minlength=len(D["u"])).astype(float)
    quick = "--quick" in sys.argv
    kw = dict(warmup=100, samples=100, chains=2) if quick else {}
    if "--smoke" in sys.argv:
        kw = dict(warmup=10, samples=10, chains=2)
    out = {}
    fn = A / ("bayes_smoke.pkl" if "--smoke" in sys.argv else "bayes_quick.pkl" if quick else "bayes.pkl")
    # the two-source model is the one that answers the recording question, so it runs first,
    # and each model is saved as soon as it finishes
    for name, cr in (("bayes two-source", crash_tr), ("bayes carcass-only", None)):
        r = fit(D, D["train_y"], yrs, crash=cr, crash_years=6, **kw)
        L = D["u"].len.to_numpy()
        r["p_top1"] = top_prob(r["loglam"], L, 0.01)
        r["p_top5"] = top_prob(r["loglam"], L, 0.05)
        r["mean_lam"] = np.exp(r["loglam"]).mean(0)
        r["loglam"] = None  # keep the file small
        out[name] = r
        print(name, f"{r['seconds']:.0f}s", r["diag"], "divergences", r["divergences"], r["ppc"], flush=True)
        with open(fn, "wb") as fh:
            pk.dump(out, fh)

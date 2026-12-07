"""160 m lixels on the MDT-collected network, carcasses and MVMT per lixel, terrain-varying kernel rate.

Writes data/rate_lixels.gpkg (layers lixels_master, hazard_tiers_no_tri)."""
import numpy as np

from deer import DATA
from deer.lixels import (
                         MIN_MVMT,
                         SYSTEMS,
                         assign,
                         load_deer_points,
                         load_network,
                         make_lixels,
                         no_tri_layer,
                         sample_tri,
                         smooth,
                         terrain_sigma,
                         tier,
)

net = load_network()
net = net[net.sys.isin(SYSTEMS)]
lix = make_lixels(net)
assert np.isclose(lix.mvmt.sum(), net.mvmt_year.sum())  # cutting conserves exposure
lix["tri"] = sample_tri(lix)
print(f"dropping {lix.tri.isna().sum()} lixels outside Montana")
lix = lix[lix.tri.notna()].reset_index(drop=True)
lix["sigma_m"] = terrain_sigma(lix.tri.to_numpy())
c = lix.geometry.interpolate(0.5, normalized=True)
mid = np.c_[c.x, c.y]
deer = load_deer_points(lix.crs)
idx = assign(deer, mid, lix.corridor)
ok = idx >= 0
lix["deer"] = np.bincount(idx[ok], deer.Quantity[ok], minlength=len(lix))
vals = lix[["deer", "mvmt"]].to_numpy(float)

# a uniform rate must come back uniform, and strength 0 must equal the fixed kernel
u = smooth(mid, np.c_[lix.mvmt * 0.5, lix.mvmt], lix.sigma_m.to_numpy())
assert np.allclose(u[:, 0] / u[:, 1], 0.5)
flat = smooth(mid, vals)
assert np.allclose(flat, smooth(mid, vals, terrain_sigma(lix.tri.to_numpy(), 0)))
t = terrain_sigma(np.array([1.0, 5.0, 60.0]))
assert t[0] > t[1] > t[2]  # more rugged -> narrower

lix["deer_k"], lix["mvmt_k"] = smooth(mid, vals, lix.sigma_m.to_numpy()).T
lix["rate"] = lix.deer_k / lix.mvmt_k
drawn = (lix.mvmt_k >= MIN_MVMT).to_numpy()
lix["hazard_tier"], p = tier(lix.rate.to_numpy(), drawn)
lix["rate_flat"] = flat[:, 0] / flat[:, 1]
lix["hazard_tier_flat"], p_flat = tier(lix.rate_flat.to_numpy(), flat[:, 1] >= MIN_MVMT)

lix.insert(0, "lixel_id", range(len(lix)))
tmp = DATA / "rate_lixels.tmp.gpkg"  # swap in only when complete
tmp.unlink(missing_ok=True)
lix.to_file(tmp, layer="lixels_master", driver="GPKG")
no_tri_layer(lix).to_file(tmp, layer="hazard_tiers_no_tri", driver="GPKG")
tmp.replace(DATA / "rate_lixels.gpkg")
print(f"{len(lix):,} lixels; deer assigned {deer.Quantity[ok].sum():,} of {deer.Quantity.sum():,}")
print("statewide rate", lix.deer.sum() / lix.mvmt.sum())
print("breaks p50/75/90/99 (deer per MVMT):", p.round(3), "flat kernel:", p_flat.round(3))
print(lix.hazard_tier.value_counts().sort_index().to_string())

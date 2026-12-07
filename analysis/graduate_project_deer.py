# %% [markdown]
# # When and Where Montana's Deer Risk Peaks
# ### Ben Oliver 790890107
#
# My Project 1 map of deer carcasses on Montana highways ended up getting a lot more attention than I expected- an interview with NBC Montana, a meeting about a draft wildlife-markers bill, and people from around the state reaching out. Almost every question I got was about timing. When is it worst? Are some roads only bad in the fall? Should a warning sign be up all year, or just for a few weeks? My Project 1 map couldn't answer any of that, because it lumped ten years into one number per road and didn't account for traffic at all.
#
# ##### Hypothesis
# Deer risk per mile driven on Montana's state highways is concentrated in time as well as in place. A minority of stretches carry far more of their risk in a few months than the state as a whole does, and those stretches fall into a small number of seasonal patterns that repeat in independent years.
#
# ##### Short answer
# I think it's supported. Statewide, November runs 1.9 times the yearly average, and 670 miles of highway swing harder than that. They sort into three k-means patterns (winter-heavy, a November spike, and the statewide shape but stronger), and the same patterns show up when I split the years in half.
#
# ### How to read this notebook
# Views 1 to 8 are the revision process, and View 8 is FINAL. The machine learning is k-means in Views 6 and 8. After that, the checks and extensions are figures with short notes, since the full write-ups live on two pages: the public map at [benoliver.dev/deer](https://benoliver.dev/deer/) and its [methods page](https://benoliver.dev/deer/methods/).
#
# ---
#
# ### Data Sources
# | Data | Source | Pulled by | Used for |
# |---|---|---|---|
# | Deer carcass pickups, 2016-2025 (53,290 records, 56,307 deer) | MDT carcass spreadsheet (Project 1) | `carcass_seasons.py` | Everything |
# | Traffic AADT and count histories | MDT Traffic MapServer | `fetch_mdt_traffic.py` (REST) | Exposure |
# | Monthly traffic factors | MDT Adjustment Factors PDF | `parse_adjustment_factors.py` | Monthly exposure |
# | Terrain Ruggedness Index, 1 km | EarthEnv, from GMTED2010 | `fetch_terrain.py` (cloud GeoTIFF) | Kernel width |
# | Reported animal crashes, 2015-2024 | MDT Public Crash Information | `fetch_animal_crashes.py` (REST) | Checks 2, 4 |
# | Speed limits | MDT ALTIS route events | `fetch_speed_limits.py` (REST) | Extension B |
# | Highway Patrol stops, 2009-2017 | Stanford Open Policing Project | `fetch_mhp_stops.py` | Extension B |
# | Winter range, restricted areas, CWD zones, districts | FWP | `fetch_fwp.py` (ArcGIS REST) | Extensions A, B |
# | Deer harvest by district, 2016-2025 | FWP harvest reports | CSV export | Extension A |
# | 2020 census blocks, city limits | U.S. Census TIGER/Line | download | Extensions A, B |
#
# All the analysis lives in `build_exposure.py`, `build_rate_lixels.py`, `seasonal_swing.py`, `hunting_zones.py` and `audit/`, and the notebook only draws. One thing to keep in mind: a carcass is a deer a crew picked up, not a crash. Pickups can lag by a couple of days, so a deer found within two days of a month boundary counts toward both months.
#
# ---

# %%
import json
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patheffects  # noqa: F401  (town label halos)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.ndimage import uniform_filter
from scipy.stats import spearmanr

import build_rate_lixels as B
import hunting_zones as H
import seasonal_swing as S
from carcass_seasons import add_groups
from audit import methods_figures as MF

warnings.filterwarnings("ignore", category=RuntimeWarning)
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
P1 = Path("../502_project1")
AUDIT = Path("data/audit")  # saved results of the audit/ scripts
CACHE = Path("data/nb_cache"); CACHE.mkdir(exist_ok=True)
REBUILD = False  # set True after changing an analysis script, so cached results are recomputed


def cached(name, fn):
    """Run fn once and keep the result on disk, so a fresh kernel can go straight to plotting."""
    # ponytail: keyed by name only, so it goes stale if inputs change; REBUILD is the escape hatch
    f = CACHE / f"{name}.pkl"
    if f.exists() and not REBUILD:
        return pd.read_pickle(f)
    out = fn()
    pd.to_pickle(out, f)
    return out


state = gpd.read_file(f"zip://{P1}/MontanaStateBoundary.zip!State.gdb").to_crs(6514)
towns = gpd.read_file(P1 / "County_Largest_Towns_1992").to_crs(6514)
towns = towns[towns.NAME.isin(["Missoula", "Kalispell", "Great Falls", "Helena", "Butte", "Bozeman",
                               "Billings", "Havre", "Miles City", "Glendive", "Lewistown"])]
master = gpd.read_file("data/rate_lixels.gpkg", layer="lixels_master")
SW = S.load()                 # monthly kernel sums, built by seasonal_swing.build()
lix = SW["lix"]
assert len(lix) == len(master)  # same 160 m lixels in both
MI = lix.geometry.length.to_numpy() / 1609.344
D, T = SW["D"], SW["T"]       # lixel x month kernel sums: carcasses, MVMT
months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
x = np.arange(12)

# %%
# Plot style: everything a figure shares. Rerun this cell, then any plot cell, to restyle.
mpl.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "axes.titlesize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
# turbo samples, copied from the Project 1 / QGIS style (MT-MAP-01-...-NORMALIZED.qgz)
TIER_COLORS = {"0. No Collisions": "#c8c8c8", "1. Low": "#2d70b7", "2. Moderate": "#38c266",
               "3. High": "#e2dc38", "4. Very High": "#ff5e12", "5. Critical Hotspot": "#af0000",
               "0. Insufficient Traffic": "#ececec"}
TIER_LABELS = ["below p50", "p50-p75", "p75-p90", "p90-p99", "top 1%"]
HOT = "#af0000"
REG_COLORS = ["#2166ac", "#e08214", "#878787"]
FINAL_NAMES = ["Winter-heavy", "November spike", "Statewide shape, stronger"]
SP_COLORS = {"mule": "#762a83", "whitetail": "#1b7837"}
ZC = {"closed": "#4d4d4d", "weapons_restricted": "#fdae61", "city_limits": "#2c7bb6", "libby_cwd": "#d7191c"}
OUT_RIGHT = {"loc": "upper left", "bbox_to_anchor": (1.0, 1.0)}
BELOW = {"loc": "upper center", "bbox_to_anchor": (0.5, 0.0), "ncol": 3}


def frame(ax, bounds=None, scale_km=100, labels=True):
    """State outline, towns, scale bar, north arrow; no axes."""
    state.boundary.plot(ax=ax, color="0.55", lw=0.6, zorder=0)
    x0, y0, x1, y1 = bounds if bounds is not None else state.total_bounds
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_axis_off()
    if labels:
        t = towns.cx[x0:x1, y0:y1]
        ax.scatter(t.geometry.x, t.geometry.y, s=9, c="k", zorder=5)
        for r in t.itertuples():
            ax.annotate(r.NAME, (r.geometry.x, r.geometry.y), xytext=(3, 3), textcoords="offset points",
                        fontsize=7.5, zorder=6, path_effects=[mpl.patheffects.withStroke(linewidth=2, foreground="w")])
    w, h = x1 - x0, y1 - y0
    bx, by = x0 + 0.03 * w, y0 + 0.04 * h
    ax.plot([bx, bx + scale_km * 1000], [by, by], color="k", lw=2)
    ax.text(bx + scale_km * 500, by + 0.012 * h, f"{scale_km} km", ha="center", va="bottom", fontsize=8)
    ax.annotate("N", xy=(x1 - 0.03 * w, y1 - 0.06 * h), xytext=(x1 - 0.03 * w, y1 - 0.16 * h),
                ha="center", fontsize=9, arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))


def lines(ax, gdf, values, cmap=None, colors=None, lw=0.9, order=None):
    """Draw lixels, highest values on top."""
    o = np.argsort(values if order is None else order, kind="stable")
    g = gdf.iloc[o]
    if colors is not None:
        g.plot(ax=ax, color=np.asarray(colors, dtype=object)[o], lw=lw)
    else:
        g.plot(ax=ax, column=np.asarray(values)[o], cmap=cmap, lw=lw)


def draw_tiers(ax, tiers, lw=0.8):
    """Color lixels by percentile class; hotter classes on top."""
    t = pd.Series(tiers)
    rank = t.str[0].astype(int).to_numpy() - t.str.contains("Insuff").to_numpy()
    lines(ax, lix, rank, colors=t.map(TIER_COLORS).to_numpy(), lw=lw)


def tier_legend(ax, title, extra=("0. No Collisions",), **kw):
    h = [Patch(color=TIER_COLORS[k], label=l) for k, l in zip(list(TIER_COLORS)[1:6], TIER_LABELS)]
    h += [Patch(color=TIER_COLORS[k], label={"0. No Collisions": "no carcasses nearby",
                                             "0. Insufficient Traffic": "too little traffic to rate"}[k]) for k in extra]
    ax.legend(handles=h, title=title, fontsize=8, title_fontsize=8.5, frameon=False, **(OUT_RIGHT | kw))

# %% [markdown]
# ## Where are deer picked up?
#
# ##### View 1: Every carcass as a point
# I started where Project 1 started- every deer MDT picked up from 2016 to 2025, one dot each.

# %%
deer_pts = cached("deer_points", lambda: (lambda d: pd.DataFrame(
    {"x": d.geometry.x, "y": d.geometry.y, "n": d.Quantity}))(B.load_deer_points(lix.crs)))

# %%
fig, ax = plt.subplots(figsize=(11, 6.4))
ax.scatter(deer_pts.x, deer_pts.y, s=0.4, c="tab:red", alpha=0.25, lw=0)
frame(ax)
ax.set_title(f"Deer carcasses picked up by MDT, 2016-2025 (n = {deer_pts.n.sum():,})")
fig.savefig(FIG / "view_01_points.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ##### View 1 Critique
# Obviously this has its fair share of problems. The dots pile on top of each other along the busy corridors, so the darkest roads are just where the overplotting is worst. Points also ignore the road network, so a dot 300 m off the road looks the same as one on it. Next, I snapped the carcasses to their roads and smoothed along them.

# %% [markdown]
# ##### View 2: Carcass density along roads, one kernel width
# I cut MDT's road layer into 160 m pieces (lixels) and summed the carcasses around each one with a Gaussian kernel ($\sigma$ = 2.5 km), which is the Project 1 method on a better road layer. The colors are percentile classes, the scheme the Project 1 feedback liked.

# %%
c = lix.geometry.interpolate(0.5, normalized=True)
mid = np.c_[c.x, c.y]
deer_flat = cached("deer_flat", lambda: B.smooth(mid, master[["deer"]].to_numpy(float))[:, 0])
t_flat, _ = B.tier(deer_flat, np.ones(len(lix), bool))

# %%
fig, ax = plt.subplots(figsize=(11, 6.4))
draw_tiers(ax, t_flat)
frame(ax)
tier_legend(ax, "Carcass density\n(percentile class)")
ax.set_title("Deer carcass density along state highways, fixed 2.5 km kernel, 2016-2025")
fig.savefig(FIG / "view_02_kde_fixed.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ##### View 2 Critique
# This reads a lot better, but one bandwidth for the whole state treats a canyon road like the open plains. In rugged country deer cross through narrow draws, and a 2.5 km kernel smears that crossing into the next drainage over. That's the exact bandwidth question the Project 1 feedback raised, so next I let the width vary with terrain.

# %% [markdown]
# ##### View 3: Kernel width that varies with terrain
# Each lixel now gets its own width from the Terrain Ruggedness Index, from 2.875 km on the flattest roads down to 2.125 km on the most rugged. To keep this fast, the neighbor search uses a k-d tree, so each lixel only looks at lixels within its own $2\sigma$. It ends up moving 23 of the 94 top-1% miles.

# %%
t_vary, _ = B.tier(master.deer_k.to_numpy(), np.ones(len(lix), bool))
top = lambda t: pd.Series(t).str.startswith("5").to_numpy()
print(f"top-1% miles that change class with the varying width: "
      f"{MI[top(t_vary) ^ top(t_flat)].sum():.0f} of {MI[top(t_vary)].sum():.0f}")

# %%
fig, axs = plt.subplots(1, 2, figsize=(15, 4.9))
lines(axs[0], lix, lix.sigma_m, cmap="turbo_r", lw=0.8)
sm = plt.cm.ScalarMappable(cmap="turbo_r", norm=plt.Normalize(lix.sigma_m.min() / 1000, lix.sigma_m.max() / 1000))
fig.colorbar(sm, ax=axs[0], shrink=0.6, label="Kernel width $\\sigma$ (km)\nnarrower where rugged")
frame(axs[0], labels=False)
axs[0].set_title("Kernel width from terrain ruggedness")
draw_tiers(axs[1], t_vary)
frame(axs[1])
tier_legend(axs[1], "Carcass density\n(percentile class)")
axs[1].set_title("Carcass density, terrain-varying kernel")
fig.savefig(FIG / "view_03_kde_varying.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ##### View 3 Critique
# The width follows the land now, but this is still a count map, and counts mostly track how many cars drive by. The top classes sit right on I-90 and around Missoula, Kalispell and Billings. That's the exposure problem Project 1 lost points for, so next I divided by vehicle miles traveled.

# %% [markdown]
# ##### View 4: Risk per mile driven
# The rate is kernel-summed carcasses over kernel-summed million vehicle miles (MVMT), with the same terrain kernel on both, so a road where carcasses rise exactly with traffic reads as average. I grayed out lixels with less than 1 MVMT nearby, since a couple of carcasses on an empty road would make a silly rate.

# %%
drawn = (master.mvmt_k >= B.MIN_MVMT).to_numpy()
t_rate, rate_breaks = B.tier(master.rate.to_numpy(), drawn)
hot = pd.Series(t_rate).str.startswith(("4", "5")).to_numpy()   # top 10%, used in the extensions
top1 = pd.Series(t_rate).str.startswith("5").to_numpy()
print("rate breaks p50/p75/p90/p99 (carcasses per MVMT):", rate_breaks.round(2))

# %%
fig, ax = plt.subplots(figsize=(11, 6.4))
draw_tiers(ax, t_rate)
frame(ax)
tier_legend(ax, "Carcasses per million\nvehicle miles (percentile)", extra=("0. No Collisions", "0. Insufficient Traffic"))
ax.set_title("Deer carcasses per million vehicle miles, terrain-varying kernel, 2016-2025")
fig.savefig(FIG / "view_04_rate.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# To see what dividing by traffic actually did, I took each stretch's percentile under the rate minus its percentile under density. Red stretches move up once traffic is counted, and blue ones move down.

# %%
SYSTEM_NAMES = {"I": "Interstate", "N": "NHS", "P": "Primary", "S": "Secondary", "X": "Other state"}
rated = drawn & (master.deer_k.to_numpy() > 0)
pct = lambda v: pd.Series(v[rated]).rank(pct=True).to_numpy() * 100
shift = np.full(len(lix), np.nan)
shift[rated] = pct(master.rate.to_numpy()) - pct(master.deer_k.to_numpy())
dens_hot = pd.Series(t_vary).str.startswith(("4", "5")).to_numpy()
moves = pd.DataFrame({"entered": hot & ~dens_hot, "left": dens_hot & ~hot, "system": lix.system, "mi": MI})
moved = pd.DataFrame({k: moves[moves[k]].groupby("system").mi.sum() for k in ("entered", "left")}).reindex(
    list(SYSTEM_NAMES)).fillna(0)
print(f"median |shift| {np.nanmedian(np.abs(shift)):.0f} percentile points; "
      f"top-10% miles entered {moves.mi[moves.entered].sum():.0f}, left {moves.mi[moves.left].sum():.0f}")
print(moved.round(0))

# %%
fig = plt.figure(figsize=(15, 6.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.55], wspace=0.4)
ax = fig.add_subplot(gs[0, :2])
lix[~rated].plot(ax=ax, color="0.88", lw=0.45)
norm = TwoSlopeNorm(vmin=-60, vcenter=0, vmax=60)
lines(ax, lix[rated], np.clip(shift[rated], -60, 60), cmap="RdBu_r", lw=0.9, order=np.abs(shift[rated]))
fig.colorbar(plt.cm.ScalarMappable(cmap="RdBu_r", norm=norm), ax=ax, shrink=0.6, extend="both",
             label="Change in percentile rank\n(rate minus carcass density)")
frame(ax)
ax.set_title("Where dividing by traffic moves a stretch up (red) or down (blue)")

a = fig.add_subplot(gs[0, 2])
yy = np.arange(len(moved))[::-1]
a.barh(yy + 0.2, moved.entered, 0.4, color=plt.cm.RdBu_r(0.85), label="enters the top 10%")
a.barh(yy - 0.2, moved.left, 0.4, color=plt.cm.RdBu_r(0.15), label="leaves the top 10%")
a.set_yticks(yy, [SYSTEM_NAMES[k] for k in moved.index]); a.set_xlabel("Road miles")
a.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
a.set_title("Traffic moves the hotspot list\noff the interstate", fontsize=10)
fig.savefig(FIG / "view_04b_normalization_shift.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# I-90 falls the furthest (a median of 40 percentile points), along with the busy approaches to the bigger towns, and the quiet two-lane roads in the river valleys move up. About 530 miles enter the top 10% and about the same leave it. Of the 134 interstate miles in the top 10% by count, 119 leave and none join.

# %% [markdown]
# ##### View 4 Critique
# I was pretty happy with this one- the hot classes moved off the interstate and onto the Bitterroot, the Flathead, US-2 and the Yellowstone, which is what the rate is for. However, one number per year hides when the risk happens, and timing is what everyone kept asking me about. Seasonal warning signs only make sense where risk is seasonal, so next I split the rate by season, with each season's own traffic.

# %% [markdown]
# ## When does the risk peak?
#
# ##### View 5: Four seasons on one scale, and the statewide year
# Each season uses only its own carcasses and its own vehicle miles (recreation roads carry about three times as much traffic in summer as in winter), and all four maps share the whole-year breaks from View 4, so a color means the same thing in every season. I left out 2017 from here on, since April to September of 2017 has about a fifth of a normal year's carcasses, a recording gap that would look like a seasonal pattern.

# %%
SEAS = {"Winter (Dec-Feb)": [11, 0, 1], "Spring (Mar-May)": [2, 3, 4],
        "Summer (Jun-Aug)": [5, 6, 7], "Fall (Sep-Nov)": [8, 9, 10]}
season_tiers = {name: B.tier(D[:, m].sum(1) / T[:, m].sum(1), T[:, m].sum(1) >= B.MIN_MVMT / 4, rate_breaks)[0]
                for name, m in SEAS.items()}
deer_share, traffic_share = D.sum(0) / D.sum(), T.sum(0) / T.sum()
state_rel = deer_share / traffic_share
g = add_groups(SW["deer"].rename_axis("source_row").reset_index(), "month")
year_rel = {y: (s / s.sum()).to_numpy() / traffic_share
            for y, s in ((y, gy.groupby("group").Quantity.sum().reindex(range(1, 13), fill_value=0))
                         for y, gy in g.groupby("year"))}
print("statewide monthly rate / yearly average:", dict(zip(months, state_rel.round(2))))

# %%
fig = plt.figure(figsize=(15, 12.5))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.8], hspace=0.12, wspace=0.02)
for i, (name, t) in enumerate(season_tiers.items()):
    ax = fig.add_subplot(gs[i // 2, i % 2])
    draw_tiers(ax, t)
    frame(ax, labels=i == 0, scale_km=100)
    ax.set_title(f"{name}: {MI[pd.Series(t).str.startswith(('4', '5')).to_numpy()].sum():,.0f} mi above p90")
    if i == 3:
        tier_legend(ax, "Carcasses per MVMT\n(whole-year percentiles)", extra=("0. No Collisions", "0. Insufficient Traffic"),
                    loc="center left", bbox_to_anchor=(1.0, 0.5))

ax = fig.add_subplot(gs[2, :])
ax.bar(x - 0.2, deer_share * 100, 0.4, color="tab:red", alpha=0.75, label="share of carcasses")
ax.bar(x + 0.2, traffic_share * 100, 0.4, color="0.6", label="share of vehicle miles")
ax.set_ylabel("Share of year (%)"); ax.set_xticks(x, months)
ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
for r in year_rel.values():
    ax2.plot(x, r, color="0.5", lw=0.6, alpha=0.6)
ax2.plot(x, state_rel, color="k", lw=2.2, marker="o", ms=4, label="rate / yearly average")
ax2.axhline(1, color="k", lw=0.6, ls=":")
ax2.set_ylabel("Rate per mile driven,\nrelative to yearly average")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2 + [Line2D([], [], color="0.5", lw=0.6)], l1 + l2 + ["single years (2017 left out)"],
          loc="upper center", ncol=4, frameon=False, fontsize=8.5)
ax.set_ylim(0, 16); ax2.set_ylim(0, 2.6)
ax.set_title("Statewide: November is the riskiest month to drive, summer the safest")
fig.suptitle("Deer carcasses per million vehicle miles by season, 2016-2025 without 2017", y=0.91, fontsize=13)
fig.savefig(FIG / "view_05_seasons.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# The same thing month by month, as an animation. It's pretty noisy, since each month only gets a twelfth of the carcasses, which is why I work with full 12-month profiles from here on instead of single months.

# %%
segs = [np.asarray(gm.coords)[:, :2] for gm in lix.geometry]
month_tiers = [pd.Series(B.tier(D[:, mo] / T[:, mo], T[:, mo] >= B.MIN_MVMT / 12, rate_breaks)[0]) for mo in range(12)]

# %%
fig = plt.figure(figsize=(10, 7.2))
ax = fig.add_axes([0, 0.24, 0.76, 0.72])
cax = fig.add_axes([0.08, 0.05, 0.66, 0.15])
lc_lo, lc_hi = LineCollection([], lw=0.6), LineCollection([], lw=1.1)  # hot lixels drawn on top
ax.add_collection(lc_lo); ax.add_collection(lc_hi)
frame(ax)
tier_legend(ax, "Carcasses per MVMT\n(whole-year percentiles)", extra=("0. No Collisions", "0. Insufficient Traffic"))
title = ax.set_title("", fontsize=13)
cax.plot(x, state_rel, color="k", lw=1.5); cax.axhline(1, color="k", lw=0.5, ls=":")
cax.set_xticks(x, months); cax.set_ylabel("statewide rate /\nyearly average", fontsize=8)
dot = cax.scatter([0], [state_rel[0]], s=70, c="tab:red", zorder=5)


def update(mo):
    t = month_tiers[mo]
    c, hi = t.map(TIER_COLORS).to_numpy(), t.str.startswith(("3", "4", "5")).to_numpy()
    lc_lo.set_segments([segs[i] for i in np.where(~hi)[0]]); lc_lo.set_color(c[~hi])
    lc_hi.set_segments([segs[i] for i in np.where(hi)[0]]); lc_hi.set_color(c[hi])
    title.set_text(f"Deer carcasses per million vehicle miles: {months[mo]} (2016-2025 without 2017)")
    dot.set_offsets([[mo, state_rel[mo]]])
    return lc_lo, lc_hi, title, dot


FuncAnimation(fig, update, frames=12).save(FIG / "view_05_monthly.gif", writer=PillowWriter(fps=1.2), dpi=90)
plt.close(fig)
Image(filename=FIG / "view_05_monthly.gif")

# %% [markdown]
# ##### View 5 Critique
# Fall jumps out right away against the pale summer map. However, every road gets redder in fall because the whole state does, so these maps can't tell me which stretches swing more than the state. A road that is moderate all year looks the same as one that is quiet all summer and dangerous for six weeks. Next, I gave each stretch one number for its own swing and tested it against chance.

# %% [markdown]
# ##### View 6: Each stretch's own seasonal swing, and the patterns it falls into
# Swing is a stretch's rate in its worst three months over its own yearly rate, so a flat stretch scores 1 and the state as a whole scores about 1.6. To tell real swings from noise, I shuffled the months among all carcasses 200 times while keeping every carcass in place, which keeps the statewide seasonal mix but breaks any local timing, and kept stretches that beat their shuffles after a 5% FDR correction.
#
# This is where the machine learning comes in. I ran k-means on each stretch's 12-month profile (log2 of each month's rate over the yearly rate, so 2x and 0.5x are equally far from flat). To pick k, I fit k-means separately on even and odd years and scored how often the two put the same stretches together with the adjusted Rand index (ARI, where 0 is chance and 1 is identical). k = 3 wins by a good margin, at 0.70.

# %%
st = S.swing_test(SW)
lab, centers = S.regimes(SW, 3)
ks = range(2, 8)
ari = cached("holdout_ari", lambda: [S.holdout_agreement(SW, k) for k in ks])
pr = st.profiled.to_numpy()
state_swing = S.swing(D.sum(0, keepdims=True), T.sum(0, keepdims=True))[0][0]
bands = [np.percentile(S.rates(D[lab == j], T[lab == j]), [25, 75], axis=0) for j in range(3)]
print(f"profiled lixels {pr.sum():,}; swing beats the state after FDR: {st.sig[pr].mean():.0%} "
      f"({MI[st.sig].sum():,.0f} mi); ARI by k:", dict(zip(ks, np.round(ari, 2))))

# %%
fig = plt.figure(figsize=(15, 9.5))
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 0.9], hspace=0.18, wspace=0.25)
ax = fig.add_subplot(gs[0, :2])
lix[~pr].plot(ax=ax, color="0.88", lw=0.5)
lines(ax, lix[pr], np.clip(st.swing[pr], 1, 4), cmap="turbo", lw=1.1)
sm = plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(1, 4))
fig.colorbar(sm, ax=ax, shrink=0.7, extend="max",
             label=f"Swing: worst 3 months' rate / yearly rate\n(state as a whole = {state_swing:.1f})")
frame(ax)
ax.set_title(f"Seasonal swing on {MI[pr].sum():,.0f} profiled miles (gray: too few carcasses)")

ax = fig.add_subplot(gs[0, 2])
ax.plot(list(ks), ari, marker="o", color="k")
ax.axvline(3, color="tab:red", lw=0.8, ls="--")
ax.set_xlabel("Number of clusters k"); ax.set_ylabel("Agreement, even vs odd years (ARI)")
ax.set_ylim(0, 1); ax.set_title("k = 3 is the most repeatable")

for j in range(3):
    ax = fig.add_subplot(gs[1, j])
    ax.fill_between(x, *bands[j], color=REG_COLORS[j], alpha=0.25, lw=0)
    ax.plot(x, centers[j], color=REG_COLORS[j], lw=2.2, label="cluster center")
    ax.plot(x, state_rel, color="k", lw=0.8, ls="--", label="statewide")
    ax.axhline(1, color="k", lw=0.5, ls=":")
    ax.set_xticks(x, [m[0] for m in months]); ax.set_ylim(0, 3.2)
    ax.set_title(f"{S.REGIME_NAMES[j]}: {MI[lab == j].sum():,.0f} mi", color=REG_COLORS[j])
    if j == 0:
        ax.set_ylabel("Rate / stretch's yearly rate"); ax.legend(frameon=False, fontsize=8, loc="upper center")
fig.savefig(FIG / "view_06_swing_clusters.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ##### View 6 Critique
# All the pieces are here, but they're on separate panels, and the reader has to connect the swing map to the profiles on their own. The map also draws every profiled stretch, including the ones the permutation test can't tell from the state, so noise and signal look the same. Also, every carcass is pooled, even though mule deer and whitetails live on different calendars. Next, I split by species.

# %% [markdown]
# ##### View 7: Two species, two calendars
# MDT records mule deer or whitetail for every carcass, so I split the kernel sums by species. The left map shows the mule deer share of nearby carcasses (27% statewide), and the right panels show each species' statewide year and the species mix in each View 6 pattern.

# %%
Dm, Dw = SW["D_mule"], SW["D_white"]
mule_state = Dm.sum() / D.sum()
share = Dm.sum(1) / D.sum(1)
enough = D.sum(1) >= 10


def top1_species(Dx):  # top 1% of a species' whole-year rate
    r = Dx.sum(1) / T.sum(1); ok = T.sum(1) >= B.MIN_MVMT
    return ok & (r >= np.percentile(r[ok & (r > 0)], 99))


tm, tw = top1_species(Dm), top1_species(Dw)
jac = MI[tm & tw].sum() / MI[tm | tw].sum()
species_rel = {sp: S.rates(Dx.sum(0, keepdims=True), T.sum(0, keepdims=True))[0] for sp, Dx in (("mule", Dm), ("whitetail", Dw))}
mix = [Dm[st.sig & (lab == j)].sum() / D[st.sig & (lab == j)].sum() for j in range(3)]
print(f"mule share statewide {mule_state:.0%}; by pattern:", dict(zip(S.REGIME_NAMES, np.round(mix, 2))),
      f"top-1% miles: mule {MI[tm].sum():.0f}, whitetail {MI[tw].sum():.0f}, shared {MI[tm & tw].sum():.0f}")

# %%
fig = plt.figure(figsize=(15, 8.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.35, wspace=0.28)
ax = fig.add_subplot(gs[:, :2])
lix[~enough].plot(ax=ax, color="0.88", lw=0.45)
norm = TwoSlopeNorm(vmin=0, vcenter=mule_state, vmax=1)
lines(ax, lix[enough], share[enough], cmap="PRGn_r", lw=0.9, order=np.abs(share[enough] - mule_state))
fig.colorbar(plt.cm.ScalarMappable(cmap="PRGn_r", norm=norm), ax=ax, shrink=0.55, ticks=[0, mule_state, 0.5, 1],
             format=lambda v, _: f"{v:.0%}", label="Mule deer share of carcasses\n(center = statewide %.0f%%)" % (mule_state * 100))
frame(ax)
ax.set_title(f"Where each species is picked up. Top-1% rate miles shared by both species: {jac:.0%}")

ax = fig.add_subplot(gs[0, 2])
for sp, n in (("mule", "mule deer"), ("whitetail", "white-tailed deer")):
    ax.plot(x, species_rel[sp], color=SP_COLORS[sp], lw=2, label=n)
ax.axhline(1, color="k", lw=0.5, ls=":")
ax.set_xticks(x, [m[0] for m in months]); ax.set_ylim(0, 2.2)
ax.set_ylabel("Rate / yearly average"); ax.legend(frameon=False, fontsize=8.5, loc="upper center")
ax.set_title("Mule deer peak harder in fall,\nwhitetails stay high into winter", fontsize=10)

ax = fig.add_subplot(gs[1, 2])
ax.barh(range(3), np.array(mix) * 100, color=REG_COLORS)
ax.axvline(mule_state * 100, color="k", lw=0.8, ls="--")
ax.text(mule_state * 100 + 1, 2.45, "statewide", fontsize=8)
ax.set_yticks(range(3), S.REGIME_NAMES); ax.invert_yaxis()
ax.set_xlabel("Mule deer share of carcasses (%)"); ax.set_xlim(0, 60)
ax.set_title("November spikes lean mule deer,\nwinter-heavy stretches lean whitetail", fontsize=10)
fig.savefig(FIG / "view_07_species.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ##### View 7 Critique
# This answers the species question pretty clearly- the two species' worst stretches share about 1 mile out of roughly 80 each, and the November spike is the one pattern that leans mule deer. However, it's now a fourth separate map, still drawing non-significant stretches, with nothing zoomed in. Next, one final map of just the significant stretches by pattern.

# %% [markdown]
# ## Where seasonal measures fit
#
# ##### View 8: FINAL
# Only stretches whose swing beats the statewide pattern are colored, by their k-means pattern, with wider lines for bigger swings. The bottom panels show each pattern's center fit on even years (solid) and odd years (dashed)- if the patterns were noise, those two wouldn't agree. The zoom box goes wherever the significant miles are densest.

# %%
sig = st.sig.to_numpy()
# zoom on the 150 x 110 km box holding the most significant miles
cx, cy = mid[sig, 0], mid[sig, 1]
Hd, xe, ye = np.histogram2d(cx, cy, bins=[np.arange(cx.min(), cx.max() + 50e3, 25e3),
                                          np.arange(cy.min(), cy.max() + 50e3, 25e3)], weights=MI[sig])
i, k = np.unravel_index(uniform_filter(Hd, (6, 4), mode="constant").argmax(), Hd.shape)
zx, zy = xe[i] + 12.5e3, ye[k] + 12.5e3
zb = (zx - 75e3, zy - 55e3, zx + 75e3, zy + 55e3)
pattern = [sig & (lab == j) for j in range(3)]
heldout = [{h: S.rates(SW[f"D_{h}"][m].sum(0, keepdims=True), T[m].sum(0, keepdims=True))[0] for h in ("even", "odd")}
           for m in pattern]
summary = pd.DataFrame({"regime": np.where(lab >= 0, np.array(S.REGIME_NAMES)[lab], "none"), "sig": sig, "mi": MI,
                        "system": lix.system, "swing": st.swing})
print(summary[summary.sig].groupby("regime").agg(miles=("mi", "sum"), median_swing=("swing", "median")).round(1))
print(pd.crosstab(summary[summary.sig].regime, summary[summary.sig].system, values=summary[summary.sig].mi,
                  aggfunc="sum", normalize="index").round(2))

# %%
fig = plt.figure(figsize=(15, 11))
gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 0.75], hspace=0.16, wspace=0.22)
ax = fig.add_subplot(gs[0, :2])
lix.plot(ax=ax, color="0.87", lw=0.45)
for j, m in enumerate(pattern):
    lix[m].plot(ax=ax, color=REG_COLORS[j], lw=0.6 + 0.6 * np.clip(st.swing[m] - 1, 0, 3))
frame(ax)
ax.add_patch(Rectangle(zb[:2], zb[2] - zb[0], zb[3] - zb[1], fill=False, ec="k", lw=1))
ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(REG_COLORS, FINAL_NAMES)]
          + [Patch(color="0.87", label="not seasonal beyond the state,\nor too few carcasses")],
          frameon=False, fontsize=8.5, title="Seasonal pattern (wider line = bigger swing)", title_fontsize=8.5, **BELOW)
ax.set_title(f"{MI[sig].sum():,.0f} miles of state highway where deer risk swings more than the statewide year")

ax = fig.add_subplot(gs[0, 2])
lix.cx[zb[0]:zb[2], zb[1]:zb[3]].plot(ax=ax, color="0.85", lw=0.6)
for j, m in enumerate(pattern):
    lix[m].cx[zb[0]:zb[2], zb[1]:zb[3]].plot(ax=ax, color=REG_COLORS[j], lw=1 + 0.9 * np.clip(st.swing[m] - 1, 0, 3))
frame(ax, zb, scale_km=25)
ax.set_title("Zoom (box on main map)")

for j, m in enumerate(pattern):
    ax = fig.add_subplot(gs[1, j])
    for h, ls in (("even", "-"), ("odd", "--")):
        ax.plot(x, heldout[j][h], color=REG_COLORS[j], lw=2, ls=ls, label=f"{h} years")
    ax.plot(x, state_rel, color="k", lw=0.8, ls=":", label="statewide")
    ax.axhline(1, color="k", lw=0.4)
    ax.set_xticks(x, [mm[0] for mm in months]); ax.set_ylim(0, 3.2)
    ax.set_title(f"{FINAL_NAMES[j]}: {MI[m].sum():,.0f} mi, swing {st.swing[m].median():.1f}$\\times$, "
                 f"{Dm[m].sum() / D[m].sum():.0%} mule", color=REG_COLORS[j], fontsize=10)
    if j == 0:
        ax.set_ylabel("Rate / yearly rate"); ax.legend(frameon=False, fontsize=8, loc="upper center")
fig.text(0.5, 0.06, f"Held-out check: k-means fit separately on even and odd years agrees at ARI = {ari[1]:.2f}. "
         "Data: MDT carcass pickups 2016-2025 without 2017; MDT AADT and monthly factors; EarthEnv TRI.",
         ha="center", fontsize=8.5, color="0.3")
fig.savefig(FIG / "view_08_final.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ---
#
# ## Checks
# Views 1 to 8 are built from carcasses and traffic and nothing else, so the obvious question is whether any of it holds up against data it wasn't built from. Each check below is a script in `audit/` that saves its numbers to `data/audit/`, using 1-mile stretches like the public map and leaving out 2017.
#
# ##### Check 1: Later years
# I rebuilt the maps from 2016-2021 alone and scored them on 2022-2025. The worst 1% of miles from 2016-2021 hold 16.6% of 2022-2025's deer, against 21.4% if the later years got to pick their own, so moving to unseen years costs very little. The seasonal patterns replicate well above chance too, though the "stronger statewide shape" one is the shakiest. [Methods, Figures 1, 2 and 6](https://benoliver.dev/deer/methods/#fig1)

# %%
J = lambda name: json.loads((AUDIT / f"{name}.json").read_text())
bt, tc, ee, rp, pt = (J(n) for n in ("backtest_web", "timing_check", "exposure_error", "recording_probe", "population_test"))
cap = bt["capture_curve"]
held = MF.stability_rows()
reps = {k: bt["patterns"][k] for k in S.REGIME_NAMES}
print(f"top 1% of miles hold {cap['picked_2016_2021'][2]:.1%} of 2022-2025 deer (oracle {cap['best_possible'][2]:.1%}); "
      f"risk map {bt['rate_map']['holdout_rate_lift']:.1f}x the state (oracle {bt['rate_map']['oracle_rate_lift']:.1f}x)")
print("worst-1% stretches (both periods, one + top 10%, rest):", held)
print({k: (round(v["own_group_both_periods"], 2), round(v["chance_baseline"], 2)) for k, v in reps.items()})

# %%
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.2, 1, 1], "wspace": 0.45})
ax = axs[0]
xm = np.array(cap["share_of_miles"]) * 100
ax.plot(xm, np.array(cap["best_possible"]) * 100, color="0.5", ls="--", label="oracle: 2022-2025 picks its own")
ax.plot(xm, np.array(cap["picked_2016_2021"]) * 100, color="k", marker="o", ms=4, label="map from 2016-2021")
ax.plot(xm, xm, color="0.5", ls=":", label="random miles")
ax.axvline(1, color="0.8", lw=0.8)
ax.set_xlabel("Share of highway miles flagged (%)"); ax.set_ylabel("Share of 2022-2025 deer (%)")
ax.legend(frameon=False, fontsize=8.5); ax.set_title("Most-deer map, scored on later years")

ax = axs[1]
seg = [("worst 1% in both periods", HOT), ("worst 1% in one, worst 10% in the other", TIER_COLORS["4. Very High"]),
       ("worst 10% in both", TIER_COLORS["3. High"])]
for i, (name, *v) in enumerate(held):
    left = 0
    for val, (lab_, col) in zip(v, seg):
        ax.barh(i, val, left=left, color=col, height=0.55, label=lab_ if i == 0 else None)
        left += val
ax.set_yticks([0, 1], [r[0] for r in held]); ax.invert_yaxis()
ax.set_xlabel("Worst-1% stretches on the full map")
ax.legend(frameon=False, fontsize=8, **BELOW | {"ncol": 1, "bbox_to_anchor": (0.5, -0.2)})
ax.set_title("Every worst-1% stretch stays in the\nworst 10% in both periods", fontsize=10)

ax = axs[2]
yy = np.arange(3)
ax.barh(yy - 0.2, [reps[k]["own_group_both_periods"] * 100 for k in S.REGIME_NAMES], 0.4, color=REG_COLORS,
        label="stretches in the pattern")
ax.barh(yy + 0.2, [reps[k]["chance_baseline"] * 100 for k in S.REGIME_NAMES], 0.4, color="0.75",
        label="stretches with no pattern (chance)")
ax.set_yticks(yy, [n.replace(", ", ",\n") for n in FINAL_NAMES]); ax.invert_yaxis()
ax.set_xlabel("Miles placed in the same pattern by\n2016-2021 and by 2022-2025 alone (%)")
ax.legend(frameon=False, fontsize=8, **BELOW | {"ncol": 1, "bbox_to_anchor": (0.5, -0.3)})
ax.set_title("The seasonal patterns replicate", fontsize=10)
fig.savefig(FIG / "check_1_later_years.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ##### Check 2: Timing in crash reports and in the deer
# A carcass date is a pickup date, and 99.3% of pickups are on weekdays, so I wanted to make sure November wasn't just a work schedule. Police crash reports peak in November too, and so does the share of bucks among the deer picked up, which no recording schedule could fake. However, the two records disagree in late winter, and my best guess is that's deer buried in snow and collected at the melt. [Methods, Figure 4](https://benoliver.dev/deer/methods/#fig4)

# %%
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"wspace": 0.3})
ax = axs[0]
ax.plot(x, tc["carcass_index"], color="tab:red", marker="o", ms=4, label="deer picked up")
ax.plot(x, tc["crash_index"], color="k", marker="o", ms=4, label="police crash reports (any animal)")
ax.axhline(1, color="k", lw=0.5, ls=":")
ax.set_xticks(x, months); ax.set_ylim(0, 2.3); ax.set_ylabel("Rate per mile driven / yearly average")
ax.legend(frameon=False, fontsize=8.5, loc="upper center"); ax.set_title("Two records, one November")
ax = axs[1]
for sp, n in (("whitetail", "white-tailed deer"), ("mule", "mule deer")):
    ax.plot(x, np.array(rp["rut_buck_share_by_month"][sp]) * 100, color=SP_COLORS[sp], marker="o", ms=4, label=n)
ax.set_xticks(x, months); ax.set_ylim(0, 50); ax.set_ylabel("Bucks, % of adult deer picked up")
ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.set_title("Buck share: June dispersal, November rut")
fig.savefig(FIG / "check_2_timing.png", bbox_inches="tight"); plt.show()
print("deer picked up per crash report by month:", dict(zip(months, tc["carcass_per_crash_by_month"])))

# %% [markdown]
# ##### Check 3: Traffic-count error
# Most traffic numbers come from 48-hour counts every few years, with estimates in between. I measured how wrong those can be from MDT's own counted/estimated flags and redrew the risk map 200 times with errors that size. 90-97% of the worst-1% miles stay put. [Methods, Figure 3](https://benoliver.dev/deer/methods/#fig3)

# %%
drift = ee["drift_sd_log_by_years_to_count"]
fig, axs = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.35})
ax = axs[0]
ax.plot([int(k) for k in drift], [v["sd"] * 100 for v in drift.values()], color="k", marker="o", label="estimate drift")
ax.axhline(ee["short_term_count_sd_log"] * 100, color="tab:red", label="48-hour count error")
ax.set_ylim(0, 28); ax.set_xlabel("Years from the nearest real count"); ax.set_ylabel("Error, % (sd of log)")
ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.set_title("How wrong a traffic number can be")
ax = axs[1]
for i, (m, n) in enumerate((("shared", "errors shared\nacross years"), ("independent", "errors independent\nby year"))):
    lo, md, hi = np.array(ee[m]["top1_rate_miles_kept"]) * 100
    ax.errorbar(md, i, xerr=[[md - lo], [hi - md]], fmt="o", color="k", ms=6, capsize=3)
    ax.text(hi + 0.7, i, f"{md:.0f}%", va="center", fontsize=9)
ax.set_yticks([0, 1], ["errors shared\nacross years", "errors independent\nby year"]); ax.set_ylim(-0.6, 1.6); ax.set_xlim(80, 102)
ax.set_xlabel("Worst-1% miles still in the worst 1%\n(median, 5th-95th percentile of 200 redraws)")
ax.set_title("The risk map barely moves", fontsize=10)
fig.savefig(FIG / "check_3_traffic_error.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ##### Check 4: Recording practice
# How carefully crews record deer varies by place, and the carcass data can't show that on its own. Police crash reports can: deer picked up per crash report should stay steady in a maintenance section unless recording changes. 13 of 82 sections break, and Great Falls looks under-recorded while Billings is genuinely quiet. [Methods, Figures 9 and 10](https://benoliver.dev/deer/methods/#fig9)

# %%
town_rows, sd_town, sk_town = MF.town_rates()
brk = MF.break_table(sep=" / ")
print(f"statewide {sd_town / sk_town:.2f} deer per crash report;",
      {n: (round(ck / sk_town, 2), round(cd / ck, 2)) for n, cd, ck in town_rows}, "(crash rate vs state, deer per crash)")
print(f"{len(brk)} of {rp['sections_tested']} sections break")

# %%
fig, axs = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.45})
ax = axs[0]
xx = np.array([0, 0.5])
ax.plot(xx, xx * sd_town / sk_town, color="0.5", ls="--", lw=1, label=f"statewide {sd_town / sk_town:.2f} deer per crash report")
for n, cd, ck in town_rows:
    ax.scatter(ck, cd, s=40, c="k", zorder=3)
    ax.annotate(n, (ck, cd), xytext=(-6 if n == "Missoula" else 6, -3), textcoords="offset points", fontsize=8.5,
                ha="right" if n == "Missoula" else "left")
ax.scatter(sk_town, sd_town, s=50, c="tab:red", marker="s", zorder=3, label="statewide")
ax.set_xlim(0, 0.5); ax.set_ylim(0, 1.15)
ax.set_xlabel("Police-reported animal crashes per MVMT"); ax.set_ylabel("Deer picked up per MVMT")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.set_title("Above the line: more deer recorded per crash than the state", fontsize=10)
ax = axs[1]
for i, r in enumerate(brk.itertuples()):
    ax.plot([r.before, r.after], [i, i], color="0.85", lw=3, zorder=1)
    ax.scatter(r.before, i, s=30, c="0.55", zorder=2)
    ax.scatter(r.after, i, s=40, c="#2166ac" if r.after > r.before else "tab:red", zorder=3)
ax.axvline(sd_town / sk_town, color="0.5", ls="--", lw=1)
ax.set_xscale("log"); ax.set_xlim(0.003, 20); ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"]); ax.minorticks_off()
ax.set_yticks(range(len(brk)), brk.name, fontsize=8)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
                   (("0.55", "before the break"), ("#2166ac", "after a rise"), ("tab:red", "after a fall"))],
          frameon=False, fontsize=8.5, **BELOW | {"bbox_to_anchor": (0.5, -0.12)})
ax.set_xlabel("Deer picked up per crash report")
ax.set_title(f"{len(brk)} maintenance sections where recording changed (section / county / year)", fontsize=10)
fig.savefig(FIG / "check_4_recording.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## What sets the risk?
#
# ##### Extension A: People or deer?
# The other question I got a lot was whether this is about where people live or where deer live. I compared census population and FWP harvest as predictors with NB2 models, holding out one MDT district at a time. Alone, each is weak. Together they beat either, deer carries about twice what people do, and splitting deer by species is the biggest gain of all. [Methods, Figure 8](https://benoliver.dev/deer/methods/#fig8)

# %%
b = pt["binned_rural"]
gain = lambda d, k: d[k]["gain_vs_baseline_per_100_units"]
cv_all, cv_sp = pt["interaction_rural"]["cv"], pt["carcasses"]["rural"]
gains = {"people": gain(cv_all, "+ people"), "deer": gain(cv_all, "+ deer"), "people + deer": gain(cv_all, "+ people + deer"),
         "deer by species": gain(cv_sp, "+ deer"), "people + deer\nby species": gain(cv_sp, "+ people + deer")}
print(f"Spearman with the rural rate: people {pt['interaction_rural']['spearman_rate_vs_people']:.2f}, "
      f"deer {pt['interaction_rural']['spearman_rate_vs_deer']:.2f}; gains:", {k: round(v, 1) for k, v in gains.items()})

# %%
fig, axs = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.3], "wspace": 0.35})
for ax, key, xl, col in ((axs[0], "people_per_mi2", "People per sq mi within 5 km", "0.3"),
                         (axs[1], "deer_harvest_per_mi2", "Deer harvest per sq mi of district", SP_COLORS["whitetail"])):
    v = np.array(b[key]["median_value"])
    ax.plot(np.arange(10), b[key]["deer_per_mvmt"], color=col, marker="o", ms=4)
    ax.set_xticks([0, 4, 9], [f"{v[0]:.1f}", f"{v[4]:.1f}", f"{v[9]:.0f}" if v[9] > 10 else f"{v[9]:.1f}"])
    ax.set_xlabel(xl + "\n(median of each tenth of rural miles)"); ax.set_ylim(0, 1.35)
axs[0].set_ylabel("Carcasses per MVMT"); axs[0].set_title("People: weak alone", fontsize=10)
axs[1].set_title("Deer: weak alone", fontsize=10)
ax = axs[2]
ax.barh(list(gains), list(gains.values()), color=["0.3", SP_COLORS["whitetail"], "#2166ac", SP_COLORS["whitetail"], "#2166ac"],
        height=0.6)
for i, v in enumerate(gains.values()):
    ax.text(v + 0.1, i, f"{v:.1f}", va="center", fontsize=9)
ax.invert_yaxis(); ax.set_xlim(0, 6.5)
ax.set_xlabel("Held-out log likelihood gain over\ntraffic and road alone, per 100 units")
ax.set_title("Together better, deer about twice people,\nspecies split the biggest gain", fontsize=10)
fig.savefig(FIG / "ext_a_people_deer.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ##### Extension B: Speed limits, hunting rules and winter range
# Someone at the markers-bill meeting suggested (I can't remember who) that deer pile up where they can't be hunted. To test it, I compared each zone with roads of the same type, traffic and speed limit. Roads signed 45 mph or less run at about a quarter of the rate of 65-70 mph roads, towns and weapons-restricted areas at about half, and areas closed to hunting can't be told apart from anywhere else. Speeding stops don't line up with the deer at all. [Methods, Figure 7 and hunting rules](https://benoliver.dev/deer/methods/#hunting)

# %%
zf = cached("zone_flags", lambda: H.flags(lix))
sp, sp_filled = H.speed_limits(lix)
deer_c, mv_c = master.deer.to_numpy(float), master.mvmt.to_numpy()
rr = cached("rate_ratios_speed", lambda: H.rate_ratios(lix, deer_c, mv_c, zf, n_boot=300, speed=sp))
sp_eff = H.speed_effect(lix, deer_c, mv_c, sp)
stops, stop_info = cached("speeding_stops", lambda: H.speeding_stops(lix, mid))
stop_rate = (S.kernel_matrix(mid, lix.sigma_m.to_numpy()) @ stops) / master.mvmt_k.to_numpy()
stop_eff = H.stop_effect(lix, deer_c, mv_c, stop_rate, sp, drawn)
print(f"speed limit matched on {MI[~sp_filled].sum() / MI.sum():.0%} of miles; {stop_info}")
print(rr.round(2).to_string(index=False), sp_eff.round(2), stop_eff.round(2), sep="\n")
print("Spearman, drawn lixels: carcass vs stop kernel counts",
      round(spearmanr(master.deer_k[drawn], (stop_rate * master.mvmt_k.to_numpy())[drawn]).statistic, 2),
      "| rates", round(spearmanr(master.rate[drawn], stop_rate[drawn]).statistic, 2))
print("median stop rate, top-1% vs all drawn:", np.median(stop_rate[top1]).round(2), np.median(stop_rate[drawn]).round(2))

# %%
ZONE_NAMES = {"closed": "Closed to hunting", "weapons_restricted": "Weapons restricted", "city_limits": "City limits",
              "mule_winter_range": "Mule deer winter range", "whitetail_winter_range": "Whitetail winter range"}
zones = rr[rr.zone.isin(ZONE_NAMES)].set_index("zone").loc[list(ZONE_NAMES)]
rows = pd.concat([
    pd.DataFrame({"label": [f"{ZONE_NAMES[z]} ({m:,.0f} mi)" for z, m in zones.miles.items()],
                  "ratio": zones.mh_ratio.to_numpy(), "lo": zones.lo.to_numpy(), "hi": zones.hi.to_numpy(), "group": "zone"}),
    pd.DataFrame({"label": [f"{b_.replace(' or less', '')} mph{' or less' if 'less' in b_ else ''} ({m:,.0f} mi)" for b_, m in sp_eff.miles.items()], "ratio": sp_eff.ratio.to_numpy(),
                  "lo": sp_eff.lo.to_numpy(), "hi": sp_eff.hi.to_numpy(), "group": "speed limit (ref 65-70)"}),
    pd.DataFrame({"label": [f"stops: {q}" for q in stop_eff.index], "ratio": stop_eff.ratio.to_numpy(),
                  "lo": stop_eff.lo.to_numpy(), "hi": stop_eff.hi.to_numpy(), "group": "speeding stops (ref fewest)"}),
], ignore_index=True)
rows = rows[rows.lo < rows.hi]  # reference rows are 1 by definition
GROUP_COLORS = {"zone": "k", "speed limit (ref 65-70)": "#2166ac", "speeding stops (ref fewest)": "#e08214"}

fig, ax = plt.subplots(figsize=(9, 5.4))
yy = np.arange(len(rows))[::-1]
for g_, c in GROUP_COLORS.items():
    m = (rows.group == g_).to_numpy()
    r = rows[m]
    ax.errorbar(r.ratio, yy[m], xerr=[r.ratio - r.lo, r.hi - r.ratio], fmt="o", color=c, ms=5, capsize=2, label=g_)
ax.axvline(1, color="k", lw=0.6, ls=":"); ax.set_xscale("log")
ax.set_xticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"]); ax.minorticks_off()
ax.set_yticks(yy, rows.label, fontsize=9)
ax.set_xlabel("Carcass rate ratio per mile driven, with 95% interval\n(same road type and traffic; zones also same speed band)")
ax.legend(frameon=False, fontsize=8.5, **OUT_RIGHT)
ax.set_title("Slow roads and towns run cold; whitetail winter range runs hot;\nhunting closures and speeding stops show nothing")
fig.savefig(FIG / "ext_b_speed_zones.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ---
#
# ##### What it says about the hypothesis
# I think the hypothesis holds. 41% of the profiled stretches (670 miles) swing harder than the state, and they fall into three patterns that agree at ARI 0.70 between even and odd years and replicate across 2016-2021 and 2022-2025. The weakest one is winter-heavy- pickups probably overstate late winter (Check 2), and the recording breaks cluster in those stretches (Check 4). If I had more time, I think a random-sample carcass survey would be the best next step, since it would measure recording directly instead of inferring it from a second record.
#
# ### Discussion
# The full discussion, with the limits, is on the [methods page](https://benoliver.dev/deer/methods/#discussion).
#
# ### Revision history
# - 2026-12-06: Rewrote the notebook and the methods page in my own voice, and put back a little more text in the notebook.
# - 2026-12-06: Merged with the public map's methods page; checks and extensions moved in after FINAL; notebook text trimmed to point at the two pages.
# - 2026-12-06: People-or-deer test; recording probe against crash reports; methods page published.
# - 2026-12-04: Backtest on 2022-2025, timing against crash reports, traffic-count error; speed limits and speeding stops.
# - 2026-12-03: FWP layers; species split (View 7) and FINAL.
# - 2026-12-03: Started from the Project 1 map (Views 1 to 6).
#
# ### Generative AI Log
# [TO WRITE]


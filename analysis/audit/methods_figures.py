"""Figures for benoliver.dev/deer/methods, drawn from the audit's saved results.

Each figure is written twice, for the page's light and dark themes:
web/methods/fig/<name>-light.svg and -dark.svg. Palette: three categorical slots
(blue, orange, aqua), validated against both page surfaces; every series is direct-labelled.

    uv run --no-sync python -B audit/methods_figures.py      # ~10 s, after the audit scripts
"""
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
A = ROOT / "data" / "audit"
OUT = ROOT / "web" / "methods" / "fig"
J = lambda name: json.loads((A / f"{name}.json").read_text())
MONTHS = list("JFMAMJJASOND")

THEMES = {
    "light": {"bg": "#fffdf7", "ink": "#17231f", "muted": "#4c5551", "grid": "#e6dfcc",
              "s1": "#257de0", "s2": "#f47230", "s3": "#00b894", "ref": "#9a9a94"},
    "dark": {"bg": "#161c1a", "ink": "#efe8d4", "muted": "#b3ae9e", "grid": "#2a3430",
             "s1": "#338ced", "s2": "#e76624", "s3": "#00a888", "ref": "#6d736f"},
}


def style(t):
    plt.rcParams.update({
        "figure.facecolor": t["bg"], "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"],
        "text.color": t["ink"], "axes.labelcolor": t["muted"], "xtick.color": t["muted"], "ytick.color": t["muted"],
        "axes.edgecolor": t["grid"], "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlecolor": t["ink"], "lines.linewidth": 2,
        "svg.fonttype": "path"})


def label(ax, x, y, text, color, t, **kw):
    """Direct label in text ink, with a small colored key mark beside it."""
    ax.annotate(text, (x, y), color=t["ink"], fontsize=9.5, va="center", **kw)


def save(fig, name, theme):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}-{theme}.svg", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ---------------------------------------------------------------- figures

def capture(t):
    b = J("backtest_web")
    c = b["capture_curve"]
    x = np.array(c["share_of_miles"]) * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.3), gridspec_kw={"width_ratios": [1.6, 1]})
    a1.plot(x, np.array(c["best_possible"]) * 100, color=t["ref"], ls="--", lw=1.6)
    a1.plot(x, np.array(c["picked_2016_2021"]) * 100, color=t["s1"], marker="o", ms=4)
    a1.plot(x, x, color=t["ref"], lw=1, ls=":")
    label(a1, x[-1] + 0.2, c["picked_2016_2021"][-1] * 100, "Map from\n2016–2021", t["s1"], t)
    label(a1, x[-1] + 0.2, c["best_possible"][-1] * 100 + 3, "Best possible", t["ref"], t)
    label(a1, x[-1] + 0.2, x[-1], "Random", t["ref"], t)
    a1.axvline(1, color=t["grid"], lw=1)
    a1.set_xlim(0, 13.5); a1.set_ylim(0, 72)
    a1.set_xlabel("Share of highway miles flagged (%)"); a1.set_ylabel("Share of 2022–2025 deer (%)")
    a1.set_title("Most-deer map, scored on later years")
    r = b["rate_map"]
    vals = [1, r["holdout_rate_lift"], r["oracle_rate_lift"]]
    names = ["Statewide", "Map from 2016–2021", "Best possible"]
    a2.barh(names, vals, color=[t["ref"], t["s1"], t["ref"]], height=0.55)
    for i, v in enumerate(vals):
        a2.text(v + 0.5, i, f"{v:.0f}×", va="center", color=t["ink"], fontsize=9.5)
    a2.invert_yaxis(); a2.set_xlim(0, 29); a2.grid(axis="y", visible=False)
    a2.set_xlabel("2022–2025 deer per vehicle mile, worst 1%")
    a2.set_title("Risk-per-trip map")
    fig.tight_layout()
    return fig


def stability_rows():
    """Each map's worst-1% stretches: (name, worst 1% in both periods, in one and top 10% in other, the rest)."""
    h = pd.read_pickle(A / "stretch_halves.pkl")
    rows = []
    for key, name in (("cc", "Most deer"), ("rc", "Risk per trip")):
        top = h[f"full_{key}"] == 5
        a, b = h[f"train_{key}"][top], h[f"test_{key}"][top]
        both1 = ((a == 5) & (b == 5)).sum()
        one = (((a == 5) ^ (b == 5)) & (a >= 4) & (b >= 4)).sum()
        rows.append((name, both1, one, top.sum() - both1 - one))
    return rows


def stability(t):
    rows = stability_rows()
    fig, ax = plt.subplots(figsize=(8.4, 1.9))
    seg = [("Worst 1% in both periods", t["s1"]), ("Worst 1% in one, worst 10% in the other", t["s3"]),
           ("Worst 10% in both, worst 1% in neither", t["ref"])]
    for i, (name, *v) in enumerate(rows):
        left = 0
        tot = sum(v)
        for j, (val, (lab, col)) in enumerate(zip(v, seg)):
            ax.barh(i, val / tot * 100, left=left, color=col, height=0.55, edgecolor=t["bg"], linewidth=2)
            if val / tot > 0.04:
                ax.text(left + val / tot * 50, i, f"{val}", ha="center", va="center", color="#ffffff", fontsize=9.5,
                        fontweight="bold")
            left += val / tot * 100
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("Share of each map's worst-1% stretches (%)"); ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in seg]
    ax.legend(handles, [s for s, _ in seg], ncols=3, loc="upper left", bbox_to_anchor=(0, 1.42), frameon=False,
              fontsize=9, labelcolor=t["ink"])
    return fig


def exposure(t):
    e = J("exposure_error")
    k = sorted(int(x) for x in e["drift_sd_log_by_years_to_count"])
    sd = [e["drift_sd_log_by_years_to_count"][str(x)]["sd"] * 100 for x in k]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})
    a1.plot(k, sd, color=t["s1"], marker="o", ms=5)
    a1.axhline(e["short_term_count_sd_log"] * 100, color=t["s2"], lw=2)
    label(a1, 6.15, sd[-1], "Estimate drift", t["s1"], t)
    label(a1, 6.15, e["short_term_count_sd_log"] * 100, "48-hour count\nerror", t["s2"], t)
    a1.set_xlim(0.7, 7.9); a1.set_ylim(0, 28)
    a1.set_xlabel("Years from the nearest real count"); a1.set_ylabel("Error, % (log sd)")
    a1.set_title("How wrong a traffic count can be")
    names = ["Errors shared\nacross years", "Errors independent\nby year"]
    for i, m in enumerate(("shared", "independent")):
        lo, mid, hi = (np.array(e[m]["top1_rate_miles_kept"]) * 100)
        a2.plot([lo, hi], [i, i], color=t["s1"], lw=6, solid_capstyle="round", alpha=0.45)
        a2.plot(mid, i, "o", color=t["s1"], ms=9, mec=t["bg"], mew=2)
        a2.text(hi + 1, i, f"{mid:.0f}%", va="center", color=t["ink"], fontsize=9.5)
    a2.set_yticks([0, 1], names); a2.set_ylim(-0.6, 1.6); a2.set_xlim(80, 102)
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("Worst-1% miles still worst 1%"); a2.set_title("After 200 redraws")
    fig.tight_layout()
    return fig


def timing(t):
    tc, rp = J("timing_check"), J("recording_probe")
    x = np.arange(12)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.1))
    a1.axhline(1, color=t["ref"], lw=1, ls="--")
    a1.plot(x, tc["carcass_index"], color=t["s1"], marker="o", ms=4)
    a1.plot(x, tc["crash_index"], color=t["s2"], marker="o", ms=4)
    label(a1, 11.3, tc["carcass_index"][11] + 0.08, "Deer picked up", t["s1"], t)
    label(a1, 11.3, tc["crash_index"][11] - 0.12, "Crash reports", t["s2"], t)
    a1.set_xticks(x, MONTHS); a1.set_xlim(-0.5, 15.8); a1.set_ylim(0.4, 2.15)
    a1.set_ylabel("Per vehicle mile, vs yearly average"); a1.set_title("Two records, one November")
    b = rp["rut_buck_share_by_month"]
    a2.plot(x, np.array(b["whitetail"]) * 100, color=t["s1"], marker="o", ms=4)
    a2.plot(x, np.array(b["mule"]) * 100, color=t["s3"], marker="o", ms=4)
    label(a2, 11.3, b["whitetail"][11] * 100 + 2.5, "Whitetail", t["s1"], t)
    label(a2, 11.3, b["mule"][11] * 100 - 2.5, "Mule deer", t["s3"], t)
    a2.set_xticks(x, MONTHS); a2.set_xlim(-0.5, 14.5); a2.set_ylim(10, 48)
    a2.set_ylabel("Bucks, % of adult deer"); a2.set_title("Buck share: June dispersal, November rut")
    fig.tight_layout()
    return fig


def patterns(t):
    p = J("backtest_web")["patterns"]
    groups = [("Winter-heavy", "Stays bad all winter"), ("November spike", "November spike"),
              ("Statewide shape", "Stronger fall peak")]
    fig, ax = plt.subplots(figsize=(8.4, 2.4))
    for i, (k, name) in enumerate(groups):
        own, base = p[k]["own_group_both_periods"] * 100, p[k]["chance_baseline"] * 100
        ax.barh(i - 0.17, own, height=0.32, color=t["s1"])
        ax.barh(i + 0.17, base, height=0.32, color=t["ref"])
        ax.text(own + 1, i - 0.17, f"{own:.0f}%", va="center", color=t["ink"], fontsize=9.5)
        ax.text(base + 1, i + 0.17, f"{base:.0f}%", va="center", color=t["ink"], fontsize=9.5)
    ax.set_yticks(range(3), [g[1] for g in groups]); ax.invert_yaxis(); ax.set_xlim(0, 80)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Miles placed back in the same group by 2016–2021 and by 2022–2025 alone (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (t["s1"], t["ref"])]
    ax.legend(handles, ["Stretches in the group", "Stretches with no pattern (chance)"], ncols=2, loc="upper left",
              bbox_to_anchor=(0, 1.22), frameon=False, fontsize=9, labelcolor=t["ink"])
    return fig


def _seasons():
    """k-means inputs for Figure 5's groups, cached: held-out ARI by k and the three cluster centers."""
    f = A / "seasons.json"
    if not f.exists():
        import sys
        sys.path.insert(0, str(ROOT))
        import seasonal_swing as S
        SW = S.load()
        lab, centers = S.regimes(SW, 3)
        D, T = SW["D"], SW["T"]
        f.write_text(json.dumps({
            "k": list(range(2, 8)), "ari": [float(a) for a in pd.read_pickle(ROOT / "data/nb_cache/holdout_ari.pkl")],
            "centers": centers.tolist(), "state": S.rates(D.sum(0, keepdims=True), T.sum(0, keepdims=True))[0].tolist()}))
    return json.loads(f.read_text())


def seasons(t):
    s = _seasons()
    x = np.arange(12)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.1), gridspec_kw={"width_ratios": [1, 1.7]})
    a1.plot(s["k"], s["ari"], color=t["s1"], marker="o", ms=5)
    a1.annotate(f"k = 3, ARI {s['ari'][1]:.2f}", (3, s["ari"][1]), xytext=(3.4, s["ari"][1] + 0.06),
                color=t["ink"], fontsize=9.5)
    a1.set_ylim(0, 0.85); a1.set_xticks(s["k"])
    a1.set_xlabel("Number of groups, k"); a1.set_ylabel("Even- vs odd-year agreement (ARI)")
    a1.set_title("Choosing k")
    a2.plot(x, s["state"], color=t["ref"], ls="--", lw=1.6)
    names = ("Stays bad all winter", "November spike", "Stronger fall peak")
    for c, col, name in zip(s["centers"], (t["s1"], t["s2"], t["s3"]), names):
        a2.plot(x, c, color=col, marker="o", ms=3.5)
    label(a2, 0.6, 2.32, names[0], None, t)
    label(a2, 0.0, 0.12, names[1], None, t)
    label(a2, 11.3, s["centers"][2][11], names[2], None, t)
    a2.annotate("Statewide", (6, s["state"][6]), xytext=(5.4, 1.55), color=t["ink"], fontsize=9.5,
                arrowprops={"arrowstyle": "-", "color": t["muted"], "lw": 0.8})
    a2.set_xticks(x, MONTHS); a2.set_xlim(-0.5, 15.6); a2.set_ylim(0, 2.5)
    a2.set_ylabel("Rate vs the stretch's yearly rate"); a2.set_title("The three group centers")
    fig.tight_layout()
    return fig


def speed(t):
    s = J("backtest_web")["speed_45_vs_65_70"]
    fig, ax = plt.subplots(figsize=(8.4, 1.8))
    for i, (k, name) in enumerate((("train", "2016–2021"), ("test", "2022–2025"))):
        r, lo, hi = s[k]
        ax.plot([lo, hi], [i, i], color=t["s1"], lw=6, solid_capstyle="round", alpha=0.45)
        ax.plot(r, i, "o", color=t["s1"], ms=9, mec=t["bg"], mew=2)
        ax.text(hi + 0.02, i, f"{r:.2f}×", va="center", color=t["ink"], fontsize=9.5)
    ax.axvline(1, color=t["ref"], ls="--", lw=1)
    ax.text(0.99, 1.45, "65–70 mph roads", ha="right", color=t["muted"], fontsize=9)
    ax.set_yticks([0, 1], ["2016–2021", "2022–2025"]); ax.set_ylim(-0.6, 1.7); ax.set_xlim(0, 1.05)
    ax.grid(axis="y", visible=False); ax.set_xlabel("Deer per vehicle mile on roads signed 45 mph or less (95% CI)")
    return fig


def people(t):
    pt = J("population_test")
    b = pt["binned_rural"]
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.0), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    for ax, key, xl, col in ((axs[0], "people_per_mi2", "People per sq mi within 5 km", t["s2"]),
                             (axs[1], "deer_harvest_per_mi2", "Deer harvest per sq mi", t["s1"])):
        x = np.array(b[key]["median_value"])
        ax.plot(np.arange(10), b[key]["deer_per_mvmt"], color=col, marker="o", ms=4)
        ax.set_xticks([0, 4, 9], [f"{x[0]:.1f}", f"{x[4]:.1f}", f"{x[9]:.0f}" if x[9] > 10 else f"{x[9]:.1f}"])
        ax.set_xlabel(xl + "\n(tenths of rural miles)"); ax.set_ylim(0, 1.35)
    axs[0].set_ylabel("Deer per million vehicle miles"); axs[0].set_title("People")
    axs[1].set_title("Deer"); axs[1].set_yticklabels([])
    cv = pt["carcasses"]["rural"]
    sp = pt["interaction_rural"]["cv"]
    g = lambda d, k: d[k]["gain_vs_baseline_per_100_units"]
    names = ["People", "Deer", "People + deer", "Deer by species", "People + deer\nby species"]
    vals = [g(sp, "+ people"), g(sp, "+ deer"), g(sp, "+ people + deer"), g(cv, "+ deer"), g(cv, "+ people + deer")]
    cols = [t["s2"], t["s1"], t["s3"], t["s1"], t["s3"]]
    axs[2].barh(names, vals, color=cols, height=0.6)
    for i, v in enumerate(vals):
        axs[2].text(v + 0.1, i, f"{v:.1f}", va="center", color=t["ink"], fontsize=9.5)
    axs[2].invert_yaxis(); axs[2].set_xlim(0, 6.9); axs[2].grid(axis="y", visible=False)
    axs[2].set_xlabel("Held-out gain over\ntraffic and road alone"); axs[2].set_title("Alone and together")
    fig.tight_layout()
    return fig


def town_rates():
    """Deer picked up and crash reports per MVMT within 25 km of six towns, and statewide."""
    o = pickle.load(open(A / "units_1mi.pkl", "rb"))
    u, d, c = o["units"].reset_index(drop=True), o["deer"], o["crashes"]
    d = d[d.unit >= 0]; c = c[c.unit >= 0]
    import geopandas as gpd
    pl = gpd.read_file(ROOT / "data" / "tl_2024_30_place.zip").to_crs(6514).set_index("NAME")
    yrs = [2016, 2018, 2019, 2020, 2021, 2022, 2023, 2024]
    mv = u[[f"mvmt_{y}" for y in yrs]].to_numpy().sum(1)
    pts = np.c_[u.x, u.y]
    rows = []
    for name in ("Billings", "Great Falls", "Missoula", "Bozeman", "Helena", "Kalispell"):
        g = pl.loc[name].geometry.centroid
        near = np.where(np.hypot(pts[:, 0] - g.x, pts[:, 1] - g.y) < 25000)[0]
        cd = d.Quantity[d.unit.isin(near) & d.year.isin(yrs)].sum()
        ck = (c.unit.isin(near) & c.year.isin(yrs)).sum()
        rows.append((name, cd / mv[near].sum(), ck / mv[near].sum()))
    sd = d.Quantity[d.year.isin(yrs)].sum() / mv.sum()
    sk = c.year.isin(yrs).sum() / mv.sum()
    return rows, sd, sk


def towns(t):
    rows, sd, sk = town_rates()
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    xx = np.linspace(0, 0.5, 2)
    ax.plot(xx, xx * sd / sk, color=t["ref"], ls="--", lw=1)
    ax.text(0.495, 0.495 * sd / sk - 0.04, f"Statewide ratio:\n{sd / sk:.2f} deer per crash", color=t["muted"], fontsize=9, va="top",
            ha="right")
    for name, cd, ck in rows:
        ax.plot(ck, cd, "o", color=t["s1"], ms=8, mec=t["bg"], mew=2)
        left = name == "Missoula"
        ax.annotate(name, (ck, cd), xytext=(-7 if left else 7, -3), textcoords="offset points", color=t["ink"],
                    fontsize=9.5, ha="right" if left else "left")
    ax.plot(sk, sd, "s", color=t["s2"], ms=8, mec=t["bg"], mew=2)
    ax.annotate("Statewide", (sk, sd), xytext=(7, -3), textcoords="offset points", color=t["ink"], fontsize=9.5)
    ax.set_xlim(0, 0.5); ax.set_ylim(0, 1.15)
    ax.set_xlabel("Police-reported animal crashes per million vehicle miles")
    ax.set_ylabel("Deer picked up per\nmillion vehicle miles")
    ax.set_title("Within 25 km of each town, 2016 and 2018–2024")
    return fig, rows, (sd, sk)


def state_ratio(yrs=(2016, 2018, 2019, 2020, 2021, 2022, 2023, 2024)):
    """Statewide deer picked up per police-reported animal crash, same years as Figure 9."""
    o = pickle.load(open(A / "units_1mi.pkl", "rb"))
    d, c = o["deer"], o["crashes"]
    return d.Quantity[(d.unit >= 0) & d.year.isin(yrs)].sum() / ((c.unit >= 0) & c.year.isin(yrs)).sum()


def break_table(sep=" · "):
    """Sections with a recording break, labelled section / main county / year, sorted by deer per crash after."""
    f = pd.DataFrame(J("recording_probe")["flagged"])
    u = pickle.load(open(A / "units_1mi.pkl", "rb"))["units"]
    county = u.groupby(u.maint_sect.astype(str)).county.agg(lambda s: s.value_counts().index[0].title())
    f["name"] = f.sect + sep + f.sect.map(county) + sep + f.break_year.astype(str)
    f = f.assign(before=f.carc_per_crash_before.clip(lower=0.004), after=f.after.clip(lower=0.004))
    return f.sort_values("after")


def breaks(t):
    f = break_table()
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for i, r in enumerate(f.itertuples()):
        ax.plot([r.before, r.after], [i, i], color=t["grid"], lw=3, zorder=1)
        ax.plot(r.before, i, "o", color=t["ref"], ms=7, zorder=2)
        ax.plot(r.after, i, "o", color=t["s1"] if r.after > r.before else t["s2"], ms=8, mec=t["bg"], mew=1.5, zorder=3)
    r = state_ratio()
    ax.axvline(r, color=t["ref"], ls="--", lw=1)
    ax.text(r * 1.05, len(f) - 0.6, f"Statewide {r:.2f}", color=t["muted"], fontsize=9)
    ax.set_xscale("log"); ax.set_xlim(0.003, 20)
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.set_yticks(range(len(f)), f.name, fontsize=9); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Deer picked up per crash report: grey before the break, blue after a rise, orange after a fall")
    ax.set_title(f"{len(f)} maintenance sections where recording changed")
    return fig


def salvage(t):
    s = pd.DataFrame(J("recording_probe")["salvage"]).sort_values("permits_per_100_carcasses")
    fig, ax = plt.subplots(figsize=(8.4, 2.6))
    ax.barh(s.county.str.title(), s.permits_per_100_carcasses, color=t["s1"], height=0.6)
    for i, v in enumerate(s.permits_per_100_carcasses):
        ax.text(v + 0.6, i, f"{v:.0f}", va="center", color=t["ink"], fontsize=9.5)
    ax.set_xlim(0, 55); ax.grid(axis="y", visible=False)
    ax.set_xlabel("FWP salvage permits (2013–14) per 100 deer picked up a year (2016–2025)")
    return fig


FIGS = {"capture": capture, "seasons": seasons, "stability": stability, "exposure": exposure, "timing": timing,
        "patterns": patterns, "speed": speed, "people": people, "breaks": breaks, "salvage": salvage}


def main():
    for theme, t in THEMES.items():
        style(t)
        for name, fn in FIGS.items():
            save(fn(t), name, theme)
        fig, rows, state = towns(t)
        save(fig, "towns", theme)
    print("towns (deer/MVMT, crashes/MVMT):", [(n, round(a, 3), round(b, 3)) for n, a, b in rows],
          "state", [round(x, 3) for x in state])
    print(sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()

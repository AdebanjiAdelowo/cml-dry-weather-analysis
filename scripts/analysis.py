"""Dry-weather inter-relation of the two sub-links of an E-band CML (Zenodo 5013463).

Usage: uv run python -I scripts/analysis.py <dataset_root> <out_dir>
Deterministic (fixed RNG seed), offline, CPU only.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
L_KM = 4.866
SEED = 20261018
N_BOOT = 2000
SUB = ["s73", "s83"]
LAB = {"s73": "73.5 GHz (A to B)", "s83": "83.5 GHz (B to A)"}
COL = {"s73": "#2a78d6", "s83": "#eb6834"}
GREY, INK, INK2, GRID = "#8a8985", "#0b0b0b", "#52514e", "#e6e5e1"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "legend.frameon": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
})


def rd(p):
    return pd.read_csv(ROOT / p, sep=";", parse_dates=["time"], index_col="time")


tl = rd("data_metedata/commercial_microwave_link_total_loss/cml_total_loss.csv")
wet = rd("data_metedata/meteo_observations/wet_weather_classifier.csv")["value"]
kth = rd("performance_evaluation/k_theoretical_averaged.csv")  # dB/km, Liebe MPM93
temp = rd("performance_evaluation/temperature.csv")["avg"]
rh = rd("performance_evaluation/relative_humidity.csv")["avg"]
idx = tl.index
assert (idx == wet.index).all() and (idx == kth.index).all() and (idx == temp.index).all()

gas = kth * L_KM  # theoretical path gaseous attenuation, dB
valid = tl.notna().all(axis=1)
dry = (wet == 0) & valid
wetm = (wet == 1) & valid

# Dry samples where the theoretical gas attenuation is available (it is NaN in wet periods by design).
dryg = dry & gas.notna().all(axis=1)

# Stricter dry mask for sensitivity: extend every wet period by a further 6 h each side.
wet_ext = wet.rolling(2 * 72 + 1, center=True, min_periods=1).max()
dry_strict = (wet_ext == 0) & valid

# Anomalies relative to the dry-weather median (reference level) of each sub-link.
base = tl[dry].median()
d = tl - base
g = gas - gas[dry].median()
day = idx.floor("D")


def boot_r(x, y, days, fn=None, n=N_BOOT, seed=SEED):
    """Pearson r with a day-block bootstrap 95% CI (resamples whole calendar days)."""
    fn = fn or (lambda a, b: np.corrcoef(a, b)[0, 1])
    x, y, days = np.asarray(x), np.asarray(y), np.asarray(days)
    ud, inv = np.unique(days, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(ud))]
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        ii = np.concatenate([groups[p] for p in pick])
        out[b] = fn(x[ii], y[ii])
    return float(fn(x, y)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), len(ud)


def rec(name, x, y, days, note=""):
    r, lo, hi, nd = boot_r(x, y, days)
    rs = stats.spearmanr(x, y).statistic
    return {"comparison": name, "pearson_r": round(r, 3), "ci95": [round(lo, 3), round(hi, 3)],
            "spearman_rho": round(float(rs), 3), "n_samples": int(len(x)), "n_days": nd, "note": note}


res = {"n_total": int(len(tl)), "n_missing_cml": int((~valid).sum()),
       "dry_fraction": round(float(dry.sum() / valid.sum()), 3), "n_dry": int(dry.sum()),
       "n_dry_strict": int(dry_strict.sum()), "baseline_dB": base.round(2).to_dict()}

# Dry-period run lengths
runs = (dry != dry.shift()).cumsum()
rl = dry.groupby(runs).agg(["first", "size"])
rl = rl[rl["first"]]["size"] * 5 / 60
res["dry_runs"] = {"count": int(len(rl)), "median_h": round(float(rl.median()), 1),
                   "max_h": round(float(rl.max()), 1)}

# Descriptive statistics in dry weather
desc = {}
for s in SUB:
    x = d.loc[dry, s]
    desc[s] = {"std_dB": round(float(x.std()), 3), "iqr_dB": round(float(x.quantile(.75) - x.quantile(.25)), 3),
               "p99_minus_p1_dB": round(float(x.quantile(.99) - x.quantile(.01)), 2),
               "gas_std_dB": round(float(g.loc[dry, s].std()), 3)}
res["dry_descriptive"] = desc

# ---- 1. Correlation at several time scales -------------------------------------------
corr = []
D = d[dry]
corr.append(rec("All dry samples (5 min)", D.s73, D.s83, day[dry]))
Ds = d[dry_strict]
corr.append(rec("Dry, strict mask (+6 h buffer)", Ds.s73, Ds.s83, day[dry_strict]))

# Daily means of dry samples (days with at least 6 h of dry data)
cnt = D.groupby(day[dry]).size()
dm = D.groupby(day[dry]).mean()[cnt >= 72]
corr.append(rec("Daily dry means (slow component)", dm.s73, dm.s83, dm.index,
                note=f"{len(dm)} days with >= 6 h dry"))

# Intra-day component: dry samples minus their day's dry mean
intra = D - D.groupby(day[dry]).transform("mean")
keep = cnt.reindex(day[dry]).values >= 72
corr.append(rec("Intra-day departures (fast component)", intra.s73[keep], intra.s83[keep], day[dry][keep]))

# 5-min first differences inside contiguous dry runs
dd = d.diff()
both_dry = dry & dry.shift(1, fill_value=False)
corr.append(rec("5-min increments (dry to dry)", dd.s73[both_dry], dd.s83[both_dry], day[both_dry]))

# After removing the theoretical gaseous attenuation
e = d - g
E = e[dryg]
corr.append(rec("Residual after removing gas attenuation", E.s73, E.s83, day[dryg]))
cntg = E.groupby(day[dryg]).size()
Edm = E.groupby(day[dryg]).mean()[cntg >= 72]
corr.append(rec("Residual, daily means", Edm.s73, Edm.s83, Edm.index))

W = d[wetm]
corr.append(rec("Wet periods (reference)", W.s73, W.s83, day[wetm]))
res["correlations"] = corr

# Monthly stability of the dry-weather correlation
mon = []
for m, grp in D.groupby(D.index.to_period("M")):
    if len(grp) < 288:
        continue
    mon.append({"month": str(m), "n": int(len(grp)), "pearson_r": round(float(grp.corr().iloc[0, 1]), 3),
                "std73": round(float(grp.s73.std()), 2), "std83": round(float(grp.s83.std()), 2)})
res["monthly"] = mon

# Lagged cross-correlation of intra-day departures (regular grid, dry only)
ig = pd.DataFrame(np.nan, index=idx, columns=SUB)
ig.loc[intra.index[keep]] = intra[keep].values
lags = np.arange(-36, 37)  # +/- 3 h
xc = [ig.s73.corr(ig.s83.shift(int(k))) for k in lags]
res["xcorr_peak_lag_min"] = int(lags[int(np.nanargmax(xc))] * 5)
res["xcorr_peak_r"] = round(float(np.nanmax(xc)), 3)

# ---- 2. Relation to physics ------------------------------------------------------------
phys = {}
for s in SUB:
    sl, ic, r, p, se = stats.linregress(g.loc[dryg, s], d.loc[dryg, s])
    gdm = g.loc[dryg, s].groupby(day[dryg]).mean()[cntg >= 72]
    sld, _, rdm, _, _ = stats.linregress(gdm, d.loc[dryg, s].groupby(day[dryg]).mean()[cntg >= 72])
    ok = temp.reindex(E.index).notna() & rh.reindex(E.index).notna()
    rt = stats.pearsonr(E[s][ok], temp.reindex(E.index)[ok])[0]
    rr = stats.pearsonr(E[s][ok], rh.reindex(E.index)[ok])[0]
    Dg = d.loc[dryg, s]
    phys[s] = {"slope_obs_vs_gas": round(sl, 2), "slope_se": round(se, 3), "r2_5min": round(r * r, 3),
               "slope_daily": round(sld, 2), "r2_daily": round(rdm * rdm, 3),
               "var_explained_by_gas_frac": round(1 - E[s].var() / Dg.var(), 3),
               "resid_std_dB": round(float(E[s].std()), 3), "r_resid_vs_temperature": round(float(rt), 3), "r_resid_vs_rh": round(float(rr), 3)}
res["physics"] = phys

# Relative sensitivity of 83.5 vs 73.5 GHz: theory vs observation (major-axis slope).
def major_axis_slope(x, y):
    c = np.cov(x, y)
    w, v = np.linalg.eigh(c)
    vec = v[:, np.argmax(w)]
    return float(vec[1] / vec[0])

th_slope = stats.linregress(g.loc[dryg, "s73"], g.loc[dryg, "s83"]).slope
obs_slope = major_axis_slope(D.s73, D.s83)
obs_slope_daily = major_axis_slope(dm.s73, dm.s83)
rng = np.random.default_rng(SEED)
ud = np.unique(day[dry]); grp = {u: np.flatnonzero(day[dry] == u) for u in ud}
bs = []
for _ in range(500):
    ii = np.concatenate([grp[u] for u in rng.choice(ud, len(ud))])
    bs.append(major_axis_slope(D.s73.values[ii], D.s83.values[ii]))
res["slope_83_vs_73"] = {"theory_gas": round(th_slope, 2), "observed_major_axis_5min": round(obs_slope, 2),
                         "ci95": [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
                         "observed_major_axis_daily": round(obs_slope_daily, 2)}

# Sensitivity: the 73.5 GHz series has a "sticky" modal level (exact repeated value).
mode73 = float(D.s73.add(base.s73).round(1).mode()[0])
stuck = (tl.s73.round(1) == mode73)
ns = dryg & ~stuck
Dn = d[ns]
sl73n = stats.linregress(g.loc[ns, "s73"], d.loc[ns, "s73"])
sl83n = stats.linregress(g.loc[ns, "s83"], d.loc[ns, "s83"])
res["sticky_73"] = {
    "modal_level_dB": mode73, "frac_dry_at_mode": round(float(stuck[dry].mean()), 3),
    "frac_by_month": {str(m): round(float(v), 2) for m, v in stuck[dry].groupby(idx[dry].to_period("M")).mean().items()},
    "r_excluding_mode": rec("Dry, 73.5 GHz modal level excluded", Dn.s73, Dn.s83, day[ns]),
    "major_axis_slope_excl": round(major_axis_slope(Dn.s73, Dn.s83), 2),
    "slope73_vs_gas_excl": round(sl73n.slope, 2), "r2_73_vs_gas_excl": round(sl73n.rvalue ** 2, 3),
    "slope83_vs_gas_excl": round(sl83n.slope, 2), "r2_83_vs_gas_excl": round(sl83n.rvalue ** 2, 3),
}
early = dryg & (idx < "2019-06-01")
De = d[early]
se73 = stats.linregress(g.loc[early, "s73"], d.loc[early, "s73"])
se83 = stats.linregress(g.loc[early, "s83"], d.loc[early, "s83"])
res["early_period_mar_may"] = {
    "r": rec("Dry, March to May only", De.s73, De.s83, day[early]),
    "major_axis_slope": round(major_axis_slope(De.s73, De.s83), 2),
    "theory_slope": round(stats.linregress(g.loc[early, "s73"], g.loc[early, "s83"]).slope, 2),
    "slope73_vs_gas": round(se73.slope, 2), "r2_73": round(se73.rvalue ** 2, 3),
    "slope83_vs_gas": round(se83.slope, 2), "r2_83": round(se83.rvalue ** 2, 3)}

# Diurnal composite (UTC hour)
hr = idx.hour
diur = pd.DataFrame({f"d_{s}": d.loc[dry, s].groupby(hr[dry]).mean() for s in SUB} |
                    {f"g_{s}": g.loc[dry, s].groupby(hr[dry]).mean() for s in SUB} |
                    {"T": temp[dry].groupby(hr[dry]).mean(), "RH": rh[dry].groupby(hr[dry]).mean()})
res["diurnal_amplitude_dB"] = {c: round(float(diur[c].max() - diur[c].min()), 2) for c in diur if c not in ("T", "RH")}
res["diurnal_r_obs83_vs_RH"] = round(float(diur.d_s83.corr(diur["RH"])), 3)
res["diurnal_r_obs73_vs_RH"] = round(float(diur.d_s73.corr(diur["RH"])), 3)
res["diurnal_r_obs83_vs_T"] = round(float(diur.d_s83.corr(diur["T"])), 3)
res["diurnal_r_obs73_vs_T"] = round(float(diur.d_s73.corr(diur["T"])), 3)

corr.insert(2, res["sticky_73"]["r_excluding_mode"])
corr.insert(3, res["early_period_mar_may"]["r"])
(OUT / "results.json").write_text(json.dumps(res, indent=2))
pd.DataFrame(corr).to_csv(OUT / "correlation_table.csv", index=False)

# ---- Figures ---------------------------------------------------------------------------
def shade_wet(ax):
    w = wet.values.astype(bool)
    edges = np.flatnonzero(np.diff(np.r_[0, w.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(idx[a], idx[min(b, len(idx) - 1)], color="#d9e4f2", lw=0, zorder=0)


# Fig 1: overview
fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
shade_wet(ax[0])
for s in SUB:
    ax[0].plot(idx, d[s].where(dry), color=COL[s], lw=0.5, label=LAB[s])
ax[0].set_ylim(-3, 6)
ax[0].set_ylabel("Total-loss anomaly (dB)")
ax[0].set_title("a) 5-min total loss in dry weather (wet periods shaded, not plotted)", loc="left", fontsize=9)
ax[0].legend(loc="upper left", ncol=2)
for s in SUB:
    ax[1].plot(dm.index, dm[s], color=COL[s], marker="o", ms=2.5, lw=1.2, label=f"Observed {s[1:]} GHz")
    gd = g.loc[dryg, s].groupby(day[dryg]).mean()[cntg >= 72]
    ax[1].plot(gd.index, gd, color=COL[s], ls="--", lw=1.2, alpha=0.8, label=f"Theoretical gas {s[1:]}")
ax[1].set_ylabel("Daily dry mean anomaly (dB)")
ax[1].set_title("b) Daily dry-weather means vs. theoretical gaseous attenuation (MPM93)", loc="left", fontsize=9)
ax[1].legend(loc="upper left", ncol=2, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig1_overview.png")
plt.close(fig)

# Fig 2: scatter
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4))
hb = ax[0].hexbin(D.s73, D.s83, gridsize=45, bins="log", cmap="Blues", mincnt=1, extent=(-2, 4, -3, 6))
xs = np.linspace(-1.8, 3.5, 10)
mx, my = D.s73.mean(), D.s83.mean()
ax[0].plot(xs, my + obs_slope * (xs - mx), color=INK, lw=1.4, label=f"Observed major axis, slope {obs_slope:.2f}")
ax[0].plot(xs, my + th_slope * (xs - mx), color=COL["s83"], ls="--", lw=1.4, label=f"Gas theory, slope {th_slope:.2f}")
ax[0].set_xlabel("73.5 GHz anomaly (dB)"); ax[0].set_ylabel("83.5 GHz anomaly (dB)")
ax[0].set_title(f"a) Dry 5-min samples (n = {len(D):,})", loc="left", fontsize=9)
ax[0].legend(loc="upper left", fontsize=7.5)
fig.colorbar(hb, ax=ax[0], label="count (log)", fraction=0.046, pad=0.02)
ax[1].scatter(dm.s73, dm.s83, s=12, color=COL["s73"], edgecolor="#fcfcfb", lw=0.6)
ax[1].set_xlabel("73.5 GHz daily mean (dB)"); ax[1].set_ylabel("83.5 GHz daily mean (dB)")
rdm_ = [c for c in corr if c["comparison"].startswith("Daily dry")][0]["pearson_r"]
ax[1].set_title(f"b) Daily dry means (n = {len(dm)}, r = {rdm_:.2f})", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig2_scatter.png"); plt.close(fig)

# Fig 3: correlation by component
cf = pd.DataFrame(corr)
fig, ax = plt.subplots(figsize=(7.2, 3.2))
y = np.arange(len(cf))[::-1]
err = np.array([[r - c[0], c[1] - r] for r, c in zip(cf.pearson_r, cf.ci95)]).T
colors = [GREY if "Wet" in n else COL["s73"] for n in cf.comparison]
ax.errorbar(cf.pearson_r, y, xerr=err, fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3)
ax.scatter(cf.pearson_r, y, s=36, c=colors, zorder=3, edgecolor="#fcfcfb", lw=1)
for yi, r in zip(y, cf.pearson_r):
    ax.text(r + 0.03 if r < 0.9 else r - 0.03, yi + 0.22, f"{r:.2f}", fontsize=7.5, color=INK2,
            ha="left" if r < 0.9 else "right")
ax.set_yticks(y); ax.set_yticklabels(cf.comparison, fontsize=8)
ax.set_xlim(-0.05, 1.02); ax.axvline(0, color=INK2, lw=0.6)
ax.set_xlabel("Pearson r, 73.5 vs. 83.5 GHz sub-link (95% day-block bootstrap CI)")
fig.tight_layout(); fig.savefig(FIG / "fig3_correlation_scales.png"); plt.close(fig)

# Fig 4: diurnal cycle
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for s in SUB:
    ax[0].plot(diur.index, diur[f"d_{s}"], color=COL[s], marker="o", ms=3, label=f"Observed {s[1:]}")
    ax[0].plot(diur.index, diur[f"g_{s}"], color=COL[s], ls="--", label=f"Gas theory {s[1:]}")
ax[0].set_xlabel("Hour (UTC)"); ax[0].set_ylabel("Mean dry anomaly (dB)")
ax[0].set_title("a) Diurnal cycle, dry weather", loc="left", fontsize=9)
ax[0].legend(fontsize=7, ncol=2, loc="upper left")
ax[1].plot(diur.index, diur["T"], color=GREY, marker="o", ms=3)
ax[1].set_xlabel("Hour (UTC)"); ax[1].set_ylabel("Air temperature (°C)")
ax[1].set_title("b) Mean air temperature, dry weather", loc="left", fontsize=9)
for a in ax:
    a.set_xticks(range(0, 24, 3))
fig.tight_layout(); fig.savefig(FIG / "fig4_diurnal.png"); plt.close(fig)

print(json.dumps(res, indent=1))

# Fig 5: weekly sensitivity to theoretical gas attenuation and the 73.5 GHz modal-level fraction
wk = idx.to_period("W-SUN")
rows = []
for w_, ii in pd.Series(np.arange(len(idx))[dryg.values], index=idx[dryg]).groupby(wk[dryg]):
    if len(ii) < 288 or g.iloc[ii.values].s73.std() < 0.05:
        continue
    r_ = {"week": w_.start_time, "n": len(ii), "stuck": float(stuck.iloc[ii.values].mean()),
          "r_links": float(d.iloc[ii.values].corr().iloc[0, 1])}
    for s in SUB:
        r_[f"slope_{s}"] = stats.linregress(g.iloc[ii.values][s], d.iloc[ii.values][s]).slope
    rows.append(r_)
wkdf = pd.DataFrame(rows)
wkdf.to_csv(OUT / "weekly_diagnostics.csv", index=False)
fig, ax = plt.subplots(3, 1, figsize=(7.2, 5.6), sharex=True)
for s in SUB:
    ax[0].plot(wkdf.week, wkdf[f"slope_{s}"], color=COL[s], marker="o", ms=3, label=LAB[s])
ax[0].axhline(1, color=INK2, lw=0.8, ls=":")
ax[0].set_ylabel("Slope vs. gas theory")
ax[0].set_title("a) Weekly regression slope of observed dry anomaly on theoretical gas attenuation (1 = ideal)", loc="left", fontsize=9)
ax[0].legend(fontsize=8, loc="lower left", ncol=2)
ax[1].plot(wkdf.week, wkdf.r_links, color=INK2, marker="o", ms=3)
ax[1].set_ylabel("Pearson r")
ax[1].set_title("b) Weekly dry-weather correlation between the sub-links", loc="left", fontsize=9)
ax[2].bar(wkdf.week, wkdf.stuck * 100, width=5, color=COL["s73"])
ax[2].set_ylabel("% of dry samples")
ax[2].set_title(f"c) Share of dry 73.5 GHz samples at the modal level ({mode73:.1f} dB)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig5_weekly_diagnostics.png"); plt.close(fig)
res["weekly_corr_stuck_vs_slope73"] = round(float(wkdf.stuck.corr(wkdf.slope_s73)), 3)
res["weekly_r_links_range"] = [round(float(wkdf.r_links.min()), 2), round(float(wkdf.r_links.median()), 2), round(float(wkdf.r_links.max()), 2)]
(OUT / "results.json").write_text(json.dumps(res, indent=2))
print("weekly", res["weekly_corr_stuck_vs_slope73"], res["weekly_r_links_range"], len(wkdf))

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig. S23 — Uncertainty calibration (PIT + coverage), Times New Roman, reviewer-ready

Reads:
  data/band_gap_data.csv
  outputs/ml_compare/predictions_best.csv

Writes:
  outputs/ml_compare/Fig_S23_uncertainty_calibration_TNR.{png,pdf}

Adds:
  • KS statistic vs Uniform[0,1] (SciPy-free) per panel.
  • Footer note clarifying PIT is computed only at non-extrapolated ε points.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from math import erf as math_erf, sqrt, exp

# ------------------------ Config ------------------------
INCLUDE_QQ_INSET = False  # set True to add a small Q–Q inset in each panel
PIT_BINS = 8              # histogram bins
CONF_Z = 1.96             # ~95% CI for Wilson interval
RANDOM_SEED = 0           # only used for QQ inset (approximate quantiles)

# ------------------------ Paths ------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DFT  = ROOT / "data" / "band_gap_data.csv"
DATA_PRED = ROOT / "outputs" / "ml_compare" / "predictions_best.csv"
OUTDIR    = ROOT / "outputs" / "ml_compare"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ------------------------ Fonts (Times New Roman) ------------------------
mpl.rcParams['font.family']      = 'serif'
mpl.rcParams['font.serif']       = ['Times New Roman', 'Times', 'DejaVu Serif']
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.size']        = 10.5
mpl.rcParams['axes.titlesize']   = 12.5
mpl.rcParams['axes.labelsize']   = 11
mpl.rcParams['legend.fontsize']  = 9

# ------------------------ Helpers ------------------------
# Robust erf for arrays (SciPy-free)
try:
    # NumPy often exposes vectorized erf in ufuncs
    from numpy import erf as np_erf
    _ERF = np_erf
except Exception:
    # Fallback: vectorize math.erf
    _ERF = np.vectorize(math_erf)

def stdnorm_cdf(z):
    """Φ(z) that works for scalars or arrays (SciPy-free)."""
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + _ERF(z / np.sqrt(2.0)))

def coverage(z, k: float = 1.0) -> float:
    """Fraction of points with |z| <= k."""
    z = np.asarray(z)
    return float(np.mean(np.abs(z) <= k)) if z.size else np.nan

def wilson_interval(k: int, n: int, z: float = CONF_Z) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + (z**2)/n
    center = (p + (z**2)/(2*n)) / denom
    half = z * np.sqrt(p*(1-p)/n + (z**2)/(4*n*n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))

def pickcol(df: pd.DataFrame, *names, required=True) -> str:
    """Pick the first existing column name from a list of candidates."""
    for n in names:
        if n in df.columns:
            return n
    if required:
        raise ValueError(f"None of the columns {names} found. Available: {list(df.columns)}")
    return ""

def normalize_strain_type(s: str) -> str:
    """Map various labels to 'isotropic' or 'uniaxial_c' (best effort)."""
    if s is None:
        return s
    t = str(s).strip().lower().replace("-", "_").replace(" ", "_")
    if t in {"isotropic", "allabc", "all_abc", "abc", "iso"}:
        return "isotropic"
    if t in {"uniaxial_c", "onlyc", "uni_c", "uniac", "uni_c_axis", "uni_caxis"}:
        return "uniaxial_c"
    return s

def ks_uniform(pit: np.ndarray) -> tuple[float, float]:
    """
    KS test D and asymptotic p-value for sample vs Uniform[0,1].
    SciPy-free implementation.
    """
    x = np.sort(np.clip(np.asarray(pit, dtype=float), 0.0, 1.0))
    n = x.size
    if n == 0:
        return (np.nan, np.nan)
    i = np.arange(1, n+1)
    d_plus  = np.max(i/n - x)
    d_minus = np.max(x - (i-1)/n)
    D = float(max(d_plus, d_minus))
    if np.isclose(D, 0.0) or n == 0:
        return (D, 1.0)
    s = 0.0
    t = (np.sqrt(n) * D)
    for k in range(1, 100):  # truncated series
        term = (-1)**(k-1) * exp(-2.0 * (k*k) * (t*t))
        s += term
        if k > 5 and abs(term) < 1e-12:
            break
    pval = max(0.0, min(1.0, 2.0 * s))
    return (D, pval)

# ------------------------ Load DFT (long form) ------------------------
df_dft = pd.read_csv(DATA_DFT)
if "strain_percent" not in df_dft.columns:
    raise ValueError(f"'strain_percent' not in DFT file: {list(df_dft.columns)}")

pairs = [
    ("CsSnCl3", "isotropic",   "CsSnCl3_allABC"),
    ("CsSnCl3", "uniaxial_c",  "CsSnCl3_onlyC"),
    ("CsSnBr3", "isotropic",   "CsSnBr3_allABC"),
    ("CsSnBr3", "uniaxial_c",  "CsSnBr3_onlyC"),
    ("CsSnI3",  "isotropic",   "CsSnI3_allABC"),
    ("CsSnI3",  "uniaxial_c",  "CsSnI3_onlyC"),
]

rows = []
for mat, stype, col in pairs:
    if col not in df_dft.columns:
        print(f"[WARN] Missing DFT column: {col} — skipping this curve.")
        continue
    t = df_dft[["strain_percent", col]].copy()
    t = t.rename(columns={col: "Eg_dft"})
    t["material"]    = mat
    t["strain_type"] = stype
    rows.append(t)

if not rows:
    raise RuntimeError("No valid DFT columns found for any curve in 'band_gap_data.csv'.")

dft_long = pd.concat(rows, ignore_index=True)

# ------------------------ Load predictions (robust mapping) ------------------------
dfp = pd.read_csv(DATA_PRED)

col_eps   = pickcol(dfp, "eps_percent", "strain_percent", "epsilon_percent", "epsilon", "eps")
col_mat   = pickcol(dfp, "material", "mat", "system")
col_stype = pickcol(dfp, "strain_type", "mode", "loading")
col_mu    = pickcol(dfp, "mu", "Eg_best_pred_eV", "Eg_pred", "Eg_mean", "y_pred")
col_sig   = pickcol(dfp, "sigma", "Eg_uncert_eV", "y_std", "std")
col_extr  = pickcol(dfp, "extrapolated", "is_extrapolated", "extrap", required=False)

rename_map = {
    col_eps: "eps_percent",
    col_mat: "material",
    col_stype: "strain_type",
    col_mu: "mu",
    col_sig: "sigma",
}
if col_extr:
    rename_map[col_extr] = "extrapolated"

dfp = dfp.rename(columns=rename_map)
dfp["strain_type"] = dfp["strain_type"].apply(normalize_strain_type)
if "extrapolated" not in dfp.columns:
    dfp["extrapolated"] = False

dfp["eps_percent"] = pd.to_numeric(dfp["eps_percent"], errors="coerce")
dfp["mu"]          = pd.to_numeric(dfp["mu"], errors="coerce")
dfp["sigma"]       = pd.to_numeric(dfp["sigma"], errors="coerce")

# ------------------------ Join on keys ------------------------
df_join = dft_long.merge(
    dfp[["material", "strain_type", "eps_percent", "mu", "sigma", "extrapolated"]],
    left_on = ["material", "strain_type", "strain_percent"],
    right_on= ["material", "strain_type", "eps_percent"],
    how="inner"
)

df_join = df_join.loc[
    (~df_join["extrapolated"]) &
    df_join[["Eg_dft", "mu", "sigma"]].notna().all(axis=1)
].copy()

if df_join.empty:
    raise RuntimeError("Join produced no rows. Ensure 'strain_percent' matches 'eps_percent' exactly.")

# ------------------------ Compute z, PIT, coverage, KS ------------------------
df_join["sigma"] = df_join["sigma"].clip(lower=1e-12)  # avoid div-by-zero
df_join["z"]     = (df_join["Eg_dft"] - df_join["mu"]) / df_join["sigma"]
df_join["PIT"]   = stdnorm_cdf(df_join["z"].to_numpy())

panel_order = [
    ("CsSnCl3", "isotropic"),
    ("CsSnCl3", "uniaxial_c"),
    ("CsSnBr3", "isotropic"),
    ("CsSnBr3", "uniaxial_c"),
    ("CsSnI3",  "isotropic"),
    ("CsSnI3",  "uniaxial_c"),
]

# ------------------------ Unified y-limit for PIT densities ------------------------
densities_max = 0.0
for mat, stype in panel_order:
    sub = df_join[(df_join["material"] == mat) & (df_join["strain_type"] == stype)]
    if sub.empty:
        continue
    pit = np.clip(sub["PIT"].values, 1e-6, 1 - 1e-6)
    hist, _ = np.histogram(pit, bins=PIT_BINS, range=(0, 1), density=True)
    if hist.size:
        densities_max = max(densities_max, float(hist.max()))
YLIM = max(1.6, densities_max * 1.10)

# ------------------------ Plot ------------------------
fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.0))
axes = axes.ravel()
rng = np.random.default_rng(RANDOM_SEED)

for ax, (mat, stype) in zip(axes, panel_order):
    sub = df_join[(df_join["material"] == mat) & (df_join["strain_type"] == stype)].copy()

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if sub.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_axis_off()
        continue

    # PIT histogram
    pit = np.clip(sub["PIT"].values, 1e-6, 1 - 1e-6)
    ax.hist(pit, bins=PIT_BINS, range=(0, 1), density=True,
            alpha=0.85, edgecolor='black', linewidth=0.5)
    ax.axhline(1.0, linestyle='--', linewidth=1.0)  # ideal uniform density
    ax.set_xlim(0, 1)
    ax.set_ylim(0, YLIM)
    ax.set_xlabel("PIT")
    ax.set_ylabel("density")

    # Coverage metrics + Wilson CI
    z = sub["z"].values
    n = len(z)
    k1 = int(np.sum(np.abs(z) <= 1.0))
    k2 = int(np.sum(np.abs(z) <= 2.0))
    cov1 = 100.0 * k1 / n
    cov2 = 100.0 * k2 / n
    lo1, hi1 = wilson_interval(k1, n)
    lo2, hi2 = wilson_interval(k2, n)

    # KS vs Uniform[0,1] (SciPy-free)
    D, pval = ks_uniform(pit)

    ax.set_title(f"{mat} — {stype.replace('_', ' ')}")
    ax.text(
        0.02, 0.96,
        "N={n}\n"
        "cov(±1σ) = {c1:.1f}% [{l1:.1f}, {h1:.1f}] (68.3)\n"
        "cov(±2σ) = {c2:.1f}% [{l2:.1f}, {h2:.1f}] (95.4)\n"
        "KS = {D:.2f}, p = {p:.2f}".format(
            n=n, c1=cov1, l1=100*lo1, h1=100*hi1, c2=cov2, l2=100*lo2, h2=100*hi2, D=D, p=pval
        ),
        transform=ax.transAxes, va='top', ha='left', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.25', fc='white', alpha=0.75, lw=0.5)
    )

    # Optional Q–Q inset
    if INCLUDE_QQ_INSET and n >= 5:
        z_sorted = np.sort(z)
        sample = rng.standard_normal(200_000)
        qs = np.linspace(0.5/n, 1 - 0.5/n, n)
        z_theory = np.quantile(sample, qs)
        inset = ax.inset_axes([0.58, 0.58, 0.38, 0.38])
        inset.plot(z_theory, z_sorted, marker='o', ms=3, lw=0)
        m = float(max(np.max(np.abs(z_theory)), np.max(np.abs(z_sorted))) * 1.05)
        inset.plot([-m, m], [-m, m], lw=1)
        inset.set_xlim(-m, m)
        inset.set_ylim(-m, m)
        inset.set_title("Q–Q", fontsize=8)
        inset.tick_params(labelsize=7)
        inset.spines['top'].set_visible(False)
        inset.spines['right'].set_visible(False)

# Footer clarifying PIT scope
fig = plt.gcf()
fig.text(
    0.5, 0.01,
    "PIT computed at non-extrapolated ε points only; density=1 (dashed) indicates perfect calibration.",
    ha='center', va='bottom', fontsize=9
)

plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.98])
png = OUTDIR / "Fig_S23_uncertainty_calibration_TNR.png"
pdf = OUTDIR / "Fig_S23_uncertainty_calibration_TNR.pdf"
plt.savefig(png, dpi=300, bbox_inches='tight')
plt.savefig(pdf, dpi=300, bbox_inches='tight')
print(f"Saved:\n- {png}\n- {pdf}")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig. S24 — Residuals vs strain & max-error map (Times New Roman)

Reads:
  data/band_gap_data.csv
  outputs/ml_compare/predictions_best.csv

Writes:
  outputs/ml_compare/Fig_S24_residuals_vs_strain_TNR.{png,pdf}

Changes vs previous:
  • Bolder zero line, unified symmetric y-limits (rounded).
  • Optional metallic-window shading per curve via E_MIN = max(0.01 eV, 0.1 * min positive Eg).
  • Endpoint shading of |ε| ≥ 15%.
  • Non-overlapping annotation for max |residual|.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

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
def pickcol(df: pd.DataFrame, *names, required=True) -> str:
    for n in names:
        if n in df.columns:
            return n
    if required:
        raise ValueError(f"None of {names} found. Available: {list(df.columns)}")
    return ""

def normalize_strain_type(s: str) -> str:
    if s is None: return s
    t = str(s).strip().lower().replace("-", "_").replace(" ", "_")
    if t in {"isotropic", "allabc", "all_abc", "abc", "iso"}: return "isotropic"
    if t in {"uniaxial_c", "onlyc", "uni_c", "uniac", "uni_c_axis", "uni_caxis"}: return "uniaxial_c"
    return s

def rmse(x: np.ndarray) -> float:
    x = np.asarray(x); 
    return float(np.sqrt(np.mean(x**2))) if x.size else np.nan

def mae(x: np.ndarray) -> float:
    x = np.asarray(x); 
    return float(np.mean(np.abs(x))) if x.size else np.nan

def pretty_strain_type(stype: str) -> str:
    return "isotropic" if stype=="isotropic" else (r"uniaxial-$c$" if stype=="uniaxial_c" else stype)

def round_up_tidy(v: float, step: float = 0.05) -> float:
    """Round up to a tidy positive value (e.g., 0.05 eV steps)."""
    if v <= 0: return step
    return float(np.ceil(v/step) * step)

# ------------------------ Load DFT (long form) ------------------------
df_dft = pd.read_csv(DATA_DFT)
if "strain_percent" not in df_dft.columns:
    raise ValueError(f"'strain_percent' not found in DFT data: {list(df_dft.columns)}")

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
    raise RuntimeError("No valid DFT columns found in band_gap_data.csv.")

dft_long = pd.concat(rows, ignore_index=True)

# ------------------------ Load predictions (robust mapping) ------------------------
dfp = pd.read_csv(DATA_PRED)
col_eps   = pickcol(dfp, "eps_percent", "strain_percent", "epsilon_percent", "epsilon", "eps")
col_mat   = pickcol(dfp, "material", "mat", "system")
col_stype = pickcol(dfp, "strain_type", "mode", "loading")
col_mu    = pickcol(dfp, "mu", "Eg_best_pred_eV", "Eg_pred", "Eg_mean", "y_pred")
col_extr  = pickcol(dfp, "extrapolated", "is_extrapolated", "extrap", required=False)

rename_map = {col_eps:"eps_percent", col_mat:"material", col_stype:"strain_type", col_mu:"mu"}
if col_extr: rename_map[col_extr] = "extrapolated"

dfp = dfp.rename(columns=rename_map)
dfp["strain_type"] = dfp["strain_type"].apply(normalize_strain_type)
if "extrapolated" not in dfp.columns: dfp["extrapolated"] = False
dfp["eps_percent"] = pd.to_numeric(dfp["eps_percent"], errors="coerce")
dfp["mu"]          = pd.to_numeric(dfp["mu"], errors="coerce")

# ------------------------ Join & residuals ------------------------
df_join = dft_long.merge(
    dfp[["material", "strain_type", "eps_percent", "mu", "extrapolated"]],
    left_on = ["material", "strain_type", "strain_percent"],
    right_on= ["material", "strain_type", "eps_percent"],
    how="inner"
)
df_join = df_join.loc[(~df_join["extrapolated"]) & df_join[["Eg_dft","mu"]].notna().all(axis=1)].copy()
if df_join.empty:
    raise RuntimeError("Join produced no rows. Check ε keys in DFT vs predictions.")

df_join["residual"] = df_join["Eg_dft"] - df_join["mu"]  # eV

# ------------------------ Global y-limit (unified) ------------------------
R_all = df_join["residual"].values
YMAX = round_up_tidy(max(0.20, float(np.nanmax(np.abs(R_all)) * 1.15)), step=0.05)
YMIN = -YMAX

# ------------------------ Plot ------------------------
panel_order = [
    ("CsSnCl3", "isotropic"),
    ("CsSnCl3", "uniaxial_c"),
    ("CsSnBr3", "isotropic"),
    ("CsSnBr3", "uniaxial_c"),
    ("CsSnI3",  "isotropic"),
    ("CsSnI3",  "uniaxial_c"),
]

fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.0))
axes = axes.ravel()

for ax, (mat, stype) in zip(axes, panel_order):
    sub = df_join[(df_join["material"] == mat) & (df_join["strain_type"] == stype)].copy()

    # aesthetics
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if sub.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_axis_off()
        continue

    # sort by ε for consistent look
    sub = sub.sort_values("strain_percent")
    eps = sub["strain_percent"].values
    res = sub["residual"].values

    # --- Metallic window shading (adaptive E_MIN per curve) ---
    eg_curve = dft_long[(dft_long["material"]==mat) & (dft_long["strain_type"]==stype)]
    pos_vals = eg_curve.loc[eg_curve["Eg_dft"]>0.0, "Eg_dft"].values
    E_MIN = max(0.01, 0.1 * float(np.min(pos_vals))) if pos_vals.size else 0.01
    metal_eps = eg_curve.loc[eg_curve["Eg_dft"] <= E_MIN, "strain_percent"].values
    if metal_eps.size:
        ax.axvspan(float(np.min(metal_eps)), float(np.max(metal_eps)),
                   alpha=0.08, hatch='//', color='grey', label='metallic window')

    # --- Endpoint shading: |ε| ≥ 15% ---
    xmin, xmax = float(np.nanmin(eps)), float(np.nanmax(eps))
    if xmin < -15.0: ax.axvspan(xmin, -15.0, alpha=0.08, color='grey')
    if xmax >  15.0: ax.axvspan(15.0,  xmax,  alpha=0.08, color='grey')

    # scatter + zero line
    ax.axhline(0.0, linestyle='--', linewidth=1.2, color='k', alpha=0.75)
    ax.scatter(eps, res, s=28, zorder=3, label="residuals")

    # max |residual| highlight with non-overlapping label
    imax = int(np.nanargmax(np.abs(res)))
    ax.scatter([eps[imax]], [res[imax]], s=56, zorder=4,
               edgecolors='k', facecolors='none', label="max |res|")
    # Offset up if residual is negative, down if positive to reduce overlap
    dy = 10 if res[imax] >= 0 else -18
    ax.annotate(
        f"max |res| = {abs(res[imax]):.3f} eV\nat ε = {eps[imax]:.1f}%",
        xy=(eps[imax], res[imax]),
        xytext=(6, dy), textcoords="offset points", fontsize=9
    )

    # panel stats
    N  = len(res)
    rm = rmse(res)
    ma = mae(res)

    ax.set_title(f"{mat} — {pretty_strain_type(stype)}")
    ax.set_xlabel(r"strain $\varepsilon$ (%)")
    ax.set_ylabel("residual (eV)")
    ax.set_ylim(YMIN, YMAX)

    ax.text(
        0.02, 0.96,
        f"N={N}\nRMSE={rm:.3f} eV\nMAE={ma:.3f} eV",
        transform=ax.transAxes, va='top', ha='left', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.25', fc='white', alpha=0.75, lw=0.5)
    )

plt.tight_layout()
png = OUTDIR / "Fig_S24_residuals_vs_strain_TNR.png"
pdf = OUTDIR / "Fig_S24_residuals_vs_strain_TNR.pdf"
plt.savefig(png, dpi=300, bbox_inches='tight')
plt.savefig(pdf, dpi=300, bbox_inches='tight')
print(f"Saved:\n- {png}\n- {pdf}")

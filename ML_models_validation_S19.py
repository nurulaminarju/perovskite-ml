#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig. S19 — Edge-case surrogate for CsSnCl3 (isotropic), Times New Roman
Reads:   data/band_gap_data.csv
Writes:  outputs/ml_compare/Fig_S19_CsSnCl3_iso_piecewise_TNR{_3panel}.{png,pdf}

Changes vs previous:
- (a) add dotted y=0 line; clamp y-limits to data range (+padding).
- (b) clarify title "(subset-only fit)"; keep ±1σ band; add quadratic subset overlay (dashed).
- (c) thicker zero line and tidy annotations.

Subset: semiconducting ε points defined by E_MIN = max(0.01 eV, 0.1 * min positive Eg).
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

# ------------------------ Config ------------------------
INCLUDE_RESIDUALS = True     # set False for a 2-panel figure
YLIM_PAD          = 0.15     # eV padding for y-limits around observed range
DOT_ZERO_ALPHA    = 0.75

# ------------------------ Paths -------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "band_gap_data.csv"
OUT  = ROOT / "outputs" / "ml_compare"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------ Fonts (Times) -----------------
mpl.rcParams['font.family']      = 'serif'
mpl.rcParams['font.serif']       = ['Times New Roman', 'Times', 'DejaVu Serif']
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.size']        = 11
mpl.rcParams['axes.titlesize']   = 14
mpl.rcParams['axes.labelsize']   = 12
mpl.rcParams['legend.fontsize']  = 9

# ------------------------ Optional deps -----------------
SKLEARN_OK = True
try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    from sklearn.model_selection import LeaveOneOut
    from sklearn.metrics import r2_score, mean_absolute_error
except Exception:
    SKLEARN_OK = False

# ------------------------ Load data ---------------------
df = pd.read_csv(DATA)
eps_col = "strain_percent"
iso_col = "CsSnCl3_allABC"   # isotropic column name

if eps_col not in df.columns or iso_col not in df.columns:
    raise ValueError(
        f"Expected columns '{eps_col}' and '{iso_col}' not found. "
        f"Available columns: {list(df.columns)}"
    )

eps    = df[eps_col].astype(float).values
eg_iso = df[iso_col].astype(float).values
mask   = np.isfinite(eps) & np.isfinite(eg_iso)
eps, eg_iso = eps[mask], eg_iso[mask]

# ------------------------ Threshold & masks --------------
pos_vals = eg_iso[eg_iso > 0]
E_MIN = max(0.01, 0.1 * np.min(pos_vals)) if pos_vals.size else 0.01

semi_mask           = eg_iso > E_MIN
eps_semi, eg_semi   = eps[semi_mask], eg_iso[semi_mask]
eps_metal, eg_metal = eps[~semi_mask], eg_iso[~semi_mask]

# Dense grid over semiconducting ε (fallback: full range)
if eps_semi.size >= 2:
    grid_min, grid_max = float(np.min(eps_semi)), float(np.max(eps_semi))
else:
    grid_min, grid_max = float(np.min(eps)), float(np.max(eps))
eps_grid = np.linspace(grid_min, grid_max, 401).reshape(-1, 1)

# ------------------------ Helper metrics -----------------
def loo_metrics(y_true, y_pred):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    return rmse, mae, r2

# ------------------------ Subset models ------------------
# Placeholders (used for panel b/c)
y_pred_loo = None
residuals  = None
rmse_loo = mae_loo = r2_loo = np.nan

# Always compute a quadratic fit on the subset for overlay
quad_coeffs = None
if eps_semi.size >= 3:
    quad_coeffs = np.polyfit(eps_semi, eg_semi, 2)
    mu_quad_grid = np.polyval(quad_coeffs, eps_grid.ravel())
else:
    mu_quad_grid = None

if SKLEARN_OK and eps_semi.size >= 3:
    X, y = eps_semi.reshape(-1,1), eg_semi
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * RBF(length_scale=5.0, length_scale_bounds=(0.1, 100.0))
        + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-9, 1e-2))
    )
    gpr = GaussianProcessRegressor(kernel=kernel, alpha=0.0, normalize_y=True, random_state=0)

    # LOO-CV on subset
    loo = LeaveOneOut()
    y_pred_loo = np.zeros_like(y)
    for tr, te in loo.split(X):
        g = GaussianProcessRegressor(kernel=kernel, alpha=0.0, normalize_y=True, random_state=0)
        g.fit(X[tr], y[tr])
        y_pred_loo[te] = g.predict(X[te])

    rmse_loo, mae_loo, r2_loo = loo_metrics(y, y_pred_loo)
    residuals = y - y_pred_loo

    # Refit on all semiconducting points
    gpr.fit(X, y)
    mu_grid, std_grid = gpr.predict(eps_grid, return_std=True)
    model_label = f"GPR subset (LOO RMSE={rmse_loo:.3f} eV, MAE={mae_loo:.3f}, R$^2$={r2_loo:.3f})"
else:
    # Quadratic fallback if sklearn unavailable
    if eps_semi.size >= 3:
        y_pred_loo = np.zeros_like(eg_semi)
        for i in range(len(eps_semi)):
            tr = np.ones(len(eps_semi), dtype=bool); tr[i] = False
            coeffs = np.polyfit(eps_semi[tr], eg_semi[tr], 2)
            y_pred_loo[i] = np.polyval(coeffs, eps_semi[i])
        rmse_loo = float(np.sqrt(np.mean((y_pred_loo - eg_semi)**2)))
        mae_loo  = float(np.mean(np.abs(y_pred_loo - eg_semi)))
        ss_res   = float(np.sum((eg_semi - y_pred_loo)**2))
        ss_tot   = float(np.sum((eg_semi - np.mean(eg_semi))**2))
        r2_loo   = float(1 - ss_res/ss_tot) if ss_tot > 0 else np.nan
        residuals = eg_semi - y_pred_loo

        mu_grid  = np.polyval(quad_coeffs, eps_grid.ravel()) if quad_coeffs is not None else np.full_like(eps_grid.ravel(), np.nan)
        std_grid = np.full_like(mu_grid, np.nan)
        model_label = f"Quadratic subset (LOO RMSE={rmse_loo:.3f} eV, MAE={mae_loo:.3f}, R$^2$={r2_loo:.3f})"
    else:
        coeffs   = np.polyfit(eps, eg_iso, 1)
        mu_grid  = np.polyval(coeffs, eps_grid.ravel())
        std_grid = np.full_like(mu_grid, np.nan)
        mu_quad_grid = None
        model_label = "Linear fallback (insufficient points)"

# ------------------------ Figure layout -----------------
if INCLUDE_RESIDUALS and (residuals is not None):
    fig = plt.figure(figsize=(16.2, 4.2))
    gs = fig.add_gridspec(1, 3, wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    three_panel = True
else:
    fig = plt.figure(figsize=(11.2, 4.2))
    gs = fig.add_gridspec(1, 2, wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = None
    three_panel = False

# ------------------------ Panel (a): DFT overview -------
ax1.scatter(eps_metal, eg_metal, marker='x', zorder=3, label='DFT (metallic / near-zero)')
ax1.scatter(eps_semi,  eg_semi,  s=28,  zorder=3, label='DFT (semiconducting)')
order = np.argsort(eps)
ax1.plot(eps[order], eg_iso[order], linewidth=1.2, alpha=0.6, label='DFT curve')
# E_min and E=0 references
ax1.axhline(0.0, linestyle=':', linewidth=1.0, alpha=DOT_ZERO_ALPHA, color='k')
ax1.axhline(E_MIN, linestyle='--', linewidth=1.0, label=fr'$E_{{\min}}={E_MIN:.3f}$ eV')
# Clamp y-limits to observed range (± pad)
ymin_obs = float(np.nanmin(eg_iso))
ymax_obs = float(np.nanmax(eg_iso))
ax1.set_ylim(max(0.0, ymin_obs - YLIM_PAD), ymax_obs + YLIM_PAD)
ax1.set_xlabel('strain $\\varepsilon$ (\\%)')
ax1.set_ylabel('$E_g$ (eV)')
ax1.set_title('(a) CsSnCl$_3$ isotropic: DFT overview + threshold')
ax1.legend(fontsize=9, loc='best')

# ------------------------ Panel (b): subset-only fit ----
ax2.scatter(eps_metal, eg_metal, marker='x', zorder=3, label='DFT (metallic / near-zero)')
ax2.scatter(eps_semi,  eg_semi,  s=28,  zorder=3, label='DFT (semiconducting)')
# GPR (or fallback) mean + 1σ band
ax2.plot(eps_grid, mu_grid, linewidth=1.5, label=model_label)
if isinstance(std_grid, np.ndarray) and np.isfinite(std_grid).any():
    ax2.fill_between(eps_grid.ravel(), (mu_grid - std_grid), (mu_grid + std_grid),
                     alpha=0.18, label=r'$\pm 1\sigma$')
# Quadratic overlay (thin dashed), if available
if mu_quad_grid is not None:
    ax2.plot(eps_grid.ravel(), mu_quad_grid, linestyle='--', linewidth=1.0, alpha=0.9, label='Quadratic subset (overlay)')
# Shade metallic window if present
if eps_metal.size:
    ax2.axvspan(float(np.min(eps_metal)), float(np.max(eps_metal)),
                alpha=0.08, hatch='//', label='metallic window')
# y-limits similar to panel (a)
ax2.set_ylim(max(0.0, ymin_obs - YLIM_PAD), ymax_obs + YLIM_PAD)
ax2.set_xlabel('strain $\\varepsilon$ (\\%)')
ax2.set_ylabel('$E_g$ (eV)')
ax2.set_title('(b) Subset-only surrogate (semiconducting $\\varepsilon$)')
ax2.legend(fontsize=9, loc='best')

# ------------------------ Panel (c): residuals ----------
if three_panel:
    ax3.axhline(0.0, color='k', linewidth=1.2, alpha=0.8)
    ax3.scatter(eps_semi, residuals, s=28, zorder=3, label='LOO residuals')
    # Highlight max |residual|
    idx_max = int(np.argmax(np.abs(residuals)))
    ax3.scatter([eps_semi[idx_max]], [residuals[idx_max]], s=56, zorder=4,
                edgecolors='k', facecolors='none', label='max |residual|')
    ax3.annotate(
        f"max |res| = {abs(residuals[idx_max]):.3f} eV\nat $\\varepsilon$ = {eps_semi[idx_max]:.1f}\\%",
        xy=(eps_semi[idx_max], residuals[idx_max]),
        xytext=(6, 10), textcoords='offset points'
    )
    # Symmetric y-limits around zero for readability
    rmax = float(np.nanmax(np.abs(residuals)))
    ax3.set_ylim(-1.05*rmax, 1.05*rmax)
    ax3.set_xlabel('strain $\\varepsilon$ (\\%)')
    ax3.set_ylabel('residual (eV)')
    ax3.set_title('(c) Residuals vs $\\varepsilon$ (subset, LOO)')
    ax3.legend(fontsize=9, loc='best')

plt.tight_layout()

suffix   = "_3panel" if three_panel else ""
png_path = OUT / f"Fig_S19_CsSnCl3_iso_piecewise_TNR{suffix}.png"
pdf_path = OUT / f"Fig_S19_CsSnCl3_iso_piecewise_TNR{suffix}.pdf"
plt.savefig(png_path, dpi=300, bbox_inches='tight')
plt.savefig(pdf_path, dpi=300, bbox_inches='tight')
print(f"Saved:\n- {png_path}\n- {pdf_path}")

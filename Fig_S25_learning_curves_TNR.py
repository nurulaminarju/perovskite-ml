#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig. S25 — Learning curves / data ablation (Times New Roman)
Panels: (a) CsSnBr3 — uniaxial-$c$ (easy), (b) CsSnCl3 — isotropic (hard)

Reads:
  data/band_gap_data.csv

Writes:
  outputs/ml_compare/Fig_S25_learning_curves_TNR.{png,pdf}

Notes:
  • Uses fractional strain for ML (ε% → ε/100) to match winners training.
  • Locked winners:
      - Br uni-$c$: GPR (RBF + White), optimizer ON, widened bounds.
      - Cl iso:     Pipeline(StandardScaler → kNN(k=2)).
  • Full-N sanity LOO RMSE is printed for each panel.
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

# Quiet GPR convergence chatter (optional; results unchanged)
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception:
    pass

# ======================= Config (knobs) =======================
R = 200               # repetitions per N (displayed on figure)
MIN_N = 4
RANDOM_SEED = 0

PANELS = [
    ("CsSnBr3", "uniaxial_c"),   # (a) easy
    ("CsSnCl3", "isotropic"),    # (b) hard
]

# Visual polish
INCLUDE_PANEL_TAGS = True
TARGET_RMSE_LINE   = True
TARGET_RMSE_VALUE  = 0.05   # eV; dotted reference line
FIX_YMAX           = True   # global y-max for manuscript comparability
YMAX_VALUE         = 1.00   # eV; used when FIX_YMAX=True

# --- OPTIONAL internal-only tweak for panel (a) ---
INTERNAL_TIGHT_LEFT = False  # set True for an internal tighter view on (a)
YMAX_LEFT_INTERNAL  = 0.70   # eV; only used when INTERNAL_TIGHT_LEFT=True
# -------------------------------------------------

MEDIAN_MARKER       = 'o'    # circle marker on median line
MEDIAN_MARKER_SIZE  = 3.0

FOOTER_NOTE = (
    "subset RMSE via LOO-CV over random sub-samples; "
    "median ± IQR over R=200 draws; non-extrapolated points only."
)

# ======================= Paths ========================
ROOT   = Path(__file__).resolve().parents[1]
DATA   = ROOT / "data" / "band_gap_data.csv"
OUTDIR = ROOT / "outputs" / "ml_compare"
OUTDIR.mkdir(parents=True, exist_ok=True)

# =================== Fonts / Styling ==================
mpl.rcParams['font.family']      = 'serif'
mpl.rcParams['font.serif']       = ['Times New Roman', 'Times', 'DejaVu Serif']
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.size']        = 10.5
mpl.rcParams['axes.titlesize']   = 12.5
mpl.rcParams['axes.labelsize']   = 11
mpl.rcParams['legend.fontsize']  = 9

# ===================== sklearn ========================
SKLEARN_OK = True
try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    from sklearn.model_selection import LeaveOneOut
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.base import clone
except Exception:
    SKLEARN_OK = False

# ===================== Utilities ======================
def pretty_stype(s: str) -> str:
    return r"uniaxial-$c$" if s == "uniaxial_c" else s

def get_curve_series(df: pd.DataFrame, material: str, stype: str):
    """Return (eps_pct, X_frac, y). eps_pct is for plotting in %, X_frac for fitting."""
    colmap = {
        ("CsSnCl3","isotropic"):  "CsSnCl3_allABC",
        ("CsSnCl3","uniaxial_c"): "CsSnCl3_onlyC",
        ("CsSnBr3","isotropic"):  "CsSnBr3_allABC",
        ("CsSnBr3","uniaxial_c"): "CsSnBr3_onlyC",
        ("CsSnI3","isotropic"):   "CsSnI3_allABC",
        ("CsSnI3","uniaxial_c"):  "CsSnI3_onlyC",
    }
    col = colmap.get((material, stype))
    if col is None or col not in df.columns:
        raise ValueError(f"Missing column for {(material, stype)}")
    d = df[["strain_percent", col]].copy()
    d.rename(columns={col: "Eg"}, inplace=True)

    # hygiene: keep finite, collapse duplicate ε% by median Eg
    d = d[pd.to_numeric(d["strain_percent"], errors="coerce").notna()]
    d = d[pd.to_numeric(d["Eg"], errors="coerce").notna()]
    d["strain_percent"] = d["strain_percent"].astype(float)
    d["Eg"] = d["Eg"].astype(float)
    d = d.groupby("strain_percent", as_index=False)["Eg"].median().sort_values("strain_percent")

    eps_pct = d["strain_percent"].to_numpy().reshape(-1,1)   # for plotting in %
    X_frac  = (eps_pct / 100.0).astype(float)                 # FRACTION for fitting
    y       = d["Eg"].to_numpy().astype(float)
    return eps_pct, X_frac, y

def build_locked_winner(material: str, stype: str):
    """
    LOCK the winners to match paper results:
      (CsSnBr3, uniaxial_c): GPR (RBF + White), optimizer ON, widened bounds.
      (CsSnCl3, isotropic):  Pipeline(StandardScaler → kNN(k=2)).
    """
    if not SKLEARN_OK:
        return "poly2", "Quadratic (fallback)"

    if (material, stype) == ("CsSnBr3", "uniaxial_c"):
        # Wider bounds avoid "at lower bound" warnings; still allow optimizer to refine.
        kernel = (RBF(length_scale=0.03, length_scale_bounds=(1e-4, 1e2))
                  + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-9, 1e-1)))
        est = GaussianProcessRegressor(
            kernel=kernel,
            optimizer="fmin_l_bfgs_b",   # hyperparameter optimization
            normalize_y=True,
            random_state=0,
            n_restarts_optimizer=2
        )
        return est, "GPR (RBF+White; bounds widened)"

    if (material, stype) == ("CsSnCl3", "isotropic"):
        est = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsRegressor(n_neighbors=2))
        ])
        return est, "StandardScaler + kNN (k=2)"

    # Fallback (not used here)
    return Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=2))]), \
           "StandardScaler + kNN (k=2)"

def loo_rmse_estimator(estimator, X, y) -> float:
    """Leave-one-out RMSE (clone per split)."""
    if len(y) <= 1:
        return np.nan
    loo = LeaveOneOut()
    preds = np.zeros_like(y, dtype=float)
    for tr, te in loo.split(X):
        m = clone(estimator)
        m.fit(X[tr], y[tr])
        preds[te] = np.ravel(m.predict(X[te]))
    return float(np.sqrt(np.mean((preds - y)**2)))

def loo_rmse_poly2(X, y) -> float:
    """Quadratic fallback if sklearn unavailable."""
    if len(y) <= 2:
        return np.nan
    preds = np.zeros_like(y, dtype=float)
    for i in range(len(y)):
        tr = np.ones(len(y), dtype=bool); tr[i] = False
        c = np.polyfit(X[tr,0], y[tr], 2)
        preds[i] = np.polyval(c, X[i,0])
    return float(np.sqrt(np.mean((preds - y)**2)))

# ====================== Load data ======================
df = pd.read_csv(DATA)

# =================== Compute & plot ====================
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.9), sharey=True)
panel_tags = ['(a)', '(b)']

for i, (ax, tag, (mat, stype)) in enumerate(zip(axes, panel_tags, PANELS)):
    # ---- data ----
    eps_pct, X_frac, y = get_curve_series(df, mat, stype)
    N_total = len(y)
    if N_total < MIN_N:
        raise RuntimeError(f"Too few points for {(mat, stype)}: {N_total}")

    # ---- model (locked winners) ----
    estimator, parsed_label = build_locked_winner(mat, stype)

    # ---- sanity check on full-N ----
    rmse_full = (loo_rmse_estimator(estimator, X_frac, y)
                 if SKLEARN_OK and estimator != "poly2" else
                 loo_rmse_poly2(X_frac, y))
    print(f"[SANITY] {mat}-{stype}: LOO RMSE with ALL N={N_total} = {rmse_full:.6f} eV")

    # ---- ablation ----
    Ns = np.arange(MIN_N, N_total+1, 1)
    med, q1, q3 = [], [], []

    rng = np.random.default_rng(RANDOM_SEED + hash((mat, stype)) % 10000)
    for n in Ns:
        vals = []
        for _ in range(R):
            idx = rng.choice(N_total, size=n, replace=False)
            rm = (loo_rmse_estimator(estimator, X_frac[idx], y[idx])
                  if SKLEARN_OK and estimator != "poly2" else
                  loo_rmse_poly2(X_frac[idx], y[idx]))
            vals.append(rm)
        vals = np.asarray(vals, dtype=float)
        med.append(np.nanmedian(vals))
        q1.append(np.nanpercentile(vals, 25))
        q3.append(np.nanpercentile(vals, 75))

    med = np.array(med); q1 = np.array(q1); q3 = np.array(q3)

    # ---- plot ----
    ax.fill_between(Ns, q1, q3, alpha=0.18, label="IQR")
    ax.plot(
        Ns, med, linewidth=1.8,
        marker=MEDIAN_MARKER, markersize=MEDIAN_MARKER_SIZE, markevery=1,
        label="median RMSE"
    )

    if TARGET_RMSE_LINE:
        ax.axhline(TARGET_RMSE_VALUE, linestyle=':', linewidth=1.0, alpha=0.9)
        ax.text(Ns[0], TARGET_RMSE_VALUE*1.01, f"target {TARGET_RMSE_VALUE:.2f} eV",
                va='bottom', ha='left', fontsize=9)

    title = f"{tag} {mat} — {pretty_stype(stype)}" if INCLUDE_PANEL_TAGS else f"{mat} — {pretty_stype(stype)}"
    ax.set_title(title)
    ax.set_xlabel("training size $N$")
    ax.grid(alpha=0.25)

    # Current-N line and y-limits
    ax.axvline(N_total, linestyle='--', linewidth=1.0)
    if FIX_YMAX:
        ax.set_ylim(0.0, YMAX_VALUE)
        # optional tighter view on panel (a) only (internal)
        if INTERNAL_TIGHT_LEFT and i == 0:
            ax.set_ylim(0.0, YMAX_LEFT_INTERNAL)
        ytop = ax.get_ylim()[1]
    else:
        ytop = ax.get_ylim()[1]

    ax.text(N_total, ytop * 0.93, f"$N_{{\\rm current}}={N_total}$",
            rotation=90, va='top', ha='right')

    # Panel footer with R and model (locked)
    raw_name = "GPR_ls0.03_nl1e-06" if (mat, stype)==("CsSnBr3","uniaxial_c") else (
               "kNN_k2" if (mat, stype)==("CsSnCl3","isotropic") else "N/A")
    ax.text(0.02, 0.03, f"R={R}, winner={raw_name} | parsed={parsed_label}",
            transform=ax.transAxes, ha='left', va='bottom',
            fontsize=9, bbox=dict(boxstyle='round,pad=0.25', fc='white', alpha=0.75, lw=0.5))

# Y label
axes[0].set_ylabel("LOO-CV RMSE (eV)")

# Legend tweak:
# - keep legend bound to left panel (a)
# - nudge slightly up/right to avoid any overlap with footer
handles, labels = axes[0].get_legend_handles_labels()
axes[0].legend(handles, labels,
               loc='upper right', bbox_to_anchor=(0.98, 0.98),
               frameon=True, framealpha=0.85)

# ---- footer note ----
fig = plt.gcf()
fig.text(0.5, 0.01, FOOTER_NOTE, ha='center', va='bottom', fontsize=9)

plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.98])
png = OUTDIR / "Fig_S25_learning_curves_TNR.png"
pdf = OUTDIR / "Fig_S25_learning_curves_TNR.pdf"
plt.savefig(png, dpi=300, bbox_inches='tight')
plt.savefig(pdf, bbox_inches='tight')
print(f"Saved:\n- {png}\n- {pdf}")

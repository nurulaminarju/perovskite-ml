# compare_models.py
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from itertools import product

# NEW: use sklearn's safe clone (works for Pipeline)
from sklearn.base import clone

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

ROOT   = Path(__file__).resolve().parents[1]
DATA   = ROOT / "data" / "band_gap_data.csv"
OUT    = ROOT / "outputs" / "ml_compare"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------- Load data (blanks allowed) -------------------
wide = pd.read_csv(DATA)

# detect materials from columns ..._onlyC
materials = sorted({c.split("_")[0] for c in wide.columns if c.endswith("_onlyC")})
if not materials:
    materials = ["CsSnCl3","CsSnBr3","CsSnI3"]

strain_types = {"uniaxial_c":"onlyC", "isotropic":"allABC"}

# prediction grid within the data span (no extrapolation)
eps_min = float(wide["strain_percent"].min())
eps_max = float(wide["strain_percent"].max())
grid_pct = np.arange(eps_min, eps_max + 1e-9, 2.5)
X_grid   = (grid_pct/100.0).reshape(-1,1)

def RMSE(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    try:
        return mean_squared_error(y, p, squared=False)
    except TypeError:
        return np.sqrt(mean_squared_error(y, p))

# NEW: robust clone that handles Pipelines and all sklearn estimators
def clone_fit(est, X, y):
    """Clone any sklearn estimator/pipeline and fit it on (X, y)."""
    try:
        m = clone(est)
    except Exception:
        # fallback for very old sklearn
        from sklearn.pipeline import Pipeline
        if isinstance(est, Pipeline):
            steps = [(name, clone(step)) for name, step in est.steps]
            m = Pipeline(steps)
        else:
            cls = type(est)
            params = {k: v for k, v in getattr(est, "get_params", lambda: {})().items()
                      if "__" not in k}
            m = cls(**params)
    return m.fit(X, y)

def bootstrap_std(estimator, X, y, Xq, B=200, seed=0):
    # predictive std via bootstrap (for non-GPR winners)
    rng = np.random.RandomState(seed)
    preds = []
    n = len(y)
    for _ in range(B):
        idx = rng.randint(0, n, size=n)
        m = clone_fit(estimator, X[idx], y[idx])
        preds.append(m.predict(Xq).reshape(-1))
    P = np.vstack(preds)
    return P.std(axis=0)

def build_candidates(npts):
    # shrink hyperparameter grids for very small data
    ridge_alphas = [1e-4, 1e-2, 1.0, 10.0] if npts>=6 else [1e-2, 1.0]
    svr_C        = [1,10,100]               if npts>=6 else [10]
    svr_gamma    = ["scale", 1.0, 5.0]      if npts>=6 else ["scale"]
    krr_alpha    = [1e-4,1e-2,1.0]          if npts>=6 else [1e-2]
    krr_gamma    = [0.5,2.0,10.0]           if npts>=6 else [2.0]
    rf_depth     = [None, 4]                if npts>=6 else [None]
    rf_leaf      = [1,2]                    if npts>=6 else [1]
    gbdt_lr      = [0.05, 0.1]              if npts>=6 else [0.1]
    gbdt_depth   = [2,3]                    if npts>=6 else [2]
    knn_k        = [2,3,4,5]                if npts>=6 else [3]

    models = []
    # Quadratic Ridge
    for a in ridge_alphas:
        models.append((
            f"QuadRidge_a{a}",
            Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=True)),
                      ("ridge", Ridge(alpha=a))])
        ))
    # SVR (RBF)
    for C,g in product(svr_C, svr_gamma):
        models.append((f"SVR_RBF_C{C}_g{g}", Pipeline([
            ("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", C=C, gamma=g))
        ])))
    # Kernel Ridge (RBF)
    for a,g in product(krr_alpha, krr_gamma):
        models.append((f"KRR_RBF_a{a}_g{g}", Pipeline([
            ("scaler", StandardScaler()), ("krr", KernelRidge(kernel="rbf", alpha=a, gamma=g))
        ])))
    # Random Forest
    for d, leaf in product(rf_depth, rf_leaf):
        models.append((f"RF_n300_d{d}_leaf{leaf}",
            RandomForestRegressor(n_estimators=300, max_depth=d, min_samples_leaf=leaf, random_state=0)))
    # Gradient Boosting
    for lr, d in product(gbdt_lr, gbdt_depth):
        models.append((f"GBDT_n300_lr{lr}_d{d}",
            GradientBoostingRegressor(n_estimators=300, learning_rate=lr, max_depth=d, random_state=0)))
    # kNN
    for k in knn_k:
        models.append((f"kNN_k{k}", Pipeline([
            ("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=k))
        ])))
    # Gaussian Process (RBF + noise)
    for ls, nl in product([0.03, 0.05, 0.08], [1e-6, 1e-4]):
        ker = RBF(length_scale=ls) + WhiteKernel(noise_level=nl)
        models.append((f"GPR_ls{ls}_nl{nl}",
            GaussianProcessRegressor(kernel=ker, normalize_y=True, random_state=0)))
    return models

all_metrics = []
winners     = []
best_preds  = []

for mat in materials:
    for stype, suf in strain_types.items():
        col = f"{mat}_{suf}"
        if col not in wide.columns:
            continue
        y_full = pd.to_numeric(wide[col], errors="coerce").values
        X_full = (wide["strain_percent"].values/100.0).reshape(-1,1)
        mask = np.isfinite(y_full)
        X, y = X_full[mask], y_full[mask]
        if len(y) < 3:
            # too few points to compare fairly
            continue

        cands = build_candidates(len(y))

        # LOOCV evaluation for each candidate
        best = None
        for name, model in cands:
            loo = LeaveOneOut()
            yhat, ytrue = [], []
            for tr, te in loo.split(X):
                m = clone_fit(model, X[tr], y[tr])
                ph = m.predict(X[te])
                yhat.append(float(np.asarray(ph).ravel()[0]))
                ytrue.append(float(np.asarray(y[te]).ravel()[0]))
            row = dict(material=mat, strain_type=stype, model=name, N_train=len(y),
                       RMSE=RMSE(ytrue, yhat),
                       MAE=mean_absolute_error(ytrue, yhat),
                       R2=r2_score(ytrue, yhat) if len(set(ytrue))>1 else np.nan)
            all_metrics.append(row)
            if (best is None) or (row["RMSE"] < best["RMSE"]):
                best, best_name = row, name

        # refit best on full data
        best_model = [m for n,m in build_candidates(len(y)) if n==best_name][0]
        best_model = clone_fit(best_model, X, y)
        yq = best_model.predict(X_grid).reshape(-1)

        # uncertainty: GP has analytic std; others via bootstrap
        if best_name.startswith("GPR_"):
            ymean, ystd = best_model.predict(X_grid, return_std=True)
            ystd = ystd.reshape(-1)
        else:
            ystd = bootstrap_std(best_model, X, y, X_grid, B=200, seed=0)

        winners.append(dict(material=mat, strain_type=stype, best_model=best_name,
                            RMSE_best=best["RMSE"], MAE_best=best["MAE"],
                            R2_best=best["R2"], N_train=len(y)))

        for epp, pv, sv in zip(grid_pct, yq, ystd):
            best_preds.append(dict(material=mat, strain_type=stype, eps_percent=epp,
                                   Eg_best_pred_eV=float(pv), Eg_uncert_eV=float(sv)))

        # plot top-3 models vs points (winner has ±1σ)
        mdf = (pd.DataFrame([a for a in all_metrics
                             if a["material"]==mat and a["strain_type"]==stype])
               .sort_values("RMSE").head(3))
        plt.figure()
        plt.scatter(X*100, y, label="DFT points")
        for _, r in mdf.iterrows():
            nm = r["model"]
            mdl = [m for n,m in build_candidates(len(y)) if n==nm][0]
            mdl = clone_fit(mdl, X, y)
            plt.plot(grid_pct, mdl.predict(X_grid), label=nm)
        plt.fill_between(grid_pct, yq-ystd, yq+ystd, alpha=0.2, label=f"{best_name} ±1σ")
        plt.xlabel("Strain ε (%)"); plt.ylabel("Band gap Eg (eV)")
        plt.title(f"{mat} — {stype} (Top-3)")
        plt.legend()
        plt.savefig(OUT/f"{mat}_{stype}_compare.pdf".replace(" ","_"), dpi=160, bbox_inches="tight")
        plt.close()

# save outputs
pd.DataFrame(all_metrics).sort_values(["material","strain_type","RMSE"]).to_csv(OUT/"metrics.csv", index=False)
pd.DataFrame(winners).sort_values(["material","strain_type"]).to_csv(OUT/"winners.csv", index=False)
pd.DataFrame(best_preds).to_csv(OUT/"predictions_best.csv", index=False)
print("Saved results in:", OUT.resolve())

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs" / "ml_compare"
pred = pd.read_csv(OUT / "predictions_best.csv")
win  = pd.read_csv(OUT / "winners.csv")
dp   = (pd.read_csv(OUT / "deformation_potentials.csv")
        if (OUT / "deformation_potentials.csv").exists() else pd.DataFrame())

# We will make one LaTeX table per material with two columns: uniaxial_c & isotropic
materials = sorted(pred["material"].unique())
latex_blocks = []

for mat in materials:
    sub = pred[pred["material"]==mat].copy()
    if sub.empty: continue

    # pivot to have strain rows and two columns with Eg ± σ (winner)
    def fmt(val, std):
        if pd.isna(std): return f"{val:.3f}"
        return f"{val:.3f} ± {std:.3f}"

    piv = (sub
        .assign(val=lambda d: d.apply(lambda r: fmt(r["Eg_best_pred_eV"], r["Eg_uncert_eV"]), axis=1))
        .pivot_table(index="eps_percent", columns="strain_type", values="val", aggfunc="first")
        .sort_index())

    # add optional deformation potentials row (0%) if available
    if not dp.empty:
        dp_sub = dp[dp["material"]==mat].set_index("strain_type")
        if "uniaxial_c" in dp_sub.index or "isotropic" in dp_sub.index:
            # add as a separate small table header or footnote in text later
            pass

    # LaTeX
    latex = piv.to_latex(escape=True, na_rep="—", column_format="rcc",
                         caption=f"{mat}: Best-model band gap E_g (eV) vs strain ε (%)",
                         label=f"tab:{mat}_Eg")
    out_tex = OUT / f"{mat}_Eg_table.tex"
    out_tex.write_text(latex)
    latex_blocks.append((mat, out_tex))

print("Wrote LaTeX tables:")
for mat, path in latex_blocks:
    print(f"  - {mat}: {path}")

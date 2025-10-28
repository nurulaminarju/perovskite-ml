from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs" / "ml_compare"
df   = pd.read_csv(OUT / "deformation_potentials_with_uncertainty.csv")


# format "value ± err" with 3 decimals (adjust as you like)
def fmt(v, s):
    if pd.isna(v): return "—"
    if pd.isna(s): return f"{v:.3f}"
    return f"{v:.3f} $\\pm$ {s:.3f}"

df["val"] = df.apply(lambda r: fmt(r["a_eV_perpct"], r["a_uncert_eV_perpct"]), axis=1)
piv = df.pivot_table(index="material", columns="strain_type", values="val", aggfunc="first")
piv = piv[["isotropic","uniaxial_c"]]  # column order

latex = piv.to_latex(escape=False, na_rep="—",
    column_format="lcc",
    caption="Band-gap deformation potentials $a_g=\\partial E_g/\\partial\\epsilon$ at $\\epsilon=0\\,\\%$ (eV per \\%).",
    label="tab:deformation_potentials")

out = OUT / "deformation_potentials_table.tex"
out.write_text(latex)
print("Wrote:", out)
print(latex)

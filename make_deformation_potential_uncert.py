# scripts/make_deformation_potential_uncert.py
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs" / "ml_compare"
pred = pd.read_csv(OUT / "predictions_best.csv")

rows = []
for (mat, st), sub in pred.groupby(["material","strain_type"]):
    sub = sub.set_index("eps_percent").sort_index()
    if (-2.5 in sub.index) and (2.5 in sub.index) and (0.0 in sub.index):
        eg_m, s_m = sub.loc[-2.5, ["Eg_best_pred_eV","Eg_uncert_eV"]]
        eg_p, s_p = sub.loc[ 2.5, ["Eg_best_pred_eV","Eg_uncert_eV"]]
        a = (eg_p - eg_m) / (2*2.5)             # eV per %
        sa = np.sqrt(s_p**2 + s_m**2) / (2*2.5) # eV per %
        rows.append(dict(material=mat, strain_type=st,
                         a_eV_perpct=a, a_uncert_eV_perpct=sa))
    else:
        rows.append(dict(material=mat, strain_type=st,
                         a_eV_perpct=np.nan, a_uncert_eV_perpct=np.nan))

df = pd.DataFrame(rows).sort_values(["material","strain_type"])
df.to_csv(OUT / "deformation_potentials_with_uncertainty.csv", index=False)
print(df)

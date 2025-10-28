from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs" / "ml_compare"

pred = pd.read_csv(OUT / "predictions_best.csv")
win  = pd.read_csv(OUT / "winners.csv")

# keep only rows that appear in winners table (safety)
pairs = set(zip(win.material, win.strain_type))
pred = pred[pred.apply(lambda r: (r["material"], r["strain_type"]) in pairs, axis=1)]

def central_slope(df_curve):
    """Return slope dEg/d% at 0% using ±2.5% if present else ±5%. Units: eV/%."""
    grid = df_curve.set_index("eps_percent").sort_index()
    # Prefer ±2.5%
    for step in (2.5, 5.0):
        if (0.0 - step) in grid.index and (0.0 + step) in grid.index:
            eg_m = grid.loc[0.0 - step, "Eg_best_pred_eV"]
            eg_p = grid.loc[0.0 + step, "Eg_best_pred_eV"]
            return (eg_p - eg_m) / (2*step)  # eV per %
    return np.nan

rows = []
for (mat, typ), sub in pred.groupby(["material","strain_type"]):
    slope = central_slope(sub)
    rows.append({"material":mat, "strain_type":typ, "deformation_potential_eV_perpct": slope})

dp = pd.DataFrame(rows).sort_values(["material","strain_type"])
dp_path = OUT / "deformation_potentials.csv"
dp.to_csv(dp_path, index=False)

print("Saved:", dp_path)
print(dp.to_string(index=False))

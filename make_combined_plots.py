from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs" / "ml_compare"
pred = pd.read_csv(OUT / "predictions_best.csv")

for mat, subm in pred.groupby("material"):
    plt.figure()
    for stype, sub in subm.groupby("strain_type"):
        sub = sub.sort_values("eps_percent")
        plt.plot(sub["eps_percent"], sub["Eg_best_pred_eV"], label=f"{stype} (mean)")
        # uncertainty band
        if "Eg_uncert_eV" in sub.columns and sub["Eg_uncert_eV"].notna().any():
            lo = sub["Eg_best_pred_eV"] - sub["Eg_uncert_eV"]
            hi = sub["Eg_best_pred_eV"] + sub["Eg_uncert_eV"]
            plt.fill_between(sub["eps_percent"], lo, hi, alpha=0.2, label=f"{stype} ±1σ")
    plt.xlabel("Strain ε (%)"); plt.ylabel("Band gap Eg (eV)")
    plt.title(f"{mat}: winner models (both strain types)")
    plt.legend()
    out_png = OUT / f"{mat}_combined_winner.png"
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close()
    print("Saved:", out_png)

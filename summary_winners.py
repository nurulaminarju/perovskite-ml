from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs" / "ml_compare"

win = pd.read_csv(OUT / "winners.csv").sort_values(["material","strain_type"])
print("\n=== Winning model per curve ===")
print(win.to_string(index=False))

print("\n=== Win count by model ===")
print(win["best_model"].value_counts().to_string())

# Optional: join a quick peek at top-5 rows from metrics
met_path = OUT / "metrics.csv"
if met_path.exists():
    met = pd.read_csv(met_path)
    print("\n=== Top 5 lowest-RMSE entries overall (sanity check) ===")
    print(met.sort_values(["RMSE"]).head(5).to_string(index=False))
else:
    print("\n(metrics.csv not found; skipping global check)")

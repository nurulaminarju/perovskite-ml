from pathlib import Path
import pandas as pd
import numpy as np

here = Path(__file__).resolve()
# Detect project root + OUT folder whether this script lives in scripts/ or outputs/ml_compare
if (here.parent.name == "ml_compare") and (here.parent.parent.name == "outputs"):
    OUT = here.parent
    ROOT = OUT.parent.parent
else:
    ROOT = here.parents[1]
    OUT  = ROOT / "outputs" / "ml_compare"

src = OUT / "deformation_potentials_with_uncertainty.csv"
df  = pd.read_csv(src)

# Format "value ± err" with 3 decimals
def fmt(v, s):
    if pd.isna(v): return "—"
    if pd.isna(s): return f"{v:.3f}"
    return f"{v:.3f} ± {s:.3f}"

# Wide “display” table (strings with ±)
disp = (df.assign(val=lambda d: d.apply(lambda r: fmt(r["a_eV_perpct"],
                                                      r["a_uncert_eV_perpct"]), axis=1))
          .pivot(index="material", columns="strain_type", values="val")
          .reindex(columns=["isotropic","uniaxial_c"])
          .reset_index())

# Also a numeric wide table (separate columns for value and uncertainty)
num_val = (df.pivot(index="material", columns="strain_type", values="a_eV_perpct")
             .reindex(columns=["isotropic","uniaxial_c"])
             .reset_index())
num_unc = (df.pivot(index="material", columns="strain_type", values="a_uncert_eV_perpct")
             .reindex(columns=["isotropic","uniaxial_c"])
             .reset_index())

num_val.columns = ["material","iso_value_eV_perpct","uniC_value_eV_perpct"]
num_unc.columns = ["material","iso_uncert_eV_perpct","uniC_uncert_eV_perpct"]
numeric_wide = pd.merge(num_val, num_unc, on="material", how="inner")

# Save CSVs
disp_csv = OUT / "deformation_potentials_table_wide.csv"
num_csv  = OUT / "deformation_potentials_table_wide_numeric.csv"
disp.to_csv(disp_csv, index=False)
numeric_wide.to_csv(num_csv, index=False)

print("Saved:")
print(" -", disp_csv)
print(" -", num_csv)
print("\nPreview (display table):")
print(disp.to_string(index=False))

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs" / "ml_compare"
df   = pd.read_csv(OUT / "deformation_potentials_with_uncertainty.csv")

# order materials and types
materials_order = ["CsSnCl3", "CsSnBr3", "CsSnI3"]
types_order = ["isotropic", "uniaxial_c"]

df["material"] = pd.Categorical(df["material"], materials_order, ordered=True)
df["strain_type"] = pd.Categorical(df["strain_type"], types_order, ordered=True)
df = df.sort_values(["material","strain_type"])

# pivot for plotting
p = df.pivot(index="material", columns="strain_type", values="a_eV_perpct").loc[materials_order]
e = df.pivot(index="material", columns="strain_type", values="a_uncert_eV_perpct").loc[materials_order]

x = np.arange(len(materials_order))
width = 0.36

fig, ax = plt.subplots()
ax.bar(x - width/2, p["isotropic"], width, yerr=e["isotropic"], capsize=4, label="Isotropic")
ax.bar(x + width/2, p["uniaxial_c"], width, yerr=e["uniaxial_c"], capsize=4, label="Uniaxial c")

ax.set_xticks(x)
ax.set_xticklabels(materials_order)
ax.set_ylabel("Deformation potential $a_g$ (eV / %)")
ax.set_title("Band-gap deformation potentials at $\epsilon=0$%")
ax.legend()
fig.tight_layout()
out = OUT / "deformation_potentials_bars.pdf"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("Saved:", out)

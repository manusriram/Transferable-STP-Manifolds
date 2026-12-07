"""Redraw figures/fig_bumpy_ablateK.png from the eta = 0.1 ablation runs."""
import json, shutil
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle; figstyle.use()

SRC = {4:  "results/ablateK_eta_bumpy_K4.json",
       8:  "results/main_eta_bumpy.json",
       16: "results/ablateK_eta_bumpy_K16.json"}

fig, ax = plt.subplots(figsize=(5.2, 3.0))
cols = plt.get_cmap("viridis")(np.linspace(.1, .8, len(SRC)))
for i, (K, f) in enumerate(sorted(SRC.items())):
    rows = json.load(open(f))["rows"][:5]          # 5 seeds at every K
    E  = np.array([r["exact"] for r in rows], float)
    TR = np.array([r["transferred"] for r in rows], float) / E
    ax.errorbar(np.arange(1, TR.shape[1]), TR[:, 1:].mean(0),
                yerr=TR[:, 1:].std(0, ddof=1), marker="o", ms=4, lw=1.1,
                capsize=2, color=cols[i], label=rf"$K={K}$")
    print(f"  K={K:2d}: {TR[:,1:].mean():.3f}x exact OT")

# the random arm, averaged over K, as the bar transfer has to clear
RD = np.vstack([np.array([r["random"] for r in json.load(open(f))["rows"][:5]], float)
                / np.array([r["exact"] for r in json.load(open(f))["rows"][:5]], float)
                for f in SRC.values()])
ax.axhline(RD[:, 1:].mean(), color="#c44", lw=.9, ls=":",
           label="random init (mean over $K$)")
ax.set_xlabel("drift task $t$")
ax.set_ylabel(r"transferred $J_\eta$ / exact OT")
# dropped clear of the random-init line at the top of the axes
ax.legend(frameon=False, fontsize=8, loc="upper right",
          bbox_to_anchor=(1.0, 0.90))
ax.grid(alpha=.25, lw=.5); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("figures/fig_bumpy_ablateK.png", dpi=200, bbox_inches="tight")
print("wrote figures/fig_bumpy_ablateK.png")

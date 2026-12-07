"""
make_figure_table.py -- build figures/fig_transfer_bars.pdf and the LaTeX table
body from results/transfer_results.json.
"""

import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "results/transfer_results.json"
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

with open(RES) as fh:
    r = json.load(fh)

rand = np.array(r["random"], float)          # (S, T)
tran = np.array(r["transferred"], float)     # (S, T), col 0 = nan
exact = np.array(r["exact"], float)
drift = np.array(r["drift"], float)
conv = np.array(r["final"], float)           # warm-started, continues the chain
cold = np.array(r["cold"], float) if r.get("cold") else None   # fresh init, same budget
m_cold = cold.mean(0) if cold is not None else None
s_cold = cold.std(0, ddof=1) if cold is not None else None
S_, T = rand.shape
m_conv, s_conv = conv.mean(0), conv.std(0, ddof=1)

m_rand, s_rand = rand.mean(0), rand.std(0, ddof=1)
# column 0 of `tran` is all-NaN by construction (no previous task to transfer
# from), so average columns 1.. only and keep NaN in slot 0.
m_tran = np.full(rand.shape[1], np.nan)
s_tran = np.full(rand.shape[1], np.nan)
m_tran[1:], s_tran[1:] = tran[:, 1:].mean(0), tran[:, 1:].std(0, ddof=1)
m_ex, s_ex = exact.mean(0), exact.std(0, ddof=1)
m_dr = drift.mean(0)

# ---------------------------------------------------------------- figure
ts = np.arange(1, T)          # tasks 1..6 (transferred undefined at t=0)
w = 0.17
x = np.arange(len(ts))

import shutil
USETEX = shutil.which("latex") is not None
plt.rcParams.update({
    "text.usetex": USETEX,
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150,
})
fig, ax = plt.subplots(figsize=(6.2, 2.7))

# five series when the cold-start control is present, so both panels of
# Figure 1 show the same thing
_off = [-2, -1, 0, 1, 2] if m_cold is not None else [-1.5, -0.5, 0.5, 1.5]
ax.bar(x + _off[0] * w, m_rand[1:], w, yerr=s_rand[1:], capsize=2,
       color="#c2c2c2", edgecolor="#6f6f6f", linewidth=.6, label="Random init")
ax.bar(x + _off[1] * w, m_tran[1:], w, yerr=s_tran[1:], capsize=2,
       color="#4c72b0", edgecolor="#2f4a73", linewidth=.6,
       label=r"Transferred $f^\star_{t-1}$")
ax.bar(x + _off[2] * w, m_conv[1:], w, yerr=s_conv[1:], capsize=2,
       color="#9ec1e0", edgecolor="#2f4a73", linewidth=.6, hatch="///",
       label="min-STP (warm, converged)")
if m_cold is not None:
    ax.bar(x + _off[3] * w, m_cold[1:], w, yerr=s_cold[1:], capsize=2,
           color="#7a7a7a", edgecolor="#4a4a4a", linewidth=.6,
           label="min-STP (cold start)")
ax.bar(x + _off[-1] * w, m_ex[1:], w, yerr=s_ex[1:], capsize=2,
       color="#dd8452", edgecolor="#a35f39", linewidth=.6,
       label="Exact OT (lower bound)")

# The best TRAINING-FREE slicer, as a reference line. Without it the only
# comparator here is an untrained MLP, which is the weakest baseline the paper
# measures; the best of 1024 random directions reaches 2.15x exact OT for 18 ms
# on this surface, and that is the line a sliced-OT reader will want the
# transferred slicer judged against.
import os as _os, json as _json
_p = "results/stats.json"
_floor = (_json.load(open(_p)).get("swgg_sphere", {}).get("swgg_1024", {}).get("ratio")
          if _os.path.exists(_p) else None)
if _floor is not None:
    ax.plot(x, _floor * m_ex[1:], "--", color="#b03a2e", lw=1.2, zorder=5,
            label=rf"best of $1024$ random directions (${_floor:.2f}\times$)")

ax.set_xticks(x)
ax.set_xticklabels([f"$t={t}$" for t in ts])
ax.set_ylabel(r"initial transport cost  $\langle \pi_f, d^2\rangle$")
ax.set_xlabel("drift task")
ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center",
          bbox_to_anchor=(0.5, 1.28), columnspacing=1.0, handlelength=1.3)
ax.grid(axis="y", alpha=.25, linewidth=.5)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("figures/fig_transfer_bars.pdf", bbox_inches="tight")
fig.savefig("figures/fig_transfer_bars.png", bbox_inches="tight", dpi=300)
print("wrote figures/fig_transfer_bars.pdf / .png")

# ---------------------------------------------------------------- table
def row(name, m, s, skip0=False):
    cells = []
    for t in range(T):
        if skip0 and t == 0:
            cells.append(r"\multicolumn{1}{c}{n/a}")
        else:
            cells.append(f"{m[t]:.3f}\\,\\tiny$\\pm${s[t]:.3f}")
    return f"        {name} & " + " & ".join(cells) + r" \\"

lines = [
    row("Random", m_rand, s_rand),
    row("Transferred", m_tran, s_tran, skip0=True),
    row("min-STP (warm, converged)", m_conv, s_conv),
] + ([row("min-STP (cold start, converged)", m_cold, s_cold)] if m_cold is not None else []) + [
    row("Exact OT", m_ex, s_ex),
]
# drift row (for the Setup paragraph / appendix), not part of tab:costs
drift_row = ("        Drift $W_2(\\mu_0,\\mu_t)+W_2(\\nu_0,\\nu_t)$ & "
             + " & ".join(f"{v:.3f}" for v in m_dr) + r" \\")
with open("results/drift_row.tex", "w") as fh:
    fh.write(drift_row + "\n")
table = "\n".join(lines)
with open("results/transfer_table.tex", "w") as fh:
    fh.write(table + "\n")
print("wrote results/transfer_table.tex\n")
print(table)

# ---------------------------------------------------------------- summary
print("\n--- summary (mean over %d seeds) ---" % S_)
print("task          " + "".join(f"{t:>9d}" for t in range(T)))
print("drift W2 sum  " + "".join(f"{v:>9.3f}" for v in m_dr))
print("random        " + "".join(f"{v:>9.3f}" for v in m_rand))
print("transferred   " + "".join(f"{v:>9.3f}" for v in m_tran))
print("exact OT      " + "".join(f"{v:>9.3f}" for v in m_ex))
print("\nratio to exact OT:")
print("  random      " + "".join(f"{v:>9.2f}" for v in m_rand / m_ex))
print("  transferred " + "".join(f"{v:>9.2f}" for v in m_tran / m_ex))

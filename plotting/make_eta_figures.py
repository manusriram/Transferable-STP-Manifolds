"""
make_eta_figures.py -- figures and the per-task table for the main transfer
sequence at eta > 0.

Four arms per task, all scored in J_eta against exact OT: a random slicer from
the class, the transferred slicer f*_{t-1} evaluated before optimizing on task
t, the warm-started converged slicer, and the cold slicer. The dashed line is
the minimum over 1024 random directions on the same seeds, the cheapest slicer
anyone would reach for and so the comparison the transferred arm is read
against.

Writes figures/fig_eta_transfer_{sphere,bumpy}.{pdf,png} and
results/eta_transfer_table.tex.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle; figstyle.use()

ARMS = [("random", "Random init", "#c2c2c2", "#6f6f6f", None),
        ("transferred", r"Transferred $f^\star_{t-1}$", "#4c72b0", "#2f4a73", None),
        ("warm", "min-STP (warm, converged)", "#9ec1e0", "#2f4a73", "///"),
        ("cold", "min-STP (cold)", "#7a7a7a", "#4a4a4a", None)]


def load(surface):
    d = json.load(open("results/main_eta_%s.json" % surface))
    R = d["rows"]
    E = np.array([r["exact"] for r in R], float)
    rat = {k: np.array([r[k] for r in R], float) / E for k, *_ in ARMS}
    # The training-free floor is per TASK and scored in J_eta, like the bars.
    # An earlier version used a single task-0 number computed under the
    # unperturbed hard-sort cost, which is neither the same functional as the
    # bars nor a constant in these units, since the exact-OT denominator moves
    # along the sequence.
    f = json.load(open("results/floor_eta_%s.json" % surface))
    Ef = np.array([r["exact"] for r in f["rows"]], float)
    floor = (np.array([r["floor"] for r in f["rows"]], float) / Ef).mean(0)
    # and the same-class control: best of 1024 UNTRAINED draws from the MLP
    # class the trained arms come from. This is the control for "do the 1500
    # steps buy transfer, or just the hypothesis class".
    b = json.load(open("results/bestofn_eta_%s.json" % surface))
    Eb = np.array([r["exact"] for r in b["rows"]], float)
    bestofn = (np.array([r["bestofn"] for r in b["rows"]], float) / Eb).mean(0)
    return rat, (floor, bestofn), len(R), E.shape[1]


def figure(surface, title):
    rat, floor, S, T = load(surface)
    ts = np.arange(1, T)
    x = np.arange(len(ts))
    w = 0.20
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for i, (k, lbl, c, ec, hatch) in enumerate(ARMS):
        m = np.nanmean(rat[k][:, 1:], 0)
        sd = np.nanstd(rat[k][:, 1:], 0, ddof=1)
        ax.bar(x + (i - 1.5) * w, m, w, yerr=sd, capsize=2, color=c,
               edgecolor=ec, linewidth=.6, label=lbl, hatch=hatch)
    fl, bo = floor
    ax.plot(x, fl[1:], "--", color="#b03a2e", lw=1.3, zorder=5,
            label="minimum of 1024 random directions")
    ax.plot(x, bo[1:], ":", color="#7d3c98", lw=1.5, zorder=5,
            label="minimum of 1024 untrained slicers")
    ax.set_xticks(x); ax.set_xticklabels(["$t=%d$" % t for t in ts])
    ax.set_ylabel(r"$J_\eta$ / exact OT")
    ax.set_xlabel("drift task")
    ax.set_ylim(bottom=1.5)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.26), columnspacing=1.0, handlelength=1.3)
    ax.grid(axis="y", alpha=.25, lw=.5); ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig("figures/fig_eta_transfer_%s.%s" % (surface, ext),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote figures/fig_eta_transfer_%s.pdf/.png" % surface)
    return rat, floor, S, T


def table():
    lines = []
    for surface, label in (("sphere", r"\emph{Sphere $\mathbb S^2$}"),
                           ("bumpy", r"\emph{Bumpy sphere $\Mh$}")):
        rat, floor, S, T = load(surface)
        lines.append(r"        \multicolumn{8}{l}{%s}\\" % label)
        for k, lbl, *_ in ARMS:
            cells = []
            for t in range(T):
                v = rat[k][:, t]
                if np.all(np.isnan(v)):
                    cells.append(r"\multicolumn{1}{c}{n/a}")
                else:
                    cells.append("%.2f\\,\\tiny$\\pm$%.2f"
                                 % (np.nanmean(v), np.nanstd(v, ddof=1)))
            lines.append("        %s & " % lbl.replace(r"$f^\star_{t-1}$",
                                                       r"$f^\star_{t-1}$")
                         + " & ".join(cells) + r" \\")
        fl, bo = floor
        lines.append("        best of $1024$ directions & "
                     + " & ".join("%.2f" % v for v in fl) + r" \\")
        lines.append("        best of $1024$ untrained slicers & "
                     + " & ".join("%.2f" % v for v in bo) + r" \\")
        lines.append(r"        \midrule")
    open("results/eta_transfer_table.tex", "w").write("\n".join(lines[:-1]) + "\n")
    print("wrote results/eta_transfer_table.tex")


if __name__ == "__main__":
    figure("sphere", r"Sphere $\mathbb{S}^2$")
    figure("bumpy", r"Bumpy sphere $M_h$")
    table()

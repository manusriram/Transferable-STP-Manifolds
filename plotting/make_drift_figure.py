"""
make_drift_figure.py -- figures/fig_slicer_drift.{pdf,png}

The S^2 slicer-drift figure.  Previously this existed only inside
SequenceTransfer-Sphere.ipynb, which computed the per-seed correlation against
the TASK INDEX (`spearmanr(tidx, F[s,1:])`) while labelling the axis with the
Wasserstein drift.  Those agree only when W_2 is monotone in t -- true of the
treatment arm, false of the no-rotation control, whose W_2 is resampling noise.

Here both panels correlate against the actual W_2 drift, and the treatment-vs-
control comparison applies a Fisher-z transform before the Welch test.  Two
normalizations are shown because they disagree in an informative way: the raw
sup-norm is the quantity Theorem transferability actually bounds, and it gives
the stronger separation.
"""

import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

os.makedirs("figures", exist_ok=True)
R = "results/"


def _z(v):
    return np.arctanh(np.clip(v, -0.999, 0.999))


def main():
    d = json.load(open(R + "slicer_drift.json"))
    c = json.load(open(R + "slicer_drift_control.json"))
    W, Wc = np.array(d["w2"]), np.array(c["w2"])

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2))
    panels = [(axes[0], "sup_raw", r"raw $\|f^\star_t-f^\star_0\|_\infty$"),
              (axes[1], "sup", "centered + rescaled")]
    out = {}
    for ax, key, lbl in panels:
        F, Fc = np.array(d[key]), np.array(c[key])
        cols = plt.get_cmap("viridis")(np.linspace(.05, .85, len(F)))
        for s in range(len(F)):
            ax.plot(W[s, 1:], F[s, 1:], "-o", color=cols[s], ms=3.5, lw=1.0,
                    markeredgecolor="k", markeredgewidth=.3, zorder=3,
                    label=f"seed {s}" if ax is axes[0] else None)
        ax.scatter(Wc[:, 1:].ravel(), Fc[:, 1:].ravel(), marker="x", s=18,
                   c="#b8b8b8", lw=.8, zorder=1,
                   label="no-rotation control" if ax is axes[0] else None)

        rm = [stats.spearmanr(W[s, 1:], F[s, 1:]).statistic for s in range(len(F))]
        rc = [stats.spearmanr(Wc[s, 1:], Fc[s, 1:]).statistic for s in range(len(Fc))]
        p = stats.ttest_ind([_z(r) for r in rm], [_z(r) for r in rc],
                            equal_var=False).pvalue
        out[key] = dict(main_rho_bar=float(np.mean(rm)),
                        ctrl_rho_bar=float(np.mean(rc)), welch_p=float(p))

        ax.set_xlabel(r"$W_2(\mu_0,\mu_t)+W_2(\nu_0,\nu_t)$")
        ax.set_ylabel(lbl)
        ax.set_title(rf"{lbl}: $\bar\rho$={np.mean(rm):.2f},  "
                     rf"control $\bar\rho$={np.mean(rc):.2f} ($p$={p:.4f})", fontsize=8)
        ax.grid(alpha=.25, lw=.5); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig("figures/fig_slicer_drift.pdf", bbox_inches="tight")
    fig.savefig("figures/fig_slicer_drift.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/fig_slicer_drift.pdf / .png")
    for k, v in out.items():
        print(f"  {k:8s} main rho={v['main_rho_bar']:+.3f}  "
              f"control rho={v['ctrl_rho_bar']:+.3f}  Welch p={v['welch_p']:.4f}")
    json.dump(out, open(R + "slicer_drift_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()

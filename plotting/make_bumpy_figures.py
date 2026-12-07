"""
make_bumpy_figures.py -- figures + LaTeX for the bumpy-manifold experiment.

  figures/fig_bumpy_tasks.pdf       tasks t of the drift sequence on M_h, with the geodesic OT plan
  figures/fig_bumpy_calibration.pdf h==0 calibration: graph geodesic vs arccos<x,y>
  figures/fig_bumpy_distortion.pdf  Stage 3: ||Phi(x)-Phi(x')|| vs d_g, giving c_Phi / L_Phi
  figures/fig_bumpy_transfer.pdf    Figure 1 analogue: transferability under drift
  figures/fig_bumpy_drift.pdf       Figure 2 analogue: slicer drift vs W_2 drift
  figures/fig_bumpy_ablateK.pdf     ablation over K (if results present)
  results/bumpy_*.tex               numbers for the paper
"""
import json, os, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

R, F = "results/bumpy_", "figures/"
os.makedirs(F, exist_ok=True)
os.makedirs("results", exist_ok=True)

USETEX = shutil.which("latex") is not None
plt.rcParams.update({
    "text.usetex": USETEX, "font.family": "serif", "mathtext.fontset": "cm",
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150,
})
C_RAND, C_TRAN, C_CONV, C_EX = "#c2c2c2", "#4c72b0", "#9ec1e0", "#dd8452"


def load(name):
    p = f"{R}{name}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def _training_free_floor():
    """Best of 1024 random directions, as a multiple of exact OT (stats.json)."""
    p = "results/stats.json"
    if not os.path.exists(p):
        return None
    return json.load(open(p)).get("swgg", {}).get("swgg_1024", {}).get("ratio")


def _save(fig, name):
    fig.savefig(F + name + ".pdf", bbox_inches="tight")
    fig.savefig(F + name + ".png", bbox_inches="tight", dpi=190)
    plt.close(fig)
    print("wrote", F + name + ".pdf/.png")


# ----------------------------------------------------------------- manifold
def fig_manifold(seed=0, task_ids=(0, 3, 6)):
    import bumpy_experiment as BE
    import ot as pot
    g = BE.build_geometry(seed=seed, verbose=False)
    rng = np.random.default_rng(seed)
    tasks = BE.manifold_tasks(g, n=256, T=7, rng=rng)
    P = g.X  # (N,3) cloud pushed onto M_h

    fig = plt.figure(figsize=(11, 3.6))
    for col, t in enumerate(task_ids):
        ix, iy = tasks[t]
        M = g.geo_block(ix, iy) ** 2
        a = np.ones(len(ix)) / len(ix)
        plan = pot.emd(a, a, M)
        cost = float((plan * M).sum())
        ax = fig.add_subplot(1, 3, col + 1, projection="3d")
        sub = rng.choice(len(P), 6000, replace=False)
        ax.scatter(P[sub, 0], P[sub, 1], P[sub, 2], s=.6, c="#dcdcdc",
                   alpha=.35, linewidth=0, zorder=0)
        ij = np.argwhere(plan > 1e-9)
        for i, j in ij[:1500]:
            s_, e_ = P[ix[i]], P[iy[j]]
            ax.plot([s_[0], e_[0]], [s_[1], e_[1]], [s_[2], e_[2]],
                    c="gray", alpha=.30, lw=.25, zorder=1)
        ax.scatter(*P[ix].T, s=7, c="tab:red", label="source", zorder=3)
        ax.scatter(*P[iy].T, s=7, c="tab:green", label="target", zorder=3)
        ax.set_title(rf"$t={t}$,  $W_2^2$={cost:.3f}", fontsize=9)
        ax.set_axis_off()
        lim = np.abs(P).max() * .78
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
        try: ax.set_box_aspect((1, 1, 1))
        except Exception: pass
        if col == 0:
            ax.legend(loc="upper left", fontsize=7, frameon=False)
    fig.tight_layout()
    _save(fig, "fig_bumpy_tasks")


# -------------------------------------------------------------- calibration
def fig_calibration():
    cal = load("calibration")
    if cal is None: return
    med = np.mean([c["rel_median"] for c in cal])
    p95 = np.mean([c["rel_p95"] for c in cal])
    mx = np.mean([c["rel_max"] for c in cal])
    rat = np.mean([c["ratio_mean"] for c in cal])
    og = np.mean([c["ot_graph"] for c in cal]); ot_ = np.mean([c["ot_true"] for c in cal])
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    x = np.arange(len(cal))
    ax.bar(x - .2, [c["rel_median"] * 100 for c in cal], .38, color=C_TRAN, label="median")
    ax.bar(x + .2, [c["rel_p95"] * 100 for c in cal], .38, color=C_EX, label="95th pct")
    ax.set_xticks(x); ax.set_xticklabels([f"seed {c['seed']}" for c in cal])
    ax.set_ylabel(r"rel.\ error vs $\arccos\langle x,y\rangle$ (\%)" if USETEX
                  else "rel. error vs arccos (%)")
    ax.set_title(rf"$h\equiv0$ calibration (max {mx*100:.1f}\%)" if USETEX
                 else f"h=0 calibration (max {mx*100:.1f}%)", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(axis="y", alpha=.25, lw=.5); ax.set_axisbelow(True)
    fig.tight_layout(); _save(fig, "fig_bumpy_calibration")

    open(f"{R}calibration.tex", "w").write(
        f"At $h\\equiv0$ the graph geodesic reproduces $\\arccos\\langle x,y\\rangle$ with "
        f"median relative error {med*100:.1f}\\% (95th percentile {p95*100:.1f}\\%, max "
        f"{mx*100:.1f}\\%), a mean overestimate of {(rat-1)*100:.1f}\\% from path zigzag, "
        f"and the induced exact-OT cost differs by {abs(og-ot_)/ot_*100:.1f}\\%.\n")
    print(f"wrote {R}calibration.tex")


# --------------------------------------------------------------- distortion
def fig_distortion():
    d = load("distortion")
    if d is None: return
    dg, dphi = np.asarray(d["dg"]), np.asarray(d["dphi"])
    c, L = d["c_phi"], d["L_phi"]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    sub = np.random.default_rng(0).choice(len(dg), min(6000, len(dg)), replace=False)
    ax.scatter(dg[sub], dphi[sub], s=2, c=C_TRAN, alpha=.18, linewidth=0)
    xs = np.linspace(0, dg.max(), 50)
    ax.plot(xs, c * xs, color="#c44e52", lw=1.2, label=rf"$c_\Phi={c:.3f}$")
    ax.plot(xs, L * xs, color="#55a868", lw=1.2, label=rf"$L_\Phi={L:.3f}$")
    ax.set_xlabel(r"geodesic distance $d_g(x,x')$")
    ax.set_ylabel(r"$\|\Phi(x)-\Phi(x')\|$")
    ax.set_title(rf"distortion $L_\Phi/c_\Phi={d['distortion']:.2f}$ "
                 rf"($K={d['Kf']}$)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=.25, lw=.5); ax.set_axisbelow(True)
    fig.tight_layout(); _save(fig, "fig_bumpy_distortion")

    con = load("constants")
    if con:
        rows = "\n".join(
            f"        {r['Kf']} & {r['t_ratio']:g} & {r['c_phi']:.3f} & "
            f"{r['L_phi']:.3f} & {r['distortion']:.2f} \\\\" for r in con)
        open(f"{R}constants.tex", "w").write(rows + "\n")
        print(f"wrote {R}constants.tex")


# ----------------------------------------------------------------- transfer
def _bars(ax, m, s, x, w, off, color, label, hatch=None):
    ax.bar(x + off, m, w, yerr=s, capsize=2, color=color, edgecolor="#444",
           linewidth=.6, hatch=hatch, label=label)


def fig_transfer(res=None, name="fig_bumpy_transfer", title=None,
                 floor_ratio=None, floor_label=None):
    """floor_ratio draws the best TRAINING-FREE slicer as a reference line.

    Without it the only comparator in the figure is an untrained MLP at
    2.7-3.2x exact OT, which is the weakest baseline the paper measures; the
    best of 1024 random directions reaches 2.13x for 22 ms of work, and that
    is the line a sliced-OT reader will want the transferred slicer judged
    against.
    """
    r = res or load("transfer")
    if r is None: return None
    RD, TR = np.array(r["random"]), np.array(r["transferred"])
    EX, CV = np.array(r["exact"]), np.array(r["final"])
    T = RD.shape[1]
    mt = np.full(T, np.nan); st = np.full(T, np.nan)
    mt[1:], st[1:] = TR[:, 1:].mean(0), TR[:, 1:].std(0, ddof=1)
    ts = np.arange(1, T); x = np.arange(len(ts)); w = .21
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    _bars(ax, RD.mean(0)[1:], RD.std(0, ddof=1)[1:], x, w, -2*w, C_RAND, "Random init")
    _bars(ax, mt[1:], st[1:], x, w, -1*w, C_TRAN, r"Transferred $f^\star_{t-1}$")
    if r.get("cold"):
        CO = np.array(r["cold"], float)
        _bars(ax, CO.mean(0)[1:], CO.std(0, ddof=1)[1:], x, w, 1*w, "#7a7a7a",
              "min-STP (cold start)")
    _bars(ax, CV.mean(0)[1:], CV.std(0, ddof=1)[1:], x, w, 0*w, C_CONV,
          "min-STP, converged on $t$", hatch="///")
    _bars(ax, EX.mean(0)[1:], EX.std(0, ddof=1)[1:], x, w, 2*w, C_EX, "Exact OT")
    if floor_ratio is not None:
        ax.plot(x, floor_ratio * EX.mean(0)[1:], "--", color="#b03a2e", lw=1.2,
                zorder=5, label=floor_label or
                rf"best of $1024$ random directions (${floor_ratio:.2f}\times$)")
    ax.set_xticks(x); ax.set_xticklabels([f"$t={t}$" for t in ts])
    ax.set_ylabel(r"initial transport cost $\langle \pi_f, d_g^2\rangle$")
    ax.set_xlabel("Task")
    if title: ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.28), columnspacing=1.0, handlelength=1.3)
    ax.grid(axis="y", alpha=.25, lw=.5); ax.set_axisbelow(True)
    fig.tight_layout(); _save(fig, name)

    def row(lbl, m, s, skip0=False):
        cells = [r"\multicolumn{1}{c}{n/a}" if (skip0 and i == 0)
                 else f"{m[i]:.3f}\\,\\tiny$\\pm${s[i]:.3f}" for i in range(T)]
        return f"        {lbl} & " + " & ".join(cells) + r" \\"
    open(f"{R}transfer_table.tex", "w").write("\n".join([
        row("Random", RD.mean(0), RD.std(0, ddof=1)),
        row("Transferred", mt, st, skip0=True),
        row("min-STP (warm, converged)", CV.mean(0), CV.std(0, ddof=1))]
        + ([row("min-STP (cold start, converged)",
                np.array(r["cold"], float).mean(0),
                np.array(r["cold"], float).std(0, ddof=1))] if r.get("cold") else [])
        + [row("Exact OT", EX.mean(0), EX.std(0, ddof=1))]) + "\n")
    print(f"wrote {R}transfer_table.tex")
    return r


# -------------------------------------------------------------------- drift
def fig_drift():
    d, c = load("drift"), load("drift_control")
    if d is None: return
    W = np.array(d["w2"])
    T = W.shape[1]; t = np.arange(1, T)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2))
    for ax, key, lbl in [(axes[0], "sup_center", "center only (spec)"),
                         (axes[1], "sup_std", "center + rescale")]:
        Fm = np.array(d[key])
        cols = plt.get_cmap("viridis")(np.linspace(.05, .85, len(Fm)))
        for s in range(len(Fm)):
            ax.plot(W[s, 1:], Fm[s, 1:], "-o", color=cols[s], ms=3.5, lw=1.0,
                    markeredgecolor="k", markeredgewidth=.3, zorder=3,
                    label=f"seed {s}" if ax is axes[0] else None)
        # Correlate the slicer drift against the ACTUAL W_2 drift, which is what
        # the axis and the text claim.  Correlating against the task index
        # np.arange(1,T) coincides with this only when W_2 is monotone in t --
        # true of the treatment arm, false of the control, whose W_2 is
        # resampling noise.  Using the index therefore measured elapsed
        # optimization in the control, which is the confound the control exists
        # to rule out.
        rho = np.mean([stats.spearmanr(W[s, 1:], Fm[s, 1:]).statistic
                       for s in range(len(Fm))])
        sub = ""
        if c is not None:
            Fc = np.array(c[key]); Wc = np.array(c["w2"])
            ax.scatter(Wc[:, 1:].ravel(), Fc[:, 1:].ravel(), marker="x", s=18,
                       c="#b8b8b8", lw=.8, zorder=1,
                       label="no-rotation control" if ax is axes[0] else None)
            rc = np.mean([stats.spearmanr(Wc[s, 1:], Fc[s, 1:]).statistic
                          for s in range(len(Fc))])
            p = stats.ttest_ind(
                [np.arctanh(np.clip(stats.spearmanr(W[s, 1:], Fm[s, 1:]).statistic, -.999, .999))
                 for s in range(len(Fm))],
                [np.arctanh(np.clip(stats.spearmanr(Wc[s, 1:], Fc[s, 1:]).statistic, -.999, .999))
                 for s in range(len(Fc))],
                equal_var=False).pvalue          # Fisher-z before the Welch test
            sub = rf",  control $\bar\rho$={rc:.2f} ($p$={p:.2f})"
        ax.set_xlabel(r"$W_2(\mu_0,\mu_t)+W_2(\nu_0,\nu_t)$")
        ax.set_ylabel(r"$\|f^\star_t-f^\star_0\|_\infty$")
        ax.set_title(rf"{lbl}: $\bar\rho$={rho:.2f}{sub}", fontsize=8)
        ax.grid(alpha=.25, lw=.5); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
    fig.tight_layout(); _save(fig, "fig_bumpy_drift")


# ----------------------------------------------------------------- ablate K
def fig_ablateK():
    A = load("ablateK")
    if A is None: return
    Ks = sorted(A, key=int)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    cols = plt.get_cmap("viridis")(np.linspace(.1, .8, len(Ks)))
    for i, K in enumerate(Ks):
        r = A[K]
        TR, EX = np.array(r["transferred"]), np.array(r["exact"])
        ratio = TR[:, 1:] / EX[:, 1:]
        ax.errorbar(np.arange(1, TR.shape[1]), ratio.mean(0), yerr=ratio.std(0, ddof=1),
                    marker="o", ms=4, lw=1.1, capsize=2, color=cols[i],
                    label=rf"$K={K}$")
    ax.axhline(1.0, color="#888", lw=.8, ls="--")
    ax.set_xlabel("drift task $t$")
    ax.set_ylabel(r"transferred cost / exact OT")
    ax.set_title("transferred-init quality vs feature-map dimension", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.25, lw=.5); ax.set_axisbelow(True)
    fig.tight_layout(); _save(fig, "fig_bumpy_ablateK")


# --------------------------------------------------------------- tex helpers
def tex_calibration():
    p = f"{R}calibration.tex"
    return open(p).read() if os.path.exists(p) else "(run fig_calibration first)"


def tex_constants():
    con = load("constants")
    if con is None:
        return "(no constants results)"
    head = "  K   t_ratio   c_Phi   L_Phi   L/c"
    body = "\n".join(f"{r['Kf']:3d} {r['t_ratio']:>8g} {r['c_phi']:8.3f} "
                      f"{r['L_phi']:7.3f} {r['distortion']:7.2f}" for r in con)
    return head + "\n" + body


def tex_transfer():
    p = f"{R}transfer_table.tex"
    return open(p).read() if os.path.exists(p) else "(run fig_transfer first)"


def tex_ablateK():
    A = load("ablateK")
    if A is None:
        return "(no ablateK results)"
    out = ["  K   mean transferred/exact   transferred<random"]
    for K in sorted(A, key=int):
        r = A[K]
        TR, EX, RD = (np.array(r[k]) for k in ("transferred", "exact", "random"))
        ratio = (TR[:, 1:] / EX[:, 1:]).mean()
        wins = int((RD[:, 1:] > TR[:, 1:]).sum()); tot = RD[:, 1:].size
        pv = stats.ttest_rel(RD[:, 1:].ravel(), TR[:, 1:].ravel()).pvalue
        out.append(f"{int(K):3d} {ratio:22.2f}   {wins:2d}/{tot}   (p={pv:.1e})")
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["calib", "distortion", "transfer", "drift", "ablateK", "manifold"]
    if "calib" in which: fig_calibration()
    if "distortion" in which: fig_distortion()
    if "transfer" in which:
        fig_transfer(floor_ratio=_training_free_floor())
    if "drift" in which: fig_drift()
    if "ablateK" in which: fig_ablateK()
    if "manifold" in which: fig_manifold()

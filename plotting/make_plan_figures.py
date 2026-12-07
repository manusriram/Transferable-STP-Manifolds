"""
make_plan_figures.py -- figures/fig_sliced_plans.{pdf,png} and figures/fig_bumpy_plans.{pdf,png}

Regenerates both plan figures FROM THE REPORTED PROTOCOL.  The previous versions
came from a notebook that used `default_rng(0)` -- not one of the experiment's
seeds, which are 1000+s -- and trained a fresh slicer independently for each
displayed task, rather than continuing the warm-started chain of Algorithm 1.
The costs it displayed therefore did not correspond to any reported run.

Here the chain is run exactly as in transfer_experiment.run / bumpy_experiment.
run_transfer for a single seed, and the displayed tasks are read off that chain,
so the printed costs are the seed-0 entries of the per-task cost table.

Usage:  python3 run.py plotting/make_plan_figures.py [--seed 0] [--epochs 1500]
"""

import argparse, copy, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ot as pot
import torch

import sphere_utils as S
import transfer_experiment as TE
import bumpy_experiment as BE

os.makedirs("figures", exist_ok=True)
TASKS = (0, 3, 6)


def _save(fig, name):
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf / .png")


# ------------------------------------------------------------------ sphere
def sphere_plans(seed=0, n=256, T=7, epochs=1500, p=2):
    """Warm-started chain on S^2, exactly as transfer_experiment.run does it."""
    np.random.seed(1000 + seed); torch.manual_seed(1000 + seed)
    rng = np.random.default_rng(1000 + seed)
    tasks = TE.make_tasks(n=n, T=T, rng=rng)

    model = TE.new_slicer()
    keep = {}
    for t, (X, Y) in enumerate(tasks):
        model, _, final = TE.train_slicer(model, X, Y, epochs=epochs, p=p)
        if t in TASKS:
            Xt = torch.tensor(X, dtype=torch.float32, device=TE.DEVICE)
            Yt = torch.tensor(Y, dtype=torch.float32, device=TE.DEVICE)
            Mt = torch.tensor(TE.cost_matrix(X, Y, p), dtype=torch.float32, device=TE.DEVICE)
            a = torch.ones(n, device=TE.DEVICE) / n
            sliced_cost, plan = TE.stp_cost(model, Xt, Yt, Mt, a, a, return_plan=True)
            M = TE.cost_matrix(X, Y, p)
            an = np.ones(n) / n
            Pex = pot.emd(an, an, M)
            keep[t] = dict(X=X, Y=Y, M=M, Pex=Pex, exact=float((Pex * M).sum()),
                           Psl=np.asarray(plan.cpu()), sliced=float(sliced_cost))
        print(f"  S^2 task {t}: converged {final:.4f}")

    fig = plt.figure(figsize=(11.5, 7.0))
    for col, t in enumerate(TASKS):
        d = keep[t]
        for row, (P, cost, lbl) in enumerate(
                [(d["Pex"], d["exact"], "exact OT"),
                 (d["Psl"], d["sliced"], "sliced plan")]):
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            S.planner_sphere(d["X"], d["Y"], P, ax=ax,
                             title=rf"$t={t}$, {lbl}: {cost:.3f}")
            try:
                ax.get_legend().remove()
            except Exception:
                pass
            ax.title.set_size(9)
    fig.tight_layout()
    _save(fig, "fig_sliced_plans")
    return {str(t): dict(exact=keep[t]["exact"], sliced=keep[t]["sliced"]) for t in TASKS}


# ------------------------------------------------------------------- bumpy
def bumpy_plans(seed=0, n=256, T=7, epochs=1500, Kf=8, t_ratio=0.05,
                N=20000, k=16, p=2):
    """Warm-started chain on M_h, exactly as bumpy_experiment.run_transfer does it."""
    np.random.seed(BE.SEED0 + seed); torch.manual_seed(BE.SEED0 + seed)
    g = BE.build_geometry(seed, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
    rng = np.random.default_rng(BE.SEED0 + seed)
    tasks = BE.manifold_tasks(g, n=n, T=T, rng=rng)

    model = BE.new_slicer_phi(Kf)
    keep = {}
    for t, (ix, iy) in enumerate(tasks):
        FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
        model, final = BE.train_slicer_M(model, FX, FY, Mt, epochs=epochs,
                                         eta=0.0, seed=BE.SEED0 + seed)
        if t in TASKS:
            sliced_cost, plan = TE.stp_cost(model, FX, FY, Mt, a, a, return_plan=True)
            an = np.ones(len(ix)) / len(ix)
            Pex = pot.emd(an, an, M)
            keep[t] = dict(ix=ix, iy=iy, Pex=Pex, exact=float((Pex * M).sum()),
                           Psl=np.asarray(plan.cpu()), sliced=float(sliced_cost))
        print(f"  M_h task {t}: converged {final:.4f}")

    P = g.X
    sub = np.random.default_rng(0).choice(len(P), 6000, replace=False)
    fig = plt.figure(figsize=(11.5, 7.0))
    for col, t in enumerate(TASKS):
        d = keep[t]
        for row, (plan, cost, lbl) in enumerate(
                [(d["Pex"], d["exact"], "exact OT"),
                 (d["Psl"], d["sliced"], "sliced plan")]):
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            ax.scatter(P[sub, 0], P[sub, 1], P[sub, 2], s=.6, c="#dcdcdc",
                       alpha=.35, linewidth=0, zorder=0)
            ij = np.argwhere(plan > 1e-9)
            for i, j in ij[:1500]:
                s_, e_ = P[d["ix"][i]], P[d["iy"][j]]
                ax.plot([s_[0], e_[0]], [s_[1], e_[1]], [s_[2], e_[2]],
                        c="gray", alpha=.30, lw=.25, zorder=1)
            ax.scatter(*P[d["ix"]].T, s=7, c="tab:red", zorder=3)
            ax.scatter(*P[d["iy"]].T, s=7, c="tab:green", zorder=3)
            ax.set_title(rf"$t={t}$, {lbl}: {cost:.3f}", fontsize=9)
            ax.set_axis_off()
            lim = np.abs(P).max() * .78
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            try:
                ax.set_box_aspect((1, 1, 1))
            except Exception:
                pass
    fig.tight_layout()
    _save(fig, "fig_bumpy_plans")
    return {str(t): dict(exact=keep[t]["exact"], sliced=keep[t]["sliced"]) for t in TASKS}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1500)
    a = ap.parse_args()
    out = dict(seed=a.seed, epochs=a.epochs,
               sphere=sphere_plans(seed=a.seed, epochs=a.epochs),
               bumpy=bumpy_plans(seed=a.seed, epochs=a.epochs))
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/plan_figures.json", "w"), indent=1)
    print("wrote results/plan_figures.json")

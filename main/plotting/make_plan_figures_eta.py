"""
make_plan_figures_eta.py -- the induced sliced plans at eta = 0.1.

At eta > 0 the object the construction produces is not a permutation but the
barycentre gamma-bar = E_xi[gamma_{eta,xi}] of Definition `perturbed-slicer-objective`,
so that is what is drawn: each source atom sends mass to several targets, and a
segment's opacity is proportional to the mass it carries.  The reported cost is
J_eta = <gamma-bar, M>, directly comparable with Table `tab:costs`.

Everything else matches run_main_eta.py: the unit-range slicer class, kappa = 200,
eta = 0.1, and the same warm-started chain.
"""
import argparse, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ot as pot
import torch

import sphere_utils as S
import transfer_experiment as TE
import bumpy_experiment as BE
from run_eta_design import UnitRange, train, ETA
from run_main_eta import KAPPA

TASKS = (0, 3, 6)
N_MC_PLAN = 400


def _slicer(dim):
    net = TE.new_slicer() if dim == 3 else BE.new_slicer_phi(dim)
    return UnitRange(net).to(TE.DEVICE)


def barycentre(model, FX, FY, Kf, eta=ETA, n_mc=N_MC_PLAN, seed=0):
    """gamma-bar = E_xi[gamma_{eta,xi}] on n atoms, as an n x n coupling."""
    gen = torch.Generator().manual_seed(seed)
    if hasattr(model, "bind"):
        model.bind(torch.cat([FX, FY], 0))
    with torch.no_grad():
        f0x, f0y = model(FX).squeeze(), model(FY).squeeze()
    n = FX.shape[0]
    P = np.zeros((n, n))
    for _ in range(n_mc):
        xi = BE._laplace_xi(Kf, gen).to(FX.device)
        gx = (f0x + eta * (FX @ xi)).cpu().numpy()
        gy = (f0y + eta * (FY @ xi)).cpu().numpy()
        P[np.argsort(gx), np.argsort(gy)] += 1.0 / n
    return P / n_mc


def _segments(ax, A, B, plan, top=4):
    """Draw the coupling.

    The barycentre spreads each source atom's mass over many targets, so
    drawing every positive entry gives a grey haze.  We keep the `top` heaviest
    destinations per source -- which carry most of its mass -- and set opacity
    and width from the mass carried, so the structure of the coupling is visible
    and the softness still reads.
    """
    n = plan.shape[0]
    rows = np.argsort(-plan, axis=1)[:, :top]
    w = np.take_along_axis(plan, rows, axis=1)
    wmax = w.max() if w.size else 1.0
    for i in range(n):
        for c in range(rows.shape[1]):
            m = w[i, c]
            if m <= 0.02 / n:              # negligible mass, skip
                continue
            j = rows[i, c]
            s_, e_ = A[i], B[j]
            r = float(m / wmax)
            ax.plot([s_[0], e_[0]], [s_[1], e_[1]], [s_[2], e_[2]],
                    c="gray", alpha=float(0.12 + 0.55 * r),
                    lw=float(0.20 + 0.45 * r), zorder=1)


def sphere(seed=0, n=256, T=7, epochs=1500, p=2):
    np.random.seed(1000 + seed); torch.manual_seed(1000 + seed)
    rng = np.random.default_rng(1000 + seed)
    tasks = TE.make_tasks(n=n, T=T, rng=rng)
    model, keep = _slicer(3), {}
    for t, (X, Y) in enumerate(tasks):
        Xt = torch.tensor(X, dtype=torch.float32, device=TE.DEVICE)
        Yt = torch.tensor(Y, dtype=torch.float32, device=TE.DEVICE)
        M = TE.cost_matrix(X, Y, p)
        Mt = torch.tensor(M, dtype=torch.float32, device=TE.DEVICE)
        model = train(model, Xt, Yt, Mt, epochs=epochs, kappa=KAPPA,
                      eta=ETA, seed=1000 + seed, Kf=3)
        if t in TASKS:
            Pb = barycentre(model, Xt, Yt, Kf=3, seed=1000 + seed + t)
            an = np.ones(n) / n
            Pex = pot.emd(an, an, M)
            keep[t] = dict(X=X, Y=Y, Pex=Pex, exact=float((Pex * M).sum()),
                           Psl=Pb, sliced=float((Pb * M).sum()))
        print(f"  S^2 task {t} done", flush=True)

    fig = plt.figure(figsize=(11.5, 7.0))
    for col, t in enumerate(TASKS):
        d = keep[t]
        for row, (P_, c_, lbl) in enumerate([(d["Pex"], d["exact"], "exact OT"),
                                             (d["Psl"], d["sliced"], r"$J_\eta$")]):
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            S.planner_sphere(d["X"], d["Y"], P_ if row == 0 else np.zeros_like(P_),
                             ax=ax, title=rf"$t={t}$, {lbl}: {c_:.3f}")
            if row == 1:
                _segments(ax, d["X"], d["Y"], P_)
            try: ax.get_legend().remove()
            except Exception: pass
            ax.title.set_size(9)
    fig.tight_layout()
    np.savez_compressed("results/plan_arrays_sphere.npz",
                        **{f"{k}_{t}": keep[t][k] for t in TASKS
                           for k in ("X", "Y", "Pex", "Psl")})
    fig.savefig("figures/fig_sliced_plans.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote figures/fig_sliced_plans.png")
    return {str(t): dict(exact=keep[t]["exact"], sliced=keep[t]["sliced"]) for t in TASKS}


def bumpy(seed=0, n=256, T=7, epochs=1500, Kf=8, N=20000, k=16, p=2):
    np.random.seed(BE.SEED0 + seed); torch.manual_seed(BE.SEED0 + seed)
    g = BE.build_geometry(seed, N=N, k=k, Kf=Kf, t_ratio=0.05)
    rng = np.random.default_rng(BE.SEED0 + seed)
    tasks = BE.manifold_tasks(g, n=n, T=T, rng=rng)
    model, keep = _slicer(Kf), {}
    for t, (ix, iy) in enumerate(tasks):
        FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
        model = train(model, FX, FY, Mt, epochs=epochs, kappa=KAPPA,
                      eta=ETA, seed=BE.SEED0 + seed, Kf=Kf)
        if t in TASKS:
            Pb = barycentre(model, FX, FY, Kf=Kf, seed=BE.SEED0 + seed + t)
            an = np.ones(len(ix)) / len(ix)
            Pex = pot.emd(an, an, M)
            keep[t] = dict(ix=ix, iy=iy, Pex=Pex, exact=float((Pex * M).sum()),
                           Psl=Pb, sliced=float((Pb * M).sum()))
        print(f"  M_h task {t} done", flush=True)

    P = g.X
    sub = np.random.default_rng(0).choice(len(P), 6000, replace=False)
    fig = plt.figure(figsize=(11.5, 7.0))
    for col, t in enumerate(TASKS):
        d = keep[t]
        for row, (pl, c_, lbl) in enumerate([(d["Pex"], d["exact"], "exact OT"),
                                             (d["Psl"], d["sliced"], r"$J_\eta$")]):
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            ax.scatter(P[sub, 0], P[sub, 1], P[sub, 2], s=.6, c="#dcdcdc",
                       alpha=.35, linewidth=0, zorder=0)
            _segments(ax, P[d["ix"]], P[d["iy"]], pl)
            ax.scatter(*P[d["ix"]].T, s=7, c="tab:red", zorder=3)
            ax.scatter(*P[d["iy"]].T, s=7, c="tab:green", zorder=3)
            ax.set_title(rf"$t={t}$, {lbl}: {c_:.3f}", fontsize=9)
            ax.set_axis_off()
            lim = np.abs(P).max() * .78
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            try: ax.set_box_aspect((1, 1, 1))
            except Exception: pass
    fig.tight_layout()
    np.savez_compressed("results/plan_arrays_bumpy.npz", cloud=P,
                        **{f"{k}_{t}": keep[t][k] for t in TASKS
                           for k in ("ix", "iy", "Pex", "Psl")})
    fig.savefig("figures/fig_bumpy_plans.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote figures/fig_bumpy_plans.png")
    return {str(t): dict(exact=keep[t]["exact"], sliced=keep[t]["sliced"]) for t in TASKS}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--which", default="both")
    a = ap.parse_args()
    out = {}
    if a.which in ("both", "sphere"): out["sphere"] = sphere(a.seed, epochs=a.epochs)
    if a.which in ("both", "bumpy"):  out["bumpy"]  = bumpy(a.seed, epochs=a.epochs)
    json.dump(out, open("results/plan_figures_eta.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

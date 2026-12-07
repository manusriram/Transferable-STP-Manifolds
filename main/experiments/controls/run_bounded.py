"""
run_bounded.py -- the experiments that need a slicer with a fixed output scale,
plus the training-free sliced baseline.

Three stages, all writing to results/:

  drift    slicer drift with |f| <= B, so ||f*_t - f*_0||_inf is a fraction of B
           and the comparison against the no-rotation control is in the units
           Theorem `transferability` states. Main and control, both surfaces.

  etabias  |J_eta - STP| against eta with the bounded slicer, over an eta range
           reaching far enough below delta_f / (c_+ diam) that the bound of
           Theorem `quant-consistency` can become active. Reports the bound
           alongside the measurement at every eta.

  swgg     min-SWGG and the single-coordinate slice across the task sequence,
           with wall clock, against the trained slicer and exact OT.

Usage:  python3 run.py experiments/controls/run_bounded.py --stage all --seeds 5 --epochs 1500 --B 1.0
"""

import argparse, copy, json, os, time
import numpy as np
import torch

import transfer_experiment as TE
import bumpy_experiment as BE
import sphere_utils as S
from bounded_slicer import BoundedSlicer, empirical_lipschitz, value_separation
import sliced_baselines as SB

DEVICE = TE.DEVICE
SEED0 = BE.SEED0
R = "results/"


def _bounded(in_dim, B):
    return BoundedSlicer(in_dim, B=B).to(DEVICE)


# ------------------------------------------------------------------ drift
def drift_sphere(seeds=5, T=7, n=256, epochs=1500, deg=10.0, kappa0=60.0,
                 kappa1=40.0, B=1.0, m_grid=4096, p=2, verbose=True):
    G = torch.tensor(TE.fibonacci_sphere(m_grid), dtype=torch.float32, device=DEVICE)
    out = {"w2": [], "sup": [], "sup_rel": [], "lip": [],
           "config": dict(seeds=seeds, T=T, n=n, epochs=epochs, deg_per_task=deg,
                          kappa0=kappa0, kappa1=kappa1, B=B, m_grid=m_grid, p=p,
                          slicer="bounded")}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(1000 + s); torch.manual_seed(1000 + s)
        rng = np.random.default_rng(1000 + s)
        tasks = TE.make_tasks(n=n, T=T, deg_per_task=deg, kappa0=kappa0,
                              kappa1=kappa1, rng=rng)
        X0, Y0 = tasks[0]
        model = _bounded(3, B)
        w2_row, vecs, lips = [], [], []
        for t, (X, Y) in enumerate(tasks):
            model, _, _ = TE.train_slicer(model, X, Y, epochs=epochs, p=p)
            with torch.no_grad():
                vecs.append(model(G).squeeze().cpu().numpy())
            w2_row.append(TE.w2_drift(X0, X) + TE.w2_drift(Y0, Y))
            Gn = G.cpu().numpy()
            idx = np.random.default_rng(0).integers(0, len(Gn), 4000)
            jdx = np.random.default_rng(1).integers(0, len(Gn), 4000)
            d = np.arccos(np.clip((Gn[idx] * Gn[jdx]).sum(1), -1, 1))
            with torch.no_grad():
                v = model(G).squeeze().cpu().numpy()
            ok = d > 1e-6
            lips.append(float(np.max(np.abs(v[idx] - v[jdx])[ok] / d[ok])))
        v0 = vecs[0]
        out["w2"].append(w2_row)
        out["sup"].append([float(np.abs(v - v0).max()) for v in vecs])
        out["sup_rel"].append([float(np.abs(v - v0).max() / B) for v in vecs])
        out["lip"].append(lips)
        if verbose:
            print(f"  S2 seed {s}: {time.time()-t0:.0f}s sup/B="
                  f"{np.round(out['sup_rel'][-1], 3)} Lip<={max(lips):.2f}")
    return out


def drift_bumpy(seeds=5, T=7, n=256, epochs=1500, deg=10.0, kappa0=60.0,
                kappa1=40.0, B=1.0, Kf=8, t_ratio=0.05, N=20000, k=16,
                m_eval=4096, p=2, verbose=True):
    out = {"w2": [], "sup": [], "sup_rel": [], "lip": [],
           "config": dict(seeds=seeds, T=T, n=n, epochs=epochs, deg_per_task=deg,
                          kappa0=kappa0, kappa1=kappa1, B=B, Kf=Kf,
                          t_ratio=t_ratio, N=N, k=k, m_eval=m_eval, p=p,
                          slicer="bounded")}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = BE.build_geometry(s, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
        rng = np.random.default_rng(SEED0 + s)
        tasks = BE.manifold_tasks(g, n=n, T=T, deg=deg, kappa0=kappa0,
                                  kappa1=kappa1, rng=rng)
        ix0, iy0 = tasks[0]
        DX0, DY0 = g.geo_from(ix0), g.geo_from(iy0)
        ev = np.random.default_rng(SEED0 + s).choice(g.N, m_eval, replace=False)
        Fev = torch.tensor(g.Phi[ev], dtype=torch.float32, device=DEVICE)
        Dev = g.geo_from(ev)[:, ev]
        model = _bounded(Kf, B)
        w2_row, vecs, lips = [], [], []
        for t, (ix, iy) in enumerate(tasks):
            FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
            model, _ = BE.train_slicer_M(model, FX, FY, Mt, epochs=epochs,
                                         eta=0.0, seed=SEED0 + s)
            with torch.no_grad():
                vecs.append(model(Fev).squeeze().cpu().numpy())
            w2_row.append(BE.w2_geo(g, ix0, ix, DX0) + BE.w2_geo(g, iy0, iy, DY0))
            lips.append(empirical_lipschitz(model, Fev, Dev, n_pairs=8000))
        v0 = vecs[0]
        out["w2"].append(w2_row)
        out["sup"].append([float(np.abs(v - v0).max()) for v in vecs])
        out["sup_rel"].append([float(np.abs(v - v0).max() / B) for v in vecs])
        out["lip"].append(lips)
        if verbose:
            print(f"  Mh seed {s}: {time.time()-t0:.0f}s sup/B="
                  f"{np.round(out['sup_rel'][-1], 3)} Lip<={max(lips):.2f}")
    return out


# ---------------------------------------------------------------- etabias
def eta_bias_bounded(seed=0, T=3, n=256, epochs=1500, Kf=8, t_ratio=0.05,
                     N=20000, k=16, p=2, B=1.0, n_mc=200, verbose=True,
                     etas=(0.0, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)):
    """Bias against eta with |f| <= B, and the Thm. quant-consistency bound at each eta."""
    np.random.seed(SEED0 + seed); torch.manual_seed(SEED0 + seed)
    g = BE.build_geometry(seed, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
    rng = np.random.default_rng(SEED0 + seed)
    tasks = BE.manifold_tasks(g, n=n, T=T, rng=rng)
    gen = torch.Generator().manual_seed(SEED0 + seed)
    diam = float(np.pi)
    rows = []
    for t, (ix, iy) in enumerate(tasks):
        FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
        model, _ = BE.train_slicer_M(_bounded(Kf, B), FX, FY, Mt,
                                      epochs=epochs, eta=0.0, seed=SEED0 + seed)
        # Evaluate in float64. In float32 the slicer values on the atoms are
        # separated by only a few ulp, so the ORDERING that defines the lifted
        # plan -- and hence the measured bias -- cannot be resolved below about
        # 1e-7, which is larger than the bound at every eta where the bound is
        # active. The bias would then sit at a constant float32 residual and be
        # mistaken for a real value.
        model = model.double()
        FX64, FY64 = FX.double(), FY.double()
        M64 = M.astype(np.float64)
        delta_f = value_separation(model, FX64, FY64)
        with torch.no_grad():
            f0x = model(FX64).squeeze(); f0y = model(FY64).squeeze()
        stp = float(M64[np.argsort(f0x.cpu().numpy()),
                        np.argsort(f0y.cpu().numpy())].mean())
        # eta below which the bound of Thm. quant-consistency is active at all:
        #   2 diam^p (n-1) exp(-delta_f/(eta c_+ diam)) < diam^p
        c_plus0 = 1.426
        eta_star = delta_f / (np.log(2 * (n - 1)) * c_plus0 * diam)
        # measurement floor: the residual at eta = 0, where no pair reorders
        floor = 1e-14   # float64 noise on a cost of order 1
        row = dict(task=t, stp=float(stp), delta_f=delta_f, B=B,
                   eta_star=float(eta_star), floor=floor,
                   eta=[], J=[], bias=[], bound=[], active=[],
                   informative=[], holds=[])
        for eta in etas:
            reps = 1 if eta == 0 else n_mc
            vals = []
            for _ in range(reps):
                if eta == 0:
                    gx, gy = f0x, f0y
                else:
                    xi = BE._laplace_xi(Kf, gen).double().to(FX64.device)
                    gx = f0x + eta * (FX64 @ xi)
                    gy = f0y + eta * (FY64 @ xi)
                ox = torch.argsort(gx).cpu().numpy()
                oy = torch.argsort(gy).cpu().numpy()
                vals.append(float(M64[ox, oy].mean()))
            J = float(np.mean(vals))
            # Theorem quant-consistency, with c_+ = sqrt(1/2 * lam_max(Sigma)) * L_Phi
            c_plus = 1.426
            bound = min(diam ** p,
                        2 * diam ** p * (n - 1) *
                        float(np.exp(-delta_f / max(eta * c_plus * diam, 1e-300))))
            bias = abs(J - float(stp))
            row["eta"].append(float(eta)); row["J"].append(J)
            row["bias"].append(bias)
            row["bound"].append(bound)
            row["active"].append(bool(bound < diam ** p - 1e-9))
            # A point tests the theorem only if the bound is active AND the
            # measured bias is above the floor set by the eta = 0 residual.
            row["informative"].append(bool(bound < diam ** p - 1e-9
                                           and bias > 10 * row["floor"]))
            row["holds"].append(bool(bias <= bound))
        rows.append(row)
        if verbose:
            na = sum(row["active"]); ni = sum(row["informative"])
            nh = sum(h for h, i in zip(row["holds"], row["informative"]) if i)
            print(f"  task {t}: STP={stp:.4f} delta_f={delta_f:.3e} "
                  f"eta*={row['eta_star']:.2e}  active {na}/{len(etas)}  "
                  f"informative {ni}  bound holds at {nh}/{ni}")
    return dict(rows=rows, config=dict(seed=seed, T=T, n=n, epochs=epochs, Kf=Kf,
                                       N=N, k=k, p=p, B=B, n_mc=n_mc,
                                       etas=list(etas), c_plus=1.426,
                                       slicer="bounded"))


# ------------------------------------------------------------------- swgg
def swgg_sequence(seeds=5, T=7, n=256, Kf=8, t_ratio=0.05, N=20000, k=16, p=2,
                  slice_counts=(16, 64, 256, 1024), verbose=True):
    """min-SWGG across the M_h task sequence, against the trained slicer."""
    out = {"rows": [], "config": dict(seeds=seeds, T=T, n=n, Kf=Kf, N=N, k=k, p=p,
                                      slice_counts=list(slice_counts))}
    for s in range(seeds):
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = BE.build_geometry(s, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
        rng = np.random.default_rng(SEED0 + s)
        tasks = BE.manifold_tasks(g, n=n, T=T, rng=rng)
        for t, (ix, iy) in enumerate(tasks):
            M = g.geo_block(ix, iy) ** p
            r = SB.sweep(g.Phi[ix], g.Phi[iy], M, slice_counts=slice_counts, seed=s)
            r.update(seed=s, task=t)
            out["rows"].append(r)
        if verbose:
            last = out["rows"][-1]
            print(f"  swgg seed {s}: exact {last['exact']['cost']:.3f} "
                  f"coords {last['coords']['cost']:.3f} "
                  f"swgg1024 {last['swgg']['1024']['cost']:.3f} "
                  f"({last['swgg']['1024']['seconds']:.2f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "drift", "etabias", "swgg"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--B", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(R, exist_ok=True)

    def dump(name, obj):
        json.dump(obj, open(R + name + ".json", "w"), indent=1)
        print("wrote", R + name + ".json")

    if a.stage in ("all", "drift"):
        print("=== bounded slicer: drift, S^2 ===")
        dump("bounded_drift_sphere", drift_sphere(seeds=a.seeds, epochs=a.epochs, B=a.B))
        print("=== bounded slicer: no-rotation control, S^2 ===")
        dump("bounded_drift_sphere_control",
             drift_sphere(seeds=a.seeds, epochs=a.epochs, B=a.B, deg=0.0, kappa1=60.0))
        print("=== bounded slicer: drift, M_h ===")
        dump("bounded_drift_bumpy", drift_bumpy(seeds=a.seeds, epochs=a.epochs, B=a.B))
        print("=== bounded slicer: no-rotation control, M_h ===")
        dump("bounded_drift_bumpy_control",
             drift_bumpy(seeds=a.seeds, epochs=a.epochs, B=a.B, deg=0.0, kappa1=60.0))
    if a.stage in ("all", "etabias"):
        print("=== bounded slicer: bias vs eta, with the bound ===")
        dump("bounded_eta_bias", eta_bias_bounded(epochs=a.epochs, B=a.B))
    if a.stage in ("all", "swgg"):
        print("=== min-SWGG baseline ===")
        dump("swgg_baseline", swgg_sequence(seeds=a.seeds))

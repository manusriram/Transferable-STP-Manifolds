"""
eps_tau.py -- the epsilon-tau relation, with parent quality held fixed.

The transfer sequence of run_transfer confounds two things. Each task is the
previous one rotated a further 10 degrees, so the per-step drift is CONSTANT in
t; Theorem `transferability` therefore predicts a roughly constant suboptimality
for the carried slicer f*_{t-1}, not a growing one. What is observed instead is
monotone growth -- but the warm-started parent is itself degrading along the
chain (its converged cost rises while exact OT is flat), so the growth is at
least partly the parent getting worse on its own task, not a response to drift.

This script removes the confound. For each seed:

  * train ONE slicer from a cold start on task 0, to convergence;
  * carry it, unchanged, to tasks at rotation angles theta = 0, 10, ..., 180 deg;
  * record the induced cost at each angle, against the W_2 drift actually
    realized and against a freshly initialized slicer on the same task.

Every parent has had exactly the same training, so the only thing varying along
the curve is tau. That is the epsilon-tau relation the theorem describes.

A second arm holds the drift fixed and varies parent training instead
(`chain_control`): carry a cold-trained parent ONE 10-degree step at each t,
so tau is constant and only the parent's task index changes. If the transferred
cost is flat there and rising in the chain, the chain's rise is degradation.

Usage:  python3 run.py experiments/controls/eps_tau.py [--seeds 5] [--epochs 1500]
"""

import argparse, json, os, time
import numpy as np
import torch

import transfer_experiment as TE
import bumpy_experiment as BE
import sphere_utils as S

DEVICE = TE.DEVICE
SEED0 = BE.SEED0
ANGLES = (0.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0, 180.0)


def _rotated_task(rng_seed, n, deg, turns=3.0, kappa=60.0):
    """Source/target at rotation `deg` from the reference pose, fixed sample seed."""
    rng = np.random.default_rng(rng_seed)
    centers = TE.vmf_ring_centers(6, 0.35)
    from vmf import sample_vmf_mixture
    X = sample_vmf_mixture(n, centers, kappa=kappa, rng=rng, as_tensor=False)
    Y = S.sample_sphere_target(n, turns=turns, noise=0.02, rng=rng).numpy()
    R = S.rotation_matrix_axis((1.0, 0.3, -0.2), np.deg2rad(deg))
    return X @ R.T, Y @ R.T


def eps_tau_sphere(seeds=5, n=256, epochs=1500, p=2, angles=ANGLES, verbose=True):
    """Cold-train once at theta = 0, then carry to every angle. Parent fixed."""
    out = {"angles": list(angles), "tau": [], "transferred": [], "random": [],
           "exact": [], "parent_converged": [],
           "config": dict(seeds=seeds, n=n, epochs=epochs, p=p,
                          angles=list(angles), design="parent_fixed")}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(1000 + s); torch.manual_seed(1000 + s)
        X0, Y0 = _rotated_task(1000 + s, n, 0.0)
        model, _, parent = TE.train_slicer(TE.new_slicer(), X0, Y0,
                                           epochs=epochs, p=p)
        tau_row, tr_row, rd_row, ex_row = [], [], [], []
        for deg in angles:
            X, Y = _rotated_task(1000 + s, n, deg)
            Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
            Yt = torch.tensor(Y, dtype=torch.float32, device=DEVICE)
            Mt = torch.tensor(TE.cost_matrix(X, Y, p), dtype=torch.float32, device=DEVICE)
            a = torch.ones(n, device=DEVICE) / n
            tau_row.append(TE.w2_drift(X0, X) + TE.w2_drift(Y0, Y))
            tr_row.append(TE.stp_cost(model, Xt, Yt, Mt, a, a)[0])
            rd_row.append(TE.stp_cost(TE.new_slicer(), Xt, Yt, Mt, a, a)[0])
            ex_row.append(TE.exact_ot(X, Y, p))
        out["tau"].append(tau_row); out["transferred"].append(tr_row)
        out["random"].append(rd_row); out["exact"].append(ex_row)
        out["parent_converged"].append(parent)
        if verbose:
            print(f"  S2 seed {s}: {time.time()-t0:.0f}s parent={parent:.3f} "
                  f"transferred/exact={np.round(np.array(tr_row)/np.array(ex_row),2)}")
    return out


def chain_control_sphere(seeds=5, T=7, n=256, epochs=1500, deg=10.0, p=2,
                         verbose=True):
    """tau held fixed at one 10-degree step; only the parent's task index varies.

    If the transferred cost is flat here while the warm chain's rises, the chain's
    rise is parent degradation rather than a response to drift.
    """
    out = {"transferred": [], "random": [], "exact": [], "parent": [],
           "config": dict(seeds=seeds, T=T, n=n, epochs=epochs, deg_per_task=deg,
                          p=p, design="tau_fixed_cold_parent")}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(1000 + s); torch.manual_seed(1000 + s)
        rng = np.random.default_rng(1000 + s)
        tasks = TE.make_tasks(n=n, T=T, deg_per_task=deg, rng=rng)
        tr_row, rd_row, ex_row, pa_row = [], [], [], []
        for t in range(1, T):
            Xp, Yp = tasks[t - 1]
            # COLD parent on task t-1: same training for every t
            parent_model, _, pa = TE.train_slicer(TE.new_slicer(), Xp, Yp,
                                                  epochs=epochs, p=p)
            X, Y = tasks[t]
            Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
            Yt = torch.tensor(Y, dtype=torch.float32, device=DEVICE)
            Mt = torch.tensor(TE.cost_matrix(X, Y, p), dtype=torch.float32, device=DEVICE)
            a = torch.ones(n, device=DEVICE) / n
            tr_row.append(TE.stp_cost(parent_model, Xt, Yt, Mt, a, a)[0])
            rd_row.append(TE.stp_cost(TE.new_slicer(), Xt, Yt, Mt, a, a)[0])
            ex_row.append(TE.exact_ot(X, Y, p))
            pa_row.append(pa)
        out["transferred"].append(tr_row); out["random"].append(rd_row)
        out["exact"].append(ex_row); out["parent"].append(pa_row)
        if verbose:
            print(f"  S2 chain-control seed {s}: {time.time()-t0:.0f}s "
                  f"transferred/exact={np.round(np.array(tr_row)/np.array(ex_row),2)}")
    return out


# ---------------------------------------------------------------- M_h arm
def eps_tau_bumpy(seeds=5, n=256, epochs=1500, Kf=8, t_ratio=0.05, N=20000, k=16,
                  p=2, eta=0.0, angles=ANGLES, verbose=True):
    """The same design on M_h, where a rotation of the measures is NOT an isometry.

    On S^2 rotations are isometries, so Prop. `equivariance` already predicts how
    the optimum transports and the sweep partly measures a symmetry that is
    proved rather than a response to drift. The manifold M_h is fixed per seed
    while the measures rotate across it, so no symmetry relates the tasks.

    With eta > 0 the run is inside the regime of Theorem `transferability`.
    """
    out = {"angles": list(angles), "tau": [], "transferred": [], "random": [],
           "exact": [], "parent": [],
           "config": dict(seeds=seeds, n=n, epochs=epochs, Kf=Kf, N=N, k=k, p=p,
                          eta=eta, angles=list(angles), design="parent_fixed",
                          surface="M_h")}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = BE.build_geometry(s, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
        # one task per angle, all from the same base sample, snapped to the cloud
        base = [TE.make_tasks(n=n, T=1, deg_per_task=0.0, rng=np.random.default_rng(SEED0 + s))[0]
                for _ in angles]
        tasks = []
        for (X, Y), deg in zip(base, angles):
            R = S.rotation_matrix_axis((1.0, 0.3, -0.2), np.deg2rad(deg))
            tasks.append((g.snap_unique(X @ R.T), g.snap_unique(Y @ R.T)))
        ix0, iy0 = tasks[0]
        DX0, DY0 = g.geo_from(ix0), g.geo_from(iy0)
        FX0, FY0, Mt0, a0, _ = BE.task_tensors(g, ix0, iy0, p)
        model, parent = BE.train_slicer_M(BE.new_slicer_phi(Kf), FX0, FY0, Mt0,
                                          epochs=epochs, eta=eta, seed=SEED0 + s)
        tau_row, tr_row, rd_row, ex_row = [], [], [], []
        for (ix, iy) in tasks:
            FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
            tau_row.append(BE.w2_geo(g, ix0, ix, DX0) + BE.w2_geo(g, iy0, iy, DY0))
            tr_row.append(TE.stp_cost(model, FX, FY, Mt, a, a)[0])
            rd_row.append(TE.stp_cost(BE.new_slicer_phi(Kf), FX, FY, Mt, a, a)[0])
            ex_row.append(BE.exact_ot_M(M))
        out["tau"].append(tau_row); out["transferred"].append(tr_row)
        out["random"].append(rd_row); out["exact"].append(ex_row)
        out["parent"].append(parent)
        if verbose:
            print(f"  Mh(eta={eta}) seed {s}: {time.time()-t0:.0f}s parent={parent:.3f} "
                  f"carried/exact={np.round(np.array(tr_row)/np.array(ex_row),2)}")
    return out


def euclidean_baseline(seeds=5, T=7, n=256, N=20000, k=16, p=2, epochs=1500,
                       verbose=True):
    """The prior construction on M_h: ambient coordinates AND chordal cost.

    The ambient-Phi ablation elsewhere changes only the slicer input and keeps the
    graph geodesic cost, so it does not test the Euclidean method as published.
    """
    import ot as pot
    out = {"final": [], "exact_chordal": [], "exact_geo": [],
           "config": dict(seeds=seeds, T=T, n=n, N=N, k=k, p=p, epochs=epochs)}
    for s in range(seeds):
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = BE.build_geometry(s, N=N, k=k)
        rng = np.random.default_rng(SEED0 + s)
        tasks = BE.manifold_tasks(g, n=n, T=T, rng=rng)
        f_row, ec_row, eg_row = [], [], []
        for (ix, iy) in tasks:
            Xa, Ya = g.X[ix], g.X[iy]
            Mc = np.linalg.norm(Xa[:, None, :] - Ya[None, :, :], axis=2) ** p
            Mg = g.geo_block(ix, iy) ** p
            FX = torch.tensor(Xa, dtype=torch.float32, device=DEVICE)
            FY = torch.tensor(Ya, dtype=torch.float32, device=DEVICE)
            Mt = torch.tensor(Mc, dtype=torch.float32, device=DEVICE)
            _, fin = BE.train_slicer_M(BE.new_slicer_phi(3), FX, FY, Mt,
                                       epochs=epochs, eta=0.0, seed=SEED0 + s)
            # score the resulting plan under the GEODESIC cost, the paper's objective
            a = torch.ones(n, device=DEVICE) / n
            f_row.append(TE.stp_cost(_, FX, FY,
                                     torch.tensor(Mg, dtype=torch.float32, device=DEVICE),
                                     a, a)[0])
            ec_row.append(BE.exact_ot_M(Mc)); eg_row.append(BE.exact_ot_M(Mg))
        out["final"].append(f_row); out["exact_chordal"].append(ec_row)
        out["exact_geo"].append(eg_row)
        if verbose:
            print(f"  euclidean seed {s}: plan cost under d_g / exact_geo = "
                  f"{np.round(np.array(f_row)/np.array(eg_row),2)}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--stage", default="all",
                    choices=["all", "epstau", "chain", "bumpy", "euclid"])
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    if a.stage in ("all", "epstau"):
        print("=== epsilon-tau: parent fixed, rotation angle varied ===")
        r = eps_tau_sphere(seeds=a.seeds, epochs=a.epochs)
        json.dump(r, open("results/eps_tau_sphere.json", "w"), indent=1)
        print("wrote results/eps_tau_sphere.json")
    if a.stage in ("all", "bumpy"):
        for eta in (0.0, 0.1):
            print(f"=== epsilon-tau on M_h at eta={eta} (no isometry relates the tasks) ===")
            r = eps_tau_bumpy(seeds=a.seeds, epochs=a.epochs, eta=eta)
            json.dump(r, open(f"results/eps_tau_bumpy_eta{eta}.json", "w"), indent=1)
            print(f"wrote results/eps_tau_bumpy_eta{eta}.json")
    if a.stage in ("all", "euclid"):
        print("=== prior Euclidean construction on M_h: ambient coords + chordal cost ===")
        r = euclidean_baseline(seeds=a.seeds, epochs=a.epochs)
        json.dump(r, open("results/euclidean_baseline.json", "w"), indent=1)
        print("wrote results/euclidean_baseline.json")
    if a.stage in ("all", "chain"):
        print("=== chain control: tau fixed, parent cold-trained at each t ===")
        r = chain_control_sphere(seeds=a.seeds, epochs=a.epochs)
        json.dump(r, open("results/chain_control_sphere.json", "w"), indent=1)
        print("wrote results/chain_control_sphere.json")

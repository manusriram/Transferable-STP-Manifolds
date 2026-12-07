"""
run_main_eta.py -- the paper's main transfer sequence, run AT eta > 0.

The original experiment set eta = 0, where admissibility (iii) fails and
Theorem `transferability` has no input, so the central claim was demonstrated
in a setting the theory does not cover. This runs the same sequence in the
setting the theorem is stated in, and reports the functional the theorem is
about.

Three things make eta > 0 meaningful here, all established elsewhere in this
repository and none of them changing the construction:

  * CLASS. f = raw / range(raw) with the range detached, so range(f) = 1 and the
    measured Lipschitz constant is of order one: the slicer lies in a bounded
    class, as Assumption `slicer-family` asks. This costs nothing in principle:
    at eta = 0 the objective depends on f only through orderings, so dividing a
    converged unconstrained slicer by its Lipschitz constant leaves the induced
    plan bit-identical. The Lipschitz ball was never the obstacle.

  * BANDWIDTH. LapSum's alpha is a smoothing bandwidth and the sharpness of the
    soft permutation depends only on range(f)/alpha. With alpha fixed at 5 a
    unit-range slicer gets range/alpha = 0.2, at which the soft permutation is
    numerically uniform and carries no ordering information at all. We set
    alpha = 1/kappa with kappa = 200, chosen on pilot seeds disjoint from these.

  * SCALE. With range(f) = 1, eta = 0.1 is a tenth of the slicer's own scale,
    rather than the ~1e-4 it was against an unconstrained net. The perturbation
    is a real one.

ARMS, per task t of the drift sequence:
    random        a fresh slicer from the class (no transfer)
    transferred   f*_{t-1}, carried untrained from the previous task
    warm          f*_{t-1} then optimized on task t   (the original reference)
    cold          a fresh slicer optimized on task t  (the control the original
                  lacked; without it the "converged optimum" is itself
                  warm-started and degrades along the sequence)
All four are scored by J_eta, evaluated by Monte Carlo over xi with one xi per
sample shared by both measures, and reported against exact OT.

Usage:  python3 run.py experiments/eta/run_main_eta.py --surface bumpy --seeds 10
        python3 run.py experiments/eta/run_main_eta.py --surface sphere --seeds 10
"""

import argparse, copy, json, os, time
import numpy as np
import torch

import bumpy_experiment as BE
import transfer_experiment as TE
import sliced_baselines as SB
from run_eta_design import UnitRange, train, J_eta, ETA, N_MC

DEVICE = TE.DEVICE
KAPPA = 200.0          # frozen from run_eta_design.py --stage pilot
SEED0 = 31000          # disjoint from the paper's 12345 family and the eta pilot
DEG_PER_TASK = 10.0


def _slicer(dim):
    net = (TE.new_slicer() if dim == 3 else BE.new_slicer_phi(dim))
    return UnitRange(net).to(DEVICE)


def _sphere_tasks(n, T, rng):
    """(features, cost) per task on S^2; Phi is the ambient inclusion."""
    out = []
    for (X, Y) in TE.make_tasks(n=n, T=T, deg_per_task=DEG_PER_TASK, rng=rng):
        M = np.arccos(np.clip(X @ Y.T, -1.0, 1.0)) ** 2
        FX = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        FY = torch.tensor(Y, dtype=torch.float32, device=DEVICE)
        out.append((FX, FY, torch.tensor(M, dtype=torch.float32, device=DEVICE), M))
    return out, 3


def _bumpy_tasks(g, n, T, rng, p=2):
    out = []
    for (ix, iy) in BE.manifold_tasks(g, n=n, T=T, deg=DEG_PER_TASK, rng=rng):
        FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
        out.append((FX, FY, Mt, M))
    return out, g.Phi.shape[1]


def run(surface="bumpy", seeds=10, T=7, n=256, epochs=1500, Kf=8, p=2,
        verbose=True):
    out = {"surface": surface, "rows": [],
           "config": dict(seed0=SEED0, seeds=seeds, T=T, n=n, epochs=epochs,
                          Kf=Kf, p=p, eta=ETA, kappa=KAPPA, n_mc=N_MC,
                          deg_per_task=DEG_PER_TASK, klass="unit-range",
                          functional="J_eta")}
    for si in range(seeds):
        s = SEED0 + si
        t0 = time.time()
        np.random.seed(s); torch.manual_seed(s)
        if surface == "bumpy":
            g = BE.build_geometry(si % 5, N=20000, k=16, Kf=Kf)
            tasks, dim = _bumpy_tasks(g, n, T, np.random.default_rng(s), p)
            floor_feat = g.Phi
        else:
            tasks, dim = _sphere_tasks(n, T, np.random.default_rng(s))
            floor_feat = None
        row = {k: [] for k in ("random", "transferred", "warm", "cold", "exact")}
        row["seed"] = int(s)
        prev = None
        for t, (FX, FY, Mt, M) in enumerate(tasks):
            a = torch.ones(n, device=DEVICE) / n
            row["exact"].append(BE.exact_ot_M(M))
            row["random"].append(J_eta(_slicer(dim), FX, FY, M, Kf=dim, seed=s))
            # transferred: the carried parent, evaluated BEFORE optimizing here
            if prev is not None:
                carried = _slicer(dim); carried.load_state_dict(prev)
                row["transferred"].append(J_eta(carried, FX, FY, M, Kf=dim, seed=s))
            else:
                row["transferred"].append(float("nan"))
            # warm: continue the chain
            wm = _slicer(dim)
            if prev is not None:
                wm.load_state_dict(prev)
            wm = train(wm, FX, FY, Mt, epochs=epochs, kappa=KAPPA, eta=ETA,
                       seed=s, Kf=dim)
            row["warm"].append(J_eta(wm, FX, FY, M, Kf=dim, seed=s))
            prev = copy.deepcopy(wm.state_dict())
            # cold: fresh slicer, same budget, on this task
            cm = train(_slicer(dim), FX, FY, Mt, epochs=epochs, kappa=KAPPA,
                       eta=ETA, seed=s + 99991, Kf=dim)
            row["cold"].append(J_eta(cm, FX, FY, M, Kf=dim, seed=s))
        # training-free floor on this surface, same seeds
        if floor_feat is not None:
            FXn = tasks[0][0].cpu().numpy(); FYn = tasks[0][1].cpu().numpy()
        else:
            FXn = tasks[0][0].cpu().numpy(); FYn = tasks[0][1].cpu().numpy()
        r = SB.min_swgg(FXn, FYn, tasks[0][3], n_slices=1024, seed=si)
        row["floor"] = float(r["cost"] / row["exact"][0])
        out["rows"].append(row)
        if verbose:
            e = np.array(row["exact"])
            print("  %s seed %d (%.0fs): transferred %s | cold %s | floor %.2f"
                  % (surface, s, time.time() - t0,
                     np.round(np.array(row["transferred"]) / e, 2),
                     np.round(np.array(row["cold"]) / e, 2), row["floor"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface", default="bumpy", choices=["bumpy", "sphere"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--Kf", type=int, default=8,
                    help="feature dimension; non-default writes a separate ablation file")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    print("=== main transfer sequence at eta = %g, %s, K = %d ==="
          % (ETA, a.surface, a.Kf))
    r = run(surface=a.surface, seeds=a.seeds, epochs=a.epochs, Kf=a.Kf)
    fn = ("results/main_eta_%s.json" % a.surface if a.Kf == 8
          else "results/ablateK_eta_%s_K%d.json" % (a.surface, a.Kf))
    json.dump(r, open(fn, "w"), indent=1)
    print("wrote", fn)

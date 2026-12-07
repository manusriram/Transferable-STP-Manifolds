"""
run_floor_eta.py -- the training-free baseline, per task and in J_eta.

The first version of this baseline was computed once, on task 0, using the
hard-sort lifted cost -- an eta = 0 quantity -- and then drawn as a single
horizontal line against bars that are J_eta at eta = 0.1. Two things were wrong
with that: the line and the bars were not the same functional, and the per-task
exact-OT denominator moves along the sequence, so a task-0 number is not a
constant in the units being plotted.

Here the baseline is recomputed at every task, in J_eta, on the same seeds and
the same task sequence as run_main_eta.py. A practitioner choosing among random
directions would choose under the objective they care about, so selection is
also done under J_eta: 1024 directions are scored with a cheap Monte Carlo
budget, and the winner is then re-scored with the full budget used for every
other arm.

Usage:  python3 run.py experiments/eta/run_floor_eta.py --surface bumpy --seeds 10
"""

import argparse, json, os, time
import numpy as np
import torch

import bumpy_experiment as BE
import transfer_experiment as TE
from run_eta_design import ETA, N_MC
from run_main_eta import _sphere_tasks, _bumpy_tasks, SEED0

DEVICE = TE.DEVICE
N_DIRS = 1024
MC_SELECT = 128          # cheap budget for ranking the 1024 directions
MC_SCORE = N_MC         # full budget for the winner, as for every other arm


@torch.no_grad()
def _J_linear(theta, FX, FY, M, eta=ETA, n_mc=MC_SELECT, seed=0):
    """J_eta of the linear slicer <theta, Phi>. The perturbation is also linear
    in Phi, so the perturbed slicer is <theta + eta*xi, Phi>."""
    gen = torch.Generator().manual_seed(seed)
    K = FX.shape[1]
    tot = 0.0
    for _ in range(n_mc):
        xi = BE._laplace_xi(K, gen).to(FX.device)
        th = theta + eta * xi
        gx = (FX @ th).cpu().numpy()
        gy = (FY @ th).cpu().numpy()
        tot += float(M[np.argsort(gx), np.argsort(gy)].mean())
    return tot / n_mc


def _hard_cost(theta, FX, FY, M):
    """Unperturbed lifted cost of <theta, Phi>: deterministic, no selection noise."""
    gx = (FX @ theta).cpu().numpy(); gy = (FY @ theta).cpu().numpy()
    return float(M[np.argsort(gx), np.argsort(gy)].mean())


@torch.no_grad()
def floor_for_task(FX, FY, M, seed=0):
    """Best of N_DIRS random directions, scored in J_eta.

    Selection is the delicate part. Ranking on a small Monte Carlo budget and
    then re-scoring the winner on a large one regresses to the mean, so the
    reported value would be biased UPWARD -- against the baseline and in favour
    of this paper. We therefore select twice, once on the deterministic
    unperturbed cost (no selection noise, wrong objective) and once on J_eta at
    a larger budget, score both winners at the full budget, and keep the better
    of the two. That is the strongest training-free slicer we can produce here.
    """
    g = torch.Generator().manual_seed(seed)
    K = FX.shape[1]
    dirs = []
    for _ in range(N_DIRS):
        th = torch.randn(K, generator=g).to(FX.device)
        dirs.append(th / th.norm())
    b_hard = min(dirs, key=lambda t: _hard_cost(t, FX, FY, M))
    b_soft = min(dirs, key=lambda t: _J_linear(t, FX, FY, M,
                                               n_mc=MC_SELECT, seed=seed))
    return min(_J_linear(b_hard, FX, FY, M, n_mc=MC_SCORE, seed=seed),
               _J_linear(b_soft, FX, FY, M, n_mc=MC_SCORE, seed=seed))


def run(surface="bumpy", seeds=10, T=7, n=256, Kf=8, p=2, verbose=True):
    out = {"surface": surface, "rows": [],
           "config": dict(seed0=SEED0, seeds=seeds, T=T, n=n, eta=ETA,
                          n_dirs=N_DIRS, mc_select=MC_SELECT, mc_score=MC_SCORE,
                          note="per-task, selected and scored in J_eta")}
    for si in range(seeds):
        s = SEED0 + si
        t0 = time.time()
        np.random.seed(s); torch.manual_seed(s)
        if surface == "bumpy":
            g = BE.build_geometry(si % 5, N=20000, k=16, Kf=Kf)
            tasks, _ = _bumpy_tasks(g, n, T, np.random.default_rng(s), p)
        else:
            tasks, _ = _sphere_tasks(n, T, np.random.default_rng(s))
        row = dict(seed=int(s), floor=[], exact=[])
        for (FX, FY, Mt, M) in tasks:
            row["exact"].append(BE.exact_ot_M(M))
            row["floor"].append(floor_for_task(FX, FY, M, seed=s))
        out["rows"].append(row)
        if verbose:
            e = np.array(row["exact"])
            print("  %s seed %d (%.0fs): floor/exact %s"
                  % (surface, s, time.time() - t0,
                     np.round(np.array(row["floor"]) / e, 2)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface", default="bumpy", choices=["bumpy", "sphere"])
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    print("=== training-free floor, per task, in J_eta (%s) ===" % a.surface)
    r = run(surface=a.surface, seeds=a.seeds)
    fn = "results/floor_eta_%s.json" % a.surface
    json.dump(r, open(fn, "w"), indent=1)
    print("wrote", fn)

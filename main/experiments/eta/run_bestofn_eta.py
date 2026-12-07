"""
run_bestofn_eta.py -- the training-free baseline drawn from the SAME class.

The floor reported in Section 5.1 is the best of 1024 random linear directions.
That is the cheapest slicer available, but it is not the control the claim
needs. The claim is that carrying a trained slicer is worth something; the
control for that is best-of-N draws from the same nonlinear class, untrained.
If 1024 untrained MLPs match a carried one, the 1500 optimization steps are
buying the hypothesis class and not the transfer.

Same protocol as run_floor_eta.py: per task, selected and scored in J_eta, on
the same seeds and the same task sequence as run_main_eta.py, with selection
done twice -- once on the deterministic unperturbed cost and once on J_eta at a
larger budget -- and the better winner kept, so that selection noise does not
bias the baseline against itself.

Usage:  python3 run.py experiments/eta/run_bestofn_eta.py --surface bumpy --seeds 10
"""

import argparse, json, os, time
import numpy as np
import torch

import bumpy_experiment as BE
import transfer_experiment as TE
from run_eta_design import ETA, N_MC
from run_main_eta import _sphere_tasks, _bumpy_tasks, _slicer, SEED0

DEVICE = TE.DEVICE
N_DRAWS = 1024
MC_SELECT = 128
MC_SCORE = N_MC


@torch.no_grad()
def _J_from_values(fx, fy, FX, FY, M, eta=ETA, n_mc=MC_SELECT, seed=0):
    """J_eta for a slicer whose values on the two samples are already computed."""
    gen = torch.Generator().manual_seed(seed)
    K = FX.shape[1]
    tot = 0.0
    for _ in range(n_mc):
        xi = BE._laplace_xi(K, gen).to(FX.device)
        gx = (fx + eta * (FX @ xi)).cpu().numpy()
        gy = (fy + eta * (FY @ xi)).cpu().numpy()
        tot += float(M[np.argsort(gx), np.argsort(gy)].mean())
    return tot / n_mc


@torch.no_grad()
def _hard(fx, fy, M):
    return float(M[np.argsort(fx.cpu().numpy()), np.argsort(fy.cpu().numpy())].mean())


@torch.no_grad()
def best_of_n(FX, FY, M, dim, seed=0):
    vals = []
    for i in range(N_DRAWS):
        torch.manual_seed(seed * 100003 + i)
        m = _slicer(dim).eval()
        vals.append((m(FX).squeeze(), m(FY).squeeze()))
    i_hard = min(range(N_DRAWS), key=lambda i: _hard(*vals[i], M))
    i_soft = min(range(N_DRAWS),
                 key=lambda i: _J_from_values(*vals[i], FX, FY, M,
                                              n_mc=MC_SELECT, seed=seed))
    return min(_J_from_values(*vals[i_hard], FX, FY, M, n_mc=MC_SCORE, seed=seed),
               _J_from_values(*vals[i_soft], FX, FY, M, n_mc=MC_SCORE, seed=seed))


def run(surface="bumpy", seeds=10, T=7, n=256, Kf=8, p=2, verbose=True):
    out = {"surface": surface, "rows": [],
           "config": dict(seed0=SEED0, seeds=seeds, T=T, n=n, eta=ETA,
                          n_draws=N_DRAWS, mc_select=MC_SELECT,
                          mc_score=MC_SCORE, klass="unit-range MLP, untrained")}
    for si in range(seeds):
        s = SEED0 + si
        t0 = time.time()
        np.random.seed(s); torch.manual_seed(s)
        if surface == "bumpy":
            g = BE.build_geometry(si % 5, N=20000, k=16, Kf=Kf)
            tasks, dim = _bumpy_tasks(g, n, T, np.random.default_rng(s), p)
        else:
            tasks, dim = _sphere_tasks(n, T, np.random.default_rng(s))
        row = dict(seed=int(s), bestofn=[], exact=[])
        for (FX, FY, Mt, M) in tasks:
            row["exact"].append(BE.exact_ot_M(M))
            row["bestofn"].append(best_of_n(FX, FY, M, dim, seed=s))
        out["rows"].append(row)
        if verbose:
            e = np.array(row["exact"])
            print("  %s seed %d (%.0fs): best-of-%d/exact %s"
                  % (surface, s, time.time() - t0, N_DRAWS,
                     np.round(np.array(row["bestofn"]) / e, 2)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface", default="bumpy", choices=["bumpy", "sphere"])
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    print("=== best of %d untrained slicers from the SAME class, in J_eta (%s) ==="
          % (N_DRAWS, a.surface))
    r = run(surface=a.surface, seeds=a.seeds)
    fn = "results/bestofn_eta_%s.json" % a.surface
    json.dump(r, open(fn, "w"), indent=1)
    print("wrote", fn)

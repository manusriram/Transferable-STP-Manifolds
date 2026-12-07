"""
run_rough_eta.py -- the intrinsic-vs-ambient comparison of Section 5.2, redone
at eta = 0.1 in the unit-range slicer class.

The original versions of these three results (`bumpy_transfer`,
`euclidean_baseline`, `rough_intrinsic_vs_euclidean`) trained at eta = 0 with
the unconstrained class, which contradicts the paper's claim that every
transfer measurement is at eta = 0.1.  This script runs the same comparison
under exactly the protocol of run_main_eta.py: UnitRange slicers, kappa = 200,
eta = 0.1, and J_eta by Monte Carlo over 400 draws of xi.

Four arms per task, all scored in J_eta against exact OT under the geodesic cost:
  intrinsic    Phi_{K,t}, K = 8          + geodesic cost   (the paper's construction)
  intrinsic3   Phi_{K,t}, K = 3          + geodesic cost   (matched input dimension)
  ambient_geo  ambient coordinates, K = 3 + geodesic cost   (isolates the feature map)
  euclidean    ambient coordinates, K = 3 + chordal cost, scored under d_g
                                                           (isolates the ground cost)
Run on the standard surface (max_h = 0.3) and on the rough one (max_h = 0.95).
"""
import argparse, json, time
import numpy as np
import torch

import bumpy_sphere as B
import bumpy_experiment as BE
import transfer_experiment as TE
from run_eta_design import UnitRange, train, J_eta, ETA, N_MC
from run_main_eta import KAPPA
from run_rough import ROUGH, roughness

DEVICE = TE.DEVICE
SEED0 = BE.SEED0


def _geom(seed, N, k, Kf, rough):
    kw = dict(ROUGH) if rough else dict(max_h=0.3, L=8)
    g = B.BumpySphere(seed, N=N, k=k, **kw)
    g.build_feature_map(K=Kf, t_ratio=0.05)
    return g


def _slicer(dim):
    net = TE.new_slicer() if dim == 3 else BE.new_slicer_phi(dim)
    return UnitRange(net).to(DEVICE)


def _arm(FX, FY, Mt_train, M_score, dim, epochs, seed):
    """Train at eta = 0.1 on Mt_train, then score J_eta against M_score."""
    m = train(_slicer(dim), FX, FY, Mt_train, epochs=epochs, kappa=KAPPA,
              eta=ETA, seed=seed, Kf=dim)
    return float(J_eta(m, FX, FY, M_score, eta=ETA, n_mc=N_MC, Kf=dim, seed=seed))


def run(rough, seeds=5, T=7, n=256, epochs=1500, Kf=8, N=20000, k=16, p=2,
        verbose=True):
    out = {"intrinsic": [], "intrinsic3": [], "ambient_geo": [], "euclidean": [],
           "exact_geo": [], "roughness": [],
           "config": dict(seeds=seeds, T=T, n=n, epochs=epochs, Kf=Kf, N=N, k=k,
                          p=p, rough=rough, eta=ETA, kappa=KAPPA, n_mc=N_MC,
                          surface=(ROUGH if rough else dict(max_h=0.3, L=8)))}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = _geom(s, N, k, Kf, rough)
        out["roughness"].append(roughness(g, seed=s))
        rng = np.random.default_rng(SEED0 + s)
        tasks = BE.manifold_tasks(g, n=n, T=T, rng=rng)
        rows = {kk: [] for kk in ("intrinsic", "intrinsic3", "ambient_geo",
                                  "euclidean", "exact_geo")}
        for (ix, iy) in tasks:
            Mg = g.geo_block(ix, iy) ** p
            Mgt = torch.tensor(Mg, dtype=torch.float32, device=DEVICE)
            T_ = lambda A: torch.tensor(A, dtype=torch.float32, device=DEVICE)

            FXp, FYp = T_(g.Phi[ix]), T_(g.Phi[iy])
            rows["intrinsic"].append(_arm(FXp, FYp, Mgt, Mg, Kf, epochs, SEED0 + s))

            FXp3, FYp3 = T_(g.Phi[ix][:, :3]), T_(g.Phi[iy][:, :3])
            rows["intrinsic3"].append(_arm(FXp3, FYp3, Mgt, Mg, 3, epochs, SEED0 + s))

            Xa, Ya = g.X[ix], g.X[iy]
            FXa, FYa = T_(Xa), T_(Ya)
            rows["ambient_geo"].append(_arm(FXa, FYa, Mgt, Mg, 3, epochs, SEED0 + s))

            Mc = np.linalg.norm(Xa[:, None, :] - Ya[None, :, :], axis=2) ** p
            rows["euclidean"].append(_arm(FXa, FYa, T_(Mc), Mg, 3, epochs, SEED0 + s))

            rows["exact_geo"].append(BE.exact_ot_M(Mg))
        for kk in rows:
            out[kk].append(rows[kk])
        if verbose:
            gg = np.array(rows["exact_geo"])
            print(f"  [{'rough' if rough else 'standard'}] seed {s}: "
                  f"{time.time()-t0:.0f}s  d_g/chord max={out['roughness'][-1]['max']:.1f}  "
                  f"intrinsic={np.mean(np.array(rows['intrinsic'])/gg):.3f}x  "
                  f"intrinsic3={np.mean(np.array(rows['intrinsic3'])/gg):.3f}x  "
                  f"ambient+d_g={np.mean(np.array(rows['ambient_geo'])/gg):.3f}x  "
                  f"euclidean={np.mean(np.array(rows['euclidean'])/gg):.3f}x", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--surface", default="both", choices=["standard", "rough", "both"])
    a = ap.parse_args()
    for rough, tag in ((False, "standard"), (True, "rough")):
        if a.surface not in ("both", tag):
            continue
        print(f"=== intrinsic vs ambient at eta={ETA}, {tag} surface ===", flush=True)
        r = run(rough, seeds=a.seeds, epochs=a.epochs)
        f = f"results/intrinsic_vs_ambient_eta_{tag}.json"
        json.dump(r, open(f, "w"), indent=1)
        print("wrote", f, flush=True)

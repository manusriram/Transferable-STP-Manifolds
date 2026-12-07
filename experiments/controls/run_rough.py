"""
run_rough.py -- the two experiments referee-style criticism keeps asking for.

(A) rough surface.  On the paper's M_h (max|h| = 0.3, degrees 2-8) the geodesic
    and chordal distances stay within a factor 1.9 at worst, and there the prior
    Euclidean construction (ambient coordinates + chordal cost) matches the
    intrinsic one to within noise. That is the paper's own central negative
    result, and it is exactly the situation where the intrinsic construction
    should NOT be expected to matter. This runs the same comparison on a rough
    surface -- max|h| = 1.2 with low-degree harmonics, where d_g/chordal reaches
    6.1 -- which is where the construction should earn its place if it ever does.

(B) J_eta evaluation.  Every "eta > 0" number elsewhere is STP evaluated at the
    UNPERTURBED slicer for a slicer trained at eta > 0. Theorem `transferability`
    is about near-optimality in J_eta, so that is not the theorem's functional.
    Here J_eta is evaluated directly by Monte Carlo over xi, with one xi per
    sample applied to both measures, on a slicer from the scale-controlled class.

Usage:  python3 run.py experiments/controls/run_rough.py --stage all --seeds 5 --epochs 1500
"""

import argparse, json, os, time
import numpy as np
import torch

import bumpy_sphere as B
import bumpy_experiment as BE
import transfer_experiment as TE
import sphere_utils as S
from bounded_slicer import BoundedSlicer

DEVICE = TE.DEVICE
SEED0 = BE.SEED0
ROUGH = dict(max_h=0.95, L=3)   # largest amplitude for which 1+h > 0 on all five
                                # seeds; d_g/chordal then reaches 2.0-9.7


def _geom(seed, N=20000, k=16, Kf=8, t_ratio=0.05, rough=True):
    kw = dict(ROUGH) if rough else dict(max_h=0.3, L=8)
    g = B.BumpySphere(seed, N=N, k=k, **kw)
    g.build_feature_map(K=Kf, t_ratio=t_ratio)
    return g


def roughness(g, n_pairs=4000, seed=0):
    """max and median of d_g / chordal, the quantity that decides whether the
    intrinsic construction can matter at all."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(g.N, 200, replace=False)
    D = g.geo_from(idx)
    j = rng.choice(g.N, 400, replace=False)
    C = np.linalg.norm(g.X[idx][:, None, :] - g.X[j][None, :, :], axis=2)
    ok = np.isfinite(D[:, j]) & (C > 1e-6)
    r = D[:, j][ok] / C[ok]
    return dict(median=float(np.median(r)), p95=float(np.quantile(r, .95)),
                max=float(r.max()))


def intrinsic_vs_euclidean(seeds=5, T=7, n=256, epochs=1500, Kf=8, N=20000, k=16,
                           p=2, rough=True, verbose=True):
    """Both constructions on the same tasks, both scored under the geodesic cost."""
    out = {"intrinsic": [], "euclidean": [], "ambient_geo": [], "exact_geo": [],
           "roughness": [], "range_trace": [],
           "config": dict(seeds=seeds, T=T, n=n, epochs=epochs, Kf=Kf, N=N, k=k,
                          p=p, rough=rough, surface=(ROUGH if rough else
                                                     dict(max_h=0.3, L=8)))}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = _geom(s, N=N, k=k, Kf=Kf, rough=rough)
        out["roughness"].append(roughness(g, seed=s))
        rng = np.random.default_rng(SEED0 + s)
        tasks = BE.manifold_tasks(g, n=n, T=T, rng=rng)
        i_row, e_row, a_row, g_row = [], [], [], []
        for (ix, iy) in tasks:
            Mg = g.geo_block(ix, iy) ** p
            Mgt = torch.tensor(Mg, dtype=torch.float32, device=DEVICE)
            a = torch.ones(n, device=DEVICE) / n
            # intrinsic: spectral Phi, geodesic cost
            FXp = torch.tensor(g.Phi[ix], dtype=torch.float32, device=DEVICE)
            FYp = torch.tensor(g.Phi[iy], dtype=torch.float32, device=DEVICE)
            mi, _ = BE.train_slicer_M(BE.new_slicer_phi(Kf), FXp, FYp, Mgt,
                                      epochs=epochs, eta=0.0, seed=SEED0 + s)
            i_row.append(TE.stp_cost(mi, FXp, FYp, Mgt, a, a)[0])
            # euclidean: ambient coordinates, chordal cost, scored under d_g
            Xa, Ya = g.X[ix], g.X[iy]
            Mc = np.linalg.norm(Xa[:, None, :] - Ya[None, :, :], axis=2) ** p
            FXa = torch.tensor(Xa, dtype=torch.float32, device=DEVICE)
            FYa = torch.tensor(Ya, dtype=torch.float32, device=DEVICE)
            me, _ = BE.train_slicer_M(BE.new_slicer_phi(3), FXa, FYa,
                                      torch.tensor(Mc, dtype=torch.float32, device=DEVICE),
                                      epochs=epochs, eta=0.0, seed=SEED0 + s)
            e_row.append(TE.stp_cost(me, FXa, FYa, Mgt, a, a)[0])
            # ISOLATING ARM: ambient coordinates but the GEODESIC cost, so this
            # differs from the intrinsic arm only in the feature map. Comparing
            # the three tells whether the rough-surface gain comes from Phi or
            # from optimizing the right cost.
            ma, _ = BE.train_slicer_M(BE.new_slicer_phi(3), FXa, FYa, Mgt,
                                      epochs=epochs, eta=0.0, seed=SEED0 + s)
            a_row.append(TE.stp_cost(ma, FXa, FYa, Mgt, a, a)[0])
            g_row.append(BE.exact_ot_M(Mg))
        out["intrinsic"].append(i_row); out["euclidean"].append(e_row)
        out["ambient_geo"].append(a_row); out["exact_geo"].append(g_row)
        if verbose:
            gg = np.array(g_row)
            print(f"  seed {s}: {time.time()-t0:.0f}s  d_g/chord max="
                  f"{out['roughness'][-1]['max']:.1f}  intrinsic/exact="
                  f"{np.mean(np.array(i_row)/gg):.2f}x  ambient+d_g="
                  f"{np.mean(np.array(a_row)/gg):.2f}x  euclidean="
                  f"{np.mean(np.array(e_row)/gg):.2f}x")
    return out


def j_eta_transfer(seeds=5, n=256, epochs=1500, Kf=8, N=20000, k=16, p=2,
                   eta=0.1, B_=1.0, n_mc=400, angles=(0.0, 10.0, 30.0, 60.0, 90.0),
                   verbose=True):
    """epsilon-tau measured in J_eta, on a scale-controlled slicer.

    J_eta(mu,nu;f) = E_xi[ cost of the plan lifted through f + eta <xi, Phi> ],
    one xi per sample shared by both measures. This is the functional
    Theorem `transferability` is stated in.
    """
    out = {"angles": list(angles), "tau": [], "J_carried": [], "J_random": [],
           "exact": [],
           "config": dict(seeds=seeds, n=n, epochs=epochs, Kf=Kf, N=N, k=k, p=p,
                          eta=eta, B=B_, n_mc=n_mc, angles=list(angles),
                          functional="J_eta", slicer="bounded")}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = _geom(s, N=N, k=k, Kf=Kf, rough=False)
        gen = torch.Generator().manual_seed(SEED0 + s)
        base = TE.make_tasks(n=n, T=1, deg_per_task=0.0,
                             rng=np.random.default_rng(SEED0 + s))[0]
        tasks = []
        for deg in angles:
            R = S.rotation_matrix_axis((1.0, 0.3, -0.2), np.deg2rad(deg))
            tasks.append((g.snap_unique(base[0] @ R.T), g.snap_unique(base[1] @ R.T)))
        ix0, iy0 = tasks[0]
        DX0, DY0 = g.geo_from(ix0), g.geo_from(iy0)
        FX0, FY0, Mt0, a0, _ = BE.task_tensors(g, ix0, iy0, p)
        model, _ = BE.train_slicer_M(BoundedSlicer(Kf, B=B_).to(DEVICE), FX0, FY0,
                                     Mt0, epochs=epochs, eta=eta, seed=SEED0 + s)

        def J(m, FX, FY, M):
            with torch.no_grad():
                f0x, f0y = m(FX).squeeze(), m(FY).squeeze()
            tot = 0.0
            for _ in range(n_mc):
                xi = BE._laplace_xi(Kf, gen).to(FX.device)
                gx = (f0x + eta * (FX @ xi)).cpu().numpy()
                gy = (f0y + eta * (FY @ xi)).cpu().numpy()
                tot += float(M[np.argsort(gx), np.argsort(gy)].mean())
            return tot / n_mc

        tau_row, jc_row, jr_row, ex_row = [], [], [], []
        for (ix, iy) in tasks:
            FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
            tau_row.append(BE.w2_geo(g, ix0, ix, DX0) + BE.w2_geo(g, iy0, iy, DY0))
            jc_row.append(J(model, FX, FY, M))
            jr_row.append(J(BoundedSlicer(Kf, B=B_).to(DEVICE), FX, FY, M))
            ex_row.append(BE.exact_ot_M(M))
        out["tau"].append(tau_row); out["J_carried"].append(jc_row)
        out["J_random"].append(jr_row); out["exact"].append(ex_row)
        if verbose:
            e = np.array(ex_row)
            print(f"  seed {s}: {time.time()-t0:.0f}s  J_eta(carried)/exact="
                  f"{np.round(np.array(jc_row)/e,2)}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "rough", "jeta"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1500)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    if a.stage in ("all", "rough"):
        print("=== intrinsic vs Euclidean on a ROUGH surface (max|h| = 1.2) ===")
        json.dump(intrinsic_vs_euclidean(seeds=a.seeds, epochs=a.epochs, rough=True),
                  open("results/rough_intrinsic_vs_euclidean.json", "w"), indent=1)
        print("wrote results/rough_intrinsic_vs_euclidean.json")
    if a.stage in ("all", "jeta"):
        print("=== epsilon-tau measured in J_eta, scale-controlled slicer ===")
        json.dump(j_eta_transfer(seeds=a.seeds, epochs=a.epochs),
                  open("results/j_eta_eps_tau.json", "w"), indent=1)
        print("wrote results/j_eta_eps_tau.json")

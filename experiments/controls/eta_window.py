"""
eta_window.py -- resolve the bias of Theorem `quant-consistency` in the window
where its bound is active.

The coarse sweep in run_bounded.py has a gap: the bound is active only for
eta < eta* = delta_f / (log(2(n-1)) c_+ diam), and at those eta no pair reorders
in 200 Monte Carlo samples, so the measured bias is exactly 0 and the bound is
confirmed trivially. One decade up the bound is already vacuous. Nothing in that
sweep tests the theorem.

This script sweeps densely across eta* with enough samples to resolve a nonzero
bias while the bound is still active. The Monte Carlo is vectorized over samples
so that 3e5 samples per eta is cheap, and everything is float64 -- in float32 the
slicer values on the atoms are separated by a few ulp, so the ordering that
defines the lifted plan cannot be resolved at all at these eta.

Usage:  python3 run.py experiments/controls/eta_window.py [--seed 0] [--epochs 1500] [--n_mc 200000]
"""

import argparse, json, os
import numpy as np
import torch

import bumpy_experiment as BE
import transfer_experiment as TE
from bounded_slicer import BoundedSlicer, value_separation

DEVICE = TE.DEVICE
SEED0 = BE.SEED0
C_PLUS = 1.426          # sqrt(1/2 lam_max(Sigma)) * L_Phi, Sigma = 2 I
DIAM = float(np.pi)


def mc_bias(f0x, f0y, FX, FY, M, eta, Kf, gen, n_mc, chunk=5000):
    """E_xi[ cost of the plan induced by f + eta <xi, Phi> ], vectorized over xi."""
    n = FX.shape[0]
    tot, done = 0.0, 0
    while done < n_mc:
        b = min(chunk, n_mc - done)
        E = -torch.log(torch.rand(b, 1, generator=gen, dtype=torch.float64))
        Z = torch.randn(b, Kf, generator=gen, dtype=torch.float64) * np.sqrt(2.0)
        xi = (torch.sqrt(E) * Z).to(FX.device)                  # (b, K)
        gx = f0x[None, :] + eta * (xi @ FX.T)                   # (b, n)
        gy = f0y[None, :] + eta * (xi @ FY.T)
        ox = torch.argsort(gx, dim=1).cpu().numpy()
        oy = torch.argsort(gy, dim=1).cpu().numpy()
        tot += float(M[ox, oy].mean(axis=1).sum())
        done += b
    return tot / n_mc


def run(seed=0, T=3, n=256, epochs=1500, Kf=8, t_ratio=0.05, N=20000, k=16,
        p=2, B=1.0, n_mc=200000, verbose=True):
    np.random.seed(SEED0 + seed); torch.manual_seed(SEED0 + seed)
    g = BE.build_geometry(seed, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
    rng = np.random.default_rng(SEED0 + seed)
    tasks = BE.manifold_tasks(g, n=n, T=T, rng=rng)
    gen = torch.Generator().manual_seed(SEED0 + seed)
    rows = []
    for t, (ix, iy) in enumerate(tasks):
        FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
        model, _ = BE.train_slicer_M(BoundedSlicer(Kf, B=B).to(DEVICE), FX, FY, Mt,
                                     epochs=epochs, eta=0.0, seed=SEED0 + seed)
        model = model.double()
        FX64, FY64 = FX.double(), FY.double()
        M64 = M.astype(np.float64)
        delta_f = value_separation(model, FX64, FY64)
        with torch.no_grad():
            f0x = model(FX64).squeeze(); f0y = model(FY64).squeeze()
        stp = float(M64[np.argsort(f0x.cpu().numpy()),
                        np.argsort(f0y.cpu().numpy())].mean())
        eta_star = delta_f / (np.log(2 * (n - 1)) * C_PLUS * DIAM)
        # dense grid spanning two decades around eta*
        etas = np.geomspace(eta_star / 8.0, eta_star * 16.0, 14)
        row = dict(task=t, stp=stp, delta_f=delta_f, eta_star=float(eta_star),
                   n_mc=n_mc, eta=[], J=[], bias=[], bound=[], active=[],
                   informative=[], holds=[])
        for eta in etas:
            J = mc_bias(f0x, f0y, FX64, FY64, M64, float(eta), Kf, gen, n_mc)
            bias = abs(J - stp)
            bound = min(DIAM ** p, 2 * DIAM ** p * (n - 1) *
                        float(np.exp(-delta_f / (eta * C_PLUS * DIAM))))
            act = bound < DIAM ** p - 1e-9
            # float64 noise on a cost of order 1 is a few ulp; anything below
            # that is not a measured bias and must not count as a violation.
            NOISE = 1e-13
            inf = act and bias > NOISE
            row["eta"].append(float(eta)); row["J"].append(J)
            row["bias"].append(bias); row["bound"].append(bound)
            row["active"].append(bool(act)); row["informative"].append(bool(inf))
            row["holds"].append(bool(bias <= bound + NOISE))
            if verbose:
                tag = "INFORMATIVE" if inf else ("active" if act else "vacuous")
                print(f"    eta={eta:.3e}  bias={bias:.3e}  bound={bound:.3e}  "
                      f"{tag}{'  HOLDS' if inf and bias <= bound else ''}")
        # The informative comparison is not point-by-point: below eta* the true
        # reordering probability is far under the union bound, because the bound
        # applies the MINIMUM gap delta_f to all n(n-1) pairs while the typical
        # pair is separated much more. What the measurement can test is the
        # THRESHOLD: eta* is where the bound stops being vacuous, and eta_onset
        # is the smallest eta at which any reordering is actually observed.
        nz = [e for e, b in zip(row["eta"], row["bias"]) if b > 1e-12]
        row["eta_onset"] = float(min(nz)) if nz else None
        row["threshold_ratio"] = (row["eta_onset"] / eta_star) if nz else None
        row["bound_holds_everywhere"] = bool(all(row["holds"]))
        ni = sum(row["informative"])
        nh = sum(h for h, i in zip(row["holds"], row["informative"]) if i)
        if verbose:
            ons = f"{row['eta_onset']:.3e}" if nz else "not reached"
            rat = f"{row['threshold_ratio']:.2f}x" if nz else "-"
            print(f"  task {t}: delta_f={delta_f:.3e}  eta*={eta_star:.3e}  "
                  f"onset={ons} ({rat} eta*)  bound holds at all "
                  f"{len(row['holds'])} points: {row['bound_holds_everywhere']}")
        rows.append(row)
    return dict(rows=rows, config=dict(seed=seed, T=T, n=n, epochs=epochs, Kf=Kf,
                                       N=N, k=k, p=p, B=B, n_mc=n_mc,
                                       c_plus=C_PLUS, diam=DIAM,
                                       dtype="float64", slicer="bounded"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--n_mc", type=int, default=300000)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    out = run(seed=a.seed, epochs=a.epochs, n_mc=a.n_mc)
    json.dump(out, open("results/eta_window.json", "w"), indent=1)
    rat = [r["threshold_ratio"] for r in out["rows"] if r["threshold_ratio"]]
    print(f"\nbound holds at every (eta, task) point: "
          f"{all(r['bound_holds_everywhere'] for r in out['rows'])}")
    if rat:
        print(f"onset / eta*: {[round(x,2) for x in rat]}  "
              f"(theory threshold within a factor {max(rat):.1f} of the observed onset)")
    print("wrote results/eta_window.json")

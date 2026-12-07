"""
measure_lipschitz.py -- the Lipschitz constant of the trained unit-range slicer.

Section 5 constrains range(f)=1, not Lip(f), so the Lipschitz constant is a
measured quantity rather than an enforced one and needs a script of its own.
What is reported is the maximum of |f(x)-f(x')| / d_g(x,x') over sampled
support pairs, which is a LOWER bound on Lip(f): the sampled pairs need not
contain the extremal one.

Usage:  python3 run.py experiments/eta/measure_lipschitz.py --seeds 10
"""

import argparse, json, os
import numpy as np
import torch

import bumpy_experiment as BE
import transfer_experiment as TE
from bounded_slicer import empirical_lipschitz
from run_eta_design import train, ETA
from run_main_eta import _slicer, _bumpy_tasks, SEED0, KAPPA


def main(seeds=10, n=256, Kf=8, epochs=1500):
    rows = []
    for si in range(seeds):
        s = SEED0 + si
        np.random.seed(s); torch.manual_seed(s)
        g = BE.build_geometry(si % 5, N=20000, k=16, Kf=Kf)
        tasks, dim = _bumpy_tasks(g, n, 1, np.random.default_rng(s))
        FX, FY, Mt, M = tasks[0]
        ix, _ = BE.manifold_tasks(g, n=n, T=1, rng=np.random.default_rng(s))[0]
        Dg = g.geo_block(ix, ix)
        m = train(_slicer(dim), FX, FY, Mt, epochs=epochs, kappa=KAPPA,
                  eta=ETA, seed=s, Kf=dim)
        with torch.no_grad():
            v = m(FX).squeeze()
        rows.append(dict(seed=int(s), surface=int(si % 5),
                         lip_lower_bound=float(empirical_lipschitz(m, FX, Dg,
                                                                   n_pairs=8000)),
                         range=float(v.max() - v.min())))
        print("  seed %d (surface %d): range %.3f  Lip >= %.2f"
              % (s, si % 5, rows[-1]["range"], rows[-1]["lip_lower_bound"]))
    L = np.array([r["lip_lower_bound"] for r in rows])
    out = dict(rows=rows, seeds=seeds,
               lip_min=float(L.min()), lip_max=float(L.max()),
               lip_median=float(np.median(L)),
               note="max over sampled support pairs, i.e. a LOWER bound on Lip(f)")
    json.dump(out, open("results/lipschitz_reported.json", "w"), indent=1)
    print("\n  over %d seeds: %.2f to %.2f, median %.2f (all lower bounds)"
          % (seeds, L.min(), L.max(), np.median(L)))
    print("wrote results/lipschitz_reported.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    main(seeds=a.seeds)

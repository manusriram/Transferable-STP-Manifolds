"""
run_cost_eta.py -- the cost measurement the paper's motivation asks for.

Section 1 motivates the construction by the O(n^3 log n) of an exact solver,
and the paper then reports no timing at all. This measures the three quantities
that motivation implies, at the size the experiments actually use and at two
larger ones, on the same machine: evaluating an already-carried slicer, solving
exactly, and running Sinkhorn to the accuracy the slicer achieves.

Deliberately small: three sizes, one surface, medians of warmed repeats. The
point is to report the cost the paper claims, not to build a scaling study.

Usage:  python3 run.py experiments/eta/run_cost_eta.py
"""

import json, os, platform, time
import numpy as np
import torch
import ot

import bumpy_experiment as BE
import transfer_experiment as TE
from run_eta_design import ETA
from run_main_eta import _slicer, SEED0

DEVICE = TE.DEVICE
NS = (256, 1024, 4096)
EPS_GRID = (0.2, 0.1, 0.05, 0.02, 0.01)


def timeit(fn, warmup=2, repeats=9):
    for _ in range(warmup):
        out = fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
    return out, float(np.median(ts))


def main(seed=SEED0, Kf=8, p=2):
    rows = []
    np.random.seed(seed); torch.manual_seed(seed)
    g = BE.build_geometry(0, N=60000, k=16, Kf=Kf)
    for n in NS:
        rng = np.random.default_rng(seed)
        base = TE.make_tasks(n=n, T=1, deg_per_task=0.0, rng=rng)[0]
        kc = max(64, 8 * int(np.ceil(n / 64)))
        ix, iy = g.snap_unique(base[0], k_cand=kc), g.snap_unique(base[1], k_cand=kc)
        FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
        f = _slicer(Kf).eval()

        def ev():
            with torch.no_grad():
                fx, fy = f(FX).squeeze(), f(FY).squeeze()
                xi = BE._laplace_xi(Kf, torch.Generator().manual_seed(0)).to(FX.device)
                gx = (fx + ETA * (FX @ xi)).cpu().numpy()
                gy = (fy + ETA * (FY @ xi)).cpu().numpy()
                return float(M[np.argsort(gx), np.argsort(gy)].mean())

        c_sl, t_sl = timeit(ev)
        ex, t_ex = timeit(lambda: BE.exact_ot_M(M), warmup=1, repeats=3)
        aa = np.ones(n) / n; Mn = M / M.max()
        sink = {}
        for e in EPS_GRID:
            P, t_s = timeit(lambda e=e: ot.sinkhorn(aa, aa, Mn, e, numItermax=10_000,
                                                    stopThr=1e-9, warn=False),
                            warmup=1, repeats=3)
            sink[str(e)] = dict(ratio=float((P * M).sum() / ex), seconds=t_s)
        rows.append(dict(n=n, exact=ex, t_exact=t_ex, slicer_ratio=c_sl / ex,
                         t_slicer=t_sl, sinkhorn=sink))
        print("  n=%-5d exact %.3fs | evaluate carried slicer %.2f ms | "
              "cheapest Sinkhorn at least as good: %s"
              % (n, t_ex, 1000 * t_sl,
                 min(((v["seconds"], k) for k, v in sink.items()
                      if v["ratio"] <= c_sl / ex), default=("none", ""))))
    out = dict(rows=rows, config=dict(seed=seed, eta=ETA, ns=list(NS),
                                      hardware=dict(platform=platform.platform(),
                                                    torch_threads=int(torch.get_num_threads()))))
    json.dump(out, open("results/cost_eta.json", "w"), indent=1)
    print("wrote results/cost_eta.json")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    main()

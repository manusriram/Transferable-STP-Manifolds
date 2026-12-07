"""
run_scale_controls.py -- two controls that test whether reported effects are
properties of the construction or of the slicer's unconstrained output scale.

(A) warm_vs_cold_bounded
    The unconstrained MLP's output grows to 1e3-1e4 along the chain while the
    LapSum smoothing scale alpha is fixed at 5. A warm-started net therefore
    enters each new task with a soft permutation that is numerically a hard
    sort, and a cold net does not. That is an alternative explanation for
    "warm-starting converges worse" which has nothing to do with warm-starting.
    Re-running both arms with the spectrally normalized slicer, whose output
    range does not grow, separates the two.

(B) best_of_n_mlp
    The paper's transfer comparison is a trained network against an untrained
    one, and concludes from a LINEAR control that "what the 1500 steps buy is
    the nonlinear class, not the optimization". That conclusion is drawn in the
    linear class and asserted about the nonlinear one. The matching control is
    min-SWGG's protocol at the nonlinear hypothesis class: keep the best of N
    randomly initialized MLPs, no training at all.

Usage:  python3 run.py experiments/controls/run_scale_controls.py --stage all --seeds 5 --epochs 1500
"""

import argparse, copy, json, os, time
import numpy as np
import torch

import bumpy_experiment as BE
import transfer_experiment as TE
from bounded_slicer import BoundedSlicer

DEVICE = TE.DEVICE
SEED0 = BE.SEED0


def warm_vs_cold_bounded(seeds=5, T=7, n=256, epochs=1500, deg=10.0, Kf=8,
                         t_ratio=0.05, N=20000, k=16, p=2, B=1.0, verbose=True):
    """Warm and cold converged costs under the scale-controlled slicer."""
    out = {"warm": [], "cold": [], "exact": [], "range_warm": [], "range_cold": [],
           "config": dict(seeds=seeds, T=T, n=n, epochs=epochs, deg_per_task=deg,
                          Kf=Kf, N=N, k=k, p=p, B=B, slicer="bounded")}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = BE.build_geometry(s, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
        rng = np.random.default_rng(SEED0 + s)
        tasks = BE.manifold_tasks(g, n=n, T=T, deg=deg, rng=rng)
        w_row, c_row, e_row, rw_row, rc_row = [], [], [], [], []
        prev = None
        for t, (ix, iy) in enumerate(tasks):
            FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
            e_row.append(BE.exact_ot_M(M))
            # cold
            cm, cold = BE.train_slicer_M(BoundedSlicer(Kf, B=B).to(DEVICE), FX, FY,
                                         Mt, epochs=epochs, eta=0.0,
                                         seed=SEED0 + s + 77777)
            c_row.append(cold)
            with torch.no_grad():
                rc_row.append(float(cm(FX).squeeze().abs().max()))
            # warm
            wm = BoundedSlicer(Kf, B=B).to(DEVICE)
            if prev is not None:
                wm.load_state_dict(prev)
            wm, warm = BE.train_slicer_M(wm, FX, FY, Mt, epochs=epochs, eta=0.0,
                                         seed=SEED0 + s)
            w_row.append(warm)
            with torch.no_grad():
                rw_row.append(float(wm(FX).squeeze().abs().max()))
            prev = copy.deepcopy(wm.state_dict())
        for key, row in zip(["warm", "cold", "exact", "range_warm", "range_cold"],
                            [w_row, c_row, e_row, rw_row, rc_row]):
            out[key].append(row)
        if verbose:
            print(f"  seed {s}: {time.time()-t0:.0f}s  warm={np.round(w_row,3)}  "
                  f"cold={np.round(c_row,3)}  |f|max warm={max(rw_row):.2f}")
    return out


@torch.no_grad()
def best_of_n_mlp(seeds=5, T=7, n=256, Kf=8, t_ratio=0.05, N=20000, k=16, p=2,
                  n_draws=(1, 16, 256, 1024), verbose=True):
    """min-SWGG's protocol at the nonlinear class: best of N untrained MLPs."""
    out = {"rows": [], "config": dict(seeds=seeds, T=T, n=n, Kf=Kf, N=N, k=k, p=p,
                                      n_draws=list(n_draws))}
    biggest = max(n_draws)
    for s in range(seeds):
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = BE.build_geometry(s, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
        rng = np.random.default_rng(SEED0 + s)
        tasks = BE.manifold_tasks(g, n=n, T=T, rng=rng)
        for t, (ix, iy) in enumerate(tasks):
            FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
            t0 = time.time()
            costs = []
            for i in range(biggest):
                m = BE.new_slicer_phi(Kf)
                costs.append(TE.stp_cost(m, FX, FY, Mt, a, a)[0])
            el = time.time() - t0
            c = np.array(costs)
            row = dict(seed=s, task=t, exact=BE.exact_ot_M(M),
                       seconds_per_draw=el / biggest)
            for nd in n_draws:
                row[f"best_{nd}"] = float(c[:nd].min())
            out["rows"].append(row)
        if verbose:
            r = out["rows"][-1]
            print(f"  seed {s}: best-of-1 {r['best_1']/r['exact']:.2f}x  "
                  f"best-of-1024 {r['best_1024']/r['exact']:.2f}x exact OT "
                  f"({1000*r['seconds_per_draw']:.1f} ms/draw)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "warmcold", "bestof"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1500)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    if a.stage in ("all", "bestof"):
        print("=== best of N untrained MLPs (min-SWGG protocol, nonlinear class) ===")
        r = best_of_n_mlp(seeds=a.seeds)
        json.dump(r, open("results/best_of_n_mlp.json", "w"), indent=1)
        print("wrote results/best_of_n_mlp.json")
    if a.stage in ("all", "warmcold"):
        print("=== warm vs cold under the scale-controlled slicer ===")
        r = warm_vs_cold_bounded(seeds=a.seeds, epochs=a.epochs)
        json.dump(r, open("results/warm_cold_bounded.json", "w"), indent=1)
        print("wrote results/warm_cold_bounded.json")

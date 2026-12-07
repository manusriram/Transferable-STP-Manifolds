"""
run_alpha_tracking.py -- separate "warm-starting hurts" from "the smoothing scale
stops matching the slicer's scale", in a class that is actually good.

The previous test of this used the spectrally normalized slicer, which converges
to about 2.3x exact OT -- worse than the best of 1024 UNTRAINED MLPs (2.14x). In
that class warm and cold both sit at the training-free floor, so the absence of a
warm/cold gap may be restriction of range rather than evidence about warm starts.

The mechanism actually proposed is that the unconstrained MLP's output range grows
to 1e3-1e4 along the chain while the LapSum smoothing scale alpha is fixed, so a
warm-started net enters each task with a soft permutation that is numerically a
hard sort. The direct fix keeps the unconstrained MLP -- so the class still reaches
~1.2x -- and makes the smoothing scale-free by standardizing the slicer values
before the soft permutation. The induced plan depends on f only through orderings,
which standardization preserves, so this changes the surrogate and not the object.

Three arms, all on M_h:
  fixed_alpha       warm vs cold with alpha = 5 on raw values (the paper's setting)
  tracked_alpha     warm vs cold with values standardized before LapSum
  linear_surrogate  a LINEAR slicer <theta, Phi> trained with the SAME surrogate
                    and budget, so the class comparison is not confounded by
                    optimizer quality

Usage:  python3 run.py experiments/controls/run_alpha_tracking.py --stage all --seeds 5 --epochs 1500
"""

import argparse, copy, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import bumpy_experiment as BE
import transfer_experiment as TE
from softsort import SoftSort_p2 as SoftSort
from lapsum import soft_permutation

DEVICE = TE.DEVICE
SEED0 = BE.SEED0


class LinearSlicer(nn.Module):
    """f(x) = <theta, Phi(x)>, trained with the same surrogate as the MLP."""

    def __init__(self, K):
        super().__init__()
        self.theta = nn.Parameter(torch.randn(K) / np.sqrt(K))

    def forward(self, F):
        return F @ self.theta


def train(model, FX, FY, Mt, epochs=1500, lr=1e-3, alpha=5.0, track_alpha=False,
          seed=0):
    """The paper's two-pass LapSum estimator, optionally standardizing the slicer
    values before the soft permutation so the smoothing scale follows the slicer."""
    n = FX.shape[0]
    a = torch.ones(n, device=DEVICE) / n
    hardsort = SoftSort(hard=True)
    alpha_t = torch.tensor(float(alpha))
    opt = optim.AdamW(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.StepLR(opt, step_size=500, gamma=0.9)
    model_avg = copy.deepcopy(model)
    for q in model_avg.parameters():
        q.requires_grad_(False)

    def val(m, F):
        v = m(F).squeeze()
        if track_alpha:
            v = v / (v.std() + 1e-12)      # ordering-preserving, so the plan is unchanged
        return v

    for ep in range(epochs):
        TE._sync(model, model_avg)
        model_avg.eval(); model.train()
        opt.zero_grad()
        idx = torch.tensor(np.random.permutation(n), device=DEVICE)
        idy = torch.tensor(np.random.permutation(n), device=DEVICE)
        Xb, Yb = FX[idx], FY[idy]
        Px = soft_permutation(val(model, Xb), alpha=alpha_t)
        Px = torch.maximum(Px, torch.tensor(1e-6, device=Px.device))
        Py = hardsort(val(model_avg, Yb).unsqueeze(0)).squeeze()
        P1 = Px.T @ Py
        Px2 = hardsort(val(model_avg, Xb).unsqueeze(0)).squeeze()
        Py2 = soft_permutation(val(model, Yb), alpha=alpha_t)
        Py2 = torch.maximum(Py2, torch.tensor(1e-6, device=Py2.device))
        P2 = Px2.T @ Py2
        loss = (((P1 + P2) / 2) * Mt[idx][:, idy]).sum() / n
        loss.backward(); opt.step(); sched.step()
    return model, TE.stp_cost(model, FX, FY, Mt, a, a)[0]


def warm_cold(seeds=5, T=7, n=256, epochs=1500, Kf=8, t_ratio=0.05, N=20000,
              k=16, p=2, track_alpha=False, linear=False, verbose=True):
    tag = ("linear" if linear else "mlp") + ("/tracked" if track_alpha else "/fixed")
    out = {"warm": [], "cold": [], "exact": [], "range_warm": [],
           "config": dict(seeds=seeds, T=T, n=n, epochs=epochs, Kf=Kf, N=N, k=k,
                          p=p, track_alpha=track_alpha, linear=linear)}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = BE.build_geometry(s, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
        rng = np.random.default_rng(SEED0 + s)
        tasks = BE.manifold_tasks(g, n=n, T=T, rng=rng)
        mk = (lambda: LinearSlicer(Kf).to(DEVICE)) if linear else (lambda: BE.new_slicer_phi(Kf))
        w_row, c_row, e_row, r_row = [], [], [], []
        prev = None
        for t, (ix, iy) in enumerate(tasks):
            FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
            e_row.append(BE.exact_ot_M(M))
            _, cold = train(mk(), FX, FY, Mt, epochs=epochs,
                            track_alpha=track_alpha, seed=SEED0 + s + 77777)
            c_row.append(cold)
            wm = mk()
            if prev is not None:
                wm.load_state_dict(prev)
            wm, warm = train(wm, FX, FY, Mt, epochs=epochs,
                             track_alpha=track_alpha, seed=SEED0 + s)
            w_row.append(warm)
            with torch.no_grad():
                r_row.append(float(wm(FX).squeeze().abs().max()))
            prev = copy.deepcopy(wm.state_dict())
        for key, row in zip(["warm", "cold", "exact", "range_warm"],
                            [w_row, c_row, e_row, r_row]):
            out[key].append(row)
        if verbose:
            e = np.array(e_row)
            print(f"  {tag} seed {s}: {time.time()-t0:.0f}s  "
                  f"warm/exact={np.round(np.array(w_row)/e,2)}  "
                  f"cold/exact={np.round(np.array(c_row)/e,2)}  |f|max={max(r_row):.1f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "fixed", "tracked", "linear"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1500)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    if a.stage in ("all", "tracked"):
        print("=== warm vs cold, unconstrained MLP, alpha tracking ||f|| ===")
        json.dump(warm_cold(seeds=a.seeds, epochs=a.epochs, track_alpha=True),
                  open("results/warm_cold_tracked.json", "w"), indent=1)
        print("wrote results/warm_cold_tracked.json")
    if a.stage in ("all", "linear"):
        print("=== linear slicer, SAME surrogate and budget as the MLP ===")
        json.dump(warm_cold(seeds=a.seeds, epochs=a.epochs, linear=True),
                  open("results/linear_same_surrogate.json", "w"), indent=1)
        print("wrote results/linear_same_surrogate.json")

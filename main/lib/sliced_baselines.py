"""
sliced_baselines.py -- training-free sliced baselines.

The paper's optimized slicer costs 1500 AdamW steps per task. Without a
training-free comparator there is no way to judge whether that buys anything,
and min-SWGG (Mahey et al., 2023) is the obvious one: draw N random directions,
lift the 1-D monotone plan for each, keep the cheapest. On a manifold the
direction is drawn in feature space, so the same code covers the ambient
inclusion on S^2 and the spectral map on M_h.

Two variants:
  * `min_swgg`          -- linear slices <theta, Phi(x)>, theta uniform on S^{K-1}
  * `min_swgg_features` -- the same, but restricted to single coordinates of Phi,
                           which is the cheapest possible generalized slice

Both report the wall clock actually spent, so the comparison against 1500 AdamW
steps is in matched units.
"""

import time
import numpy as np
import ot


def _lift_cost(fx, fy, M):
    """Cost of the plan induced by slicer values fx, fy under ground cost M."""
    ox, oy = np.argsort(fx), np.argsort(fy)
    return float(M[ox, oy].mean())


def min_swgg(FX, FY, M, n_slices=256, seed=0, return_best=False):
    """Best of `n_slices` random linear slices in feature space."""
    rng = np.random.default_rng(seed)
    K = FX.shape[1]
    theta = rng.normal(size=(n_slices, K))
    theta /= np.linalg.norm(theta, axis=1, keepdims=True)
    t0 = time.time()
    costs = np.empty(n_slices)
    for s in range(n_slices):
        costs[s] = _lift_cost(FX @ theta[s], FY @ theta[s], M)
    el = time.time() - t0
    best = int(np.argmin(costs))
    out = dict(cost=float(costs[best]), n_slices=n_slices, seconds=el,
               mean=float(costs.mean()), worst=float(costs.max()))
    if return_best:
        out["theta"] = theta[best].tolist()
    return out


def min_swgg_features(FX, FY, M):
    """Best single feature coordinate -- the cheapest generalized slice there is."""
    t0 = time.time()
    costs = [_lift_cost(FX[:, k], FY[:, k], M) for k in range(FX.shape[1])]
    return dict(cost=float(np.min(costs)), n_slices=FX.shape[1],
                seconds=time.time() - t0, mean=float(np.mean(costs)),
                worst=float(np.max(costs)))


def min_swgg_optimized(FX, FY, M, n_restarts=8, n_steps=200, lr=0.05, seed=0):
    """A direction-OPTIMIZED linear slicer. NOT min-SWGG as published.

    Mahey et al. optimize theta by descending a smoothed surrogate of the sliced
    cost. This hill-climbs the exact hard-sort cost from n_restarts random starts
    with a shrinking step: no differentiable surrogate, so the comparison to the
    MLP is about the hypothesis class and not about the smoother. Because it
    optimizes the true objective rather than a surrogate of it, it is best read
    as an upper bound on what optimizing a single direction can buy on this task,
    and it should not be labelled with their method's name.

    Comparing a trained nonlinear slicer against unoptimized random slices would
    conflate "optimization helps" with "nonlinearity helps"; this separates them.
    """
    rng = np.random.default_rng(seed)
    K = FX.shape[1]
    t0 = time.time()
    best_c, best_t = np.inf, None
    for r in range(n_restarts):
        th = rng.normal(size=K); th /= np.linalg.norm(th)
        c = _lift_cost(FX @ th, FY @ th, M)
        step = lr
        for it in range(n_steps):
            cand = th + step * rng.normal(size=K)
            cand /= np.linalg.norm(cand)
            cc = _lift_cost(FX @ cand, FY @ cand, M)
            if cc < c:
                th, c = cand, cc
            else:
                step *= 0.98
        if c < best_c:
            best_c, best_t = c, th
    return dict(cost=float(best_c), seconds=time.time() - t0,
                n_restarts=n_restarts, n_steps=n_steps,
                theta=best_t.tolist())


def carried_direction(theta, FX, FY, M):
    """Cost of a direction carried from another task -- the linear analogue of
    transferring the MLP. If this transfers as well as the MLP does, the MLP is
    not what makes transfer work."""
    th = np.asarray(theta, dtype=float)
    t0 = time.time()
    c = _lift_cost(FX @ th, FY @ th, M)
    return dict(cost=float(c), seconds=time.time() - t0)


def exact_ot(M):
    n, m = M.shape
    a, b = np.ones(n) / n, np.ones(m) / m
    t0 = time.time()
    c = float(ot.emd2(a, b, M))
    return dict(cost=c, seconds=time.time() - t0)


def sweep(FX, FY, M, slice_counts=(16, 64, 256, 1024), seed=0):
    """min-SWGG across budgets, plus the coordinate baseline and exact OT."""
    return dict(
        exact=exact_ot(M),
        coords=min_swgg_features(FX, FY, M),
        swgg={str(n): min_swgg(FX, FY, M, n_slices=n, seed=seed)
              for n in slice_counts},
    )

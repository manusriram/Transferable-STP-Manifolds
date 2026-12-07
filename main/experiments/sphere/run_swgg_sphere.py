"""
run_swgg_sphere.py -- the training-free sliced baseline on S^2.

Section~4.1 measures the best of N random directions on M_h only, so the S^2
panel of Figure 3 has no informative comparator: the only baseline drawn there
is a randomly initialized MLP, which is the weakest slicer the paper measures.
This runs the same sweep on the spherical task sequence, with the ambient
inclusion as the feature map (the S^2 experiment's own Phi) and the geodesic
cost d(x,y) = arccos<x,y>.

No training is involved, so this is cheap.

Usage:  python3 run.py experiments/sphere/run_swgg_sphere.py --seeds 5
"""

import argparse, json, os
import numpy as np

import sliced_baselines as SB
import transfer_experiment as TE

SEED0 = 12345


def swgg_sphere(seeds=5, T=7, n=256, p=2, slice_counts=(16, 64, 256, 1024),
                verbose=True):
    out = {"rows": [], "config": dict(seeds=seeds, T=T, n=n, p=p,
                                      slice_counts=list(slice_counts),
                                      feature_map="ambient inclusion S^2 -> R^3",
                                      cost="arccos<x,y>^p")}
    for s in range(seeds):
        np.random.seed(SEED0 + s)
        rng = np.random.default_rng(SEED0 + s)
        tasks = TE.make_tasks(n=n, T=T, rng=rng)
        for t, (X, Y) in enumerate(tasks):
            M = np.arccos(np.clip(X @ Y.T, -1.0, 1.0)) ** p
            r = SB.sweep(X, Y, M, slice_counts=slice_counts, seed=s)
            r.update(seed=s, task=t)
            out["rows"].append(r)
        if verbose:
            last = out["rows"][-1]
            print("  seed %d: exact %.3f  coords %.3f  swgg1024 %.3f (%.2f s)"
                  % (s, last["exact"]["cost"], last["coords"]["cost"],
                     last["swgg"]["1024"]["cost"], last["swgg"]["1024"]["seconds"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    print("=== training-free sliced baseline on S^2 ===")
    r = swgg_sphere(seeds=a.seeds)
    json.dump(r, open("results/swgg_baseline_sphere.json", "w"), indent=1)
    ex = np.array([x["exact"]["cost"] for x in r["rows"]])
    for nm in ("16", "64", "256", "1024"):
        c = np.array([x["swgg"][nm]["cost"] for x in r["rows"]])
        sec = np.mean([x["swgg"][nm]["seconds"] for x in r["rows"]])
        print("  best of %-5s random directions: %.3fx exact OT  (%.1f ms)"
              % (nm, (c / ex).mean(), 1000 * sec))
    co = np.array([x["coords"]["cost"] for x in r["rows"]])
    print("  best single ambient coordinate : %.3fx exact OT" % (co / ex).mean())
    print("wrote results/swgg_baseline_sphere.json")

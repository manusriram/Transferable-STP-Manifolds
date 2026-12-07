"""
run_linear_transfer.py -- does the transfer phenomenon need the MLP?

Two arms across the M_h task sequence, both linear in Phi:
  optimized  min-SWGG with the direction optimized on task t (Mahey et al.)
  carried    the direction optimized on task t-1, evaluated on task t

If `carried` tracks `optimized` as closely as the MLP's transferred arm tracks
its converged arm, then transferability is a property of the construction rather
than of the network, and the MLP is not what makes it work.
"""
import json, os, numpy as np
import bumpy_experiment as BE
import sliced_baselines as SB

SEED0 = BE.SEED0

def run(seeds=5, T=7, n=256, Kf=8, t_ratio=0.05, N=20000, k=16, p=2, verbose=True):
    out = {"optimized": [], "carried": [], "random_dir": [], "exact": [],
           "seconds_opt": [],
           "config": dict(seeds=seeds, T=T, n=n, Kf=Kf, N=N, k=k, p=p)}
    for s in range(seeds):
        np.random.seed(SEED0 + s)
        g = BE.build_geometry(s, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
        rng = np.random.default_rng(SEED0 + s)
        tasks = BE.manifold_tasks(g, n=n, T=T, rng=rng)
        op, ca, rd, ex, sec = [], [], [], [], []
        prev_theta = None
        for t, (ix, iy) in enumerate(tasks):
            M = g.geo_block(ix, iy) ** p
            FX, FY = g.Phi[ix], g.Phi[iy]
            o = SB.min_swgg_optimized(FX, FY, M, seed=SEED0 + s + t)
            op.append(o["cost"]); sec.append(o["seconds"])
            ca.append(float("nan") if prev_theta is None
                      else SB.carried_direction(prev_theta, FX, FY, M)["cost"])
            rd.append(SB.min_swgg(FX, FY, M, n_slices=1, seed=SEED0 + s + t)["cost"])
            ex.append(SB.exact_ot(M)["cost"])
            prev_theta = o["theta"]
        for key, row in zip(["optimized", "carried", "random_dir", "exact", "seconds_opt"],
                            [op, ca, rd, ex, sec]):
            out[key].append(row)
        if verbose:
            print(f"  seed {s}: optimized/exact={np.round(np.array(op)/np.array(ex),2)}  "
                  f"carried/exact={np.round(np.array(ca)/np.array(ex),2)}  "
                  f"({np.mean(sec):.2f}s per task)")
    return out

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    r = run()
    json.dump(r, open("results/linear_transfer.json", "w"), indent=1)
    print("wrote results/linear_transfer.json")

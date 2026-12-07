"""
run_scaling.py -- the three controls run 11 asks for.

(A) scaling.  Every experiment in the paper is at n = 256, where an exact solver
    returns the optimum in 4 ms and the O(n^3 log n) motivation of the
    introduction is never exercised. This measures cost AND wall clock for the
    exact solver, best-of-N random directions, the carried slicer and a trained
    slicer across n, so the claim "sliced plans are the cheaper object" can be
    checked where it is supposed to hold.

(B) warm-chain entropy.  The range/entropy trace reported previously used a
    single cold task (range ~2e3). The regime that matters is the END of a
    six-task warm chain, where the range reaches 1.4e4. This traces that.

(C) matched-dimension feature map.  The arm isolating the feature map from the
    ground cost compared Phi_{K,t} at K = 8 against ambient coordinates in R^3,
    so it confounded the map with input dimension and conditioning. This adds
    K = 3 (matching the ambient dimension) and an ambient input zero-padded to
    R^8 (matching the intrinsic dimension).

Usage:  python3 run.py experiments/controls/run_scaling.py --stage all
"""

import argparse, copy, json, os, time
import numpy as np
import torch

import bumpy_sphere as B
import bumpy_experiment as BE
import sphere_utils as S
import transfer_experiment as TE
import sliced_baselines as SB
import ot
import platform

DEVICE = TE.DEVICE

# The regularization sweep must BRACKET the carried slicer's quality on both
# sides, or the matched-quality speedup is only an upper bound: if every eps we
# run is more accurate than the slicer, the matched eps is coarser than all of
# them, and coarser is faster. 0.2 and 0.1 supply the other side.
# Sinkhorn is a TWO-parameter method and the matched-quality comparison has to
# be made against the frontier of both: eps bounds the cost it can reach, the
# stopping tolerance decides how much of that bound is realized and what it
# costs. Sweeping eps alone gives an upper bound on the cheapest Sinkhorn at a
# given quality, because a looser tolerance at the same eps is cheaper and may
# already be good enough. 1e-9 on the marginal is far tighter than anyone needs
# for a plan that is tens of percent from optimal.
def timeit(fn, warmup=2, repeats=11):
    """Median and spread of a repeated, warmed-up call.

    Every timing in this file used to be one un-warmed invocation per (seed, n),
    quoted to three significant figures with no dispersion. The same 1500-step
    training measured elsewhere in the paper varies by a factor of 1.6 between
    runs, so a single shot cannot support the comparisons drawn from it. This
    warms up, repeats, and returns the median with the interquartile range and
    the minimum, so the timings carry their own uncertainty.
    """
    for _ in range(warmup):
        out = fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    ts = np.sort(np.array(ts))
    return out, dict(median=float(np.median(ts)), min=float(ts[0]),
                     iqr=float(np.quantile(ts, .75) - np.quantile(ts, .25)),
                     repeats=repeats)


SINK_EPS = (0.2, 0.1, 0.05, 0.02, 0.01, 0.005)
SINK_THR = (1e-3, 1e-5, 1e-7, 1e-9)
# Drift angles for the carried slicer, in degrees away from the parent's task.
DRIFT_DEGS = (10.0, 30.0)
SINK_MAXITER = 10_000
SEED0 = BE.SEED0
ROUGH = dict(max_h=0.95, L=3)


# ------------------------------------------------------------------ (A)
def scaling(seeds=5, ns=(256, 1024, 2048, 4096), epochs=1500, Kf=8, N=60000,
            k=16, p=2, n_slices=1024, exact_max_n=4096, verbose=True):
    """Cost and wall clock against n, for the three ways of getting a plan.

    The slicer is trained ONCE per seed at n = 256 and then carried to every n:
    that is the situation the construction is for, and it is what makes the
    comparison meaningful, since training at each n separately would cost more
    than the exact solver at every size we can reach.

    Exact OT uses a raised numItermax; POT's default cap is hit at n >= 2048 and
    silently returns a non-optimal plan, which would inflate the denominator.
    n is capped at 4096: the geodesic block needs one single-source Dijkstra per
    source point, so the cost of building the ground metric, not of the transport
    solve, is what limits the sizes reachable here.
    """
    out = {"rows": [], "config": dict(
        seeds=seeds, ns=list(ns), epochs=epochs, Kf=Kf, N=N, k=k, p=p,
        n_slices=n_slices, exact_max_n=exact_max_n, parent_trained_at=256,
        hardware=dict(platform=platform.platform(),
                      processor=platform.processor() or platform.machine(),
                      torch_device=str(DEVICE),
                      torch_threads=int(torch.get_num_threads())))}
    for s in range(seeds):
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = BE.build_geometry(s, N=N, k=k, Kf=Kf)
        rng = np.random.default_rng(SEED0 + s)
        base0 = TE.make_tasks(n=256, T=1, rng=rng)[0]
        ix0 = g.snap_unique(base0[0], k_cand=48)
        iy0 = g.snap_unique(base0[1], k_cand=48)
        FX0, FY0, Mt0, a0, _ = BE.task_tensors(g, ix0, iy0, p)
        t0 = time.time()
        parent, _ = BE.train_slicer_M(BE.new_slicer_phi(Kf), FX0, FY0, Mt0,
                                      epochs=epochs, eta=0.0, seed=SEED0 + s)
        t_train = time.time() - t0
        for n in ns:
            rng2 = np.random.default_rng(SEED0 + s + 5000)
            base = TE.make_tasks(n=n, T=1, rng=rng2)[0]
            # The parent is trained at t = 0 and the evaluation task is also
            # drawn at t = 0, so without this arm every number in this table is
            # at tau ~ 0: fresh draws from the SAME source and target the parent
            # saw, differing only by sampling. The efficiency claim is about
            # reusing a parent across problems, and problems that differ only by
            # resampling are the easiest case there is. These arms rotate the
            # task away from the parent by 10 and 30 degrees, which is the drift
            # per task and three times it in the transfer experiments.
            drift_arms = {}
            for deg in DRIFT_DEGS:
                Rm = S.rotation_matrix_axis((1.0, 0.3, -0.2), np.deg2rad(deg))
                kc_d = max(64, 8 * int(np.ceil(n / 64)))
                ixd = g.snap_unique(base[0] @ Rm.T, k_cand=kc_d)
                iyd = g.snap_unique(base[1] @ Rm.T, k_cand=kc_d)
                Md = g.geo_block(ixd, iyd) ** p
                FXd, FYd, Mtd, ad, _ = BE.task_tensors(g, ixd, iyd, p)
                cd, td = timeit(lambda: TE.stp_cost(parent, FXd, FYd, Mtd, ad, ad)[0])
                drift_arms[str(deg)] = dict(
                    carried=cd, exact=BE.exact_ot_M(Md), t_carried=td["median"])
            kc = max(64, 8 * int(np.ceil(n / 64)))
            ix = g.snap_unique(base[0], k_cand=kc)
            iy = g.snap_unique(base[1], k_cand=kc)
            M = g.geo_block(ix, iy) ** p
            FX, FY, Mt, a, _ = BE.task_tensors(g, ix, iy, p)
            carried, tc = timeit(lambda: TE.stp_cost(parent, FX, FY, Mt, a, a)[0])
            t_carried = tc["median"]
            sw = SB.min_swgg(g.Phi[ix], g.Phi[iy], M, n_slices=n_slices, seed=s)
            # entropic OT: the solver a practitioner actually reaches for at this
            # size. Swept over regularization so the comparison is at matched
            # plan quality rather than at an arbitrary epsilon.
            sink = {}
            aa = np.ones(n) / n
            Mn = M / M.max()
            # The grid must BRACKET the carried slicer's quality on both sides,
            # or the matched-quality speedup is only an upper bound: every
            # epsilon we ran being more accurate than the slicer means the
            # matched epsilon is coarser than any of them, and coarser is
            # faster. 0.2 and 0.1 supply the other side of the bracket.
            # numItermax was 2000 with warn=False, which silently accepts a
            # non-converged plan -- the same failure mode this file is careful
            # about for the exact solver. Raised, and convergence is recorded.
            # Sinkhorn is a two-parameter method: the regularization sets the
            # best cost it can reach, the iteration budget sets how close it
            # gets and what it costs to get there. Reporting one (eps, budget)
            # pair picks a point on that surface and calls it "Sinkhorn". We
            # sweep both and keep the whole (cost, seconds) cloud, so the
            # matched-quality comparison can be made against the FRONTIER --
            # the cheapest configuration reaching a given quality -- rather
            # than against whichever point happened to be run.
            for reg in SINK_EPS:
                for thr in SINK_THR:
                    try:
                        t0 = time.time()
                        P = ot.sinkhorn(aa, aa, Mn, reg, numItermax=SINK_MAXITER,
                                        stopThr=thr, warn=False)
                        el = time.time() - t0
                        sink[f"{reg}@{thr}"] = dict(
                            eps=float(reg), stopThr=float(thr),
                            cost=float((P * M).sum()), seconds=el,
                            # POT's sinkhorn_knopp ends each sweep on the u-update
                            # u = 1/(Kp @ v), which makes the ROW marginal exact to
                            # rounding at every iterate. Recording it says nothing
                            # about convergence. The column marginal is the one the
                            # iteration is actually driving to zero.
                            col_err=float(np.abs(P.sum(0) - aa).max()),
                            row_err=float(np.abs(P.sum(1) - aa).max()))
                    except Exception as e:
                        sink[f"{reg}@{thr}"] = dict(
                            eps=float(reg), stopThr=float(thr),
                            cost=float("nan"), seconds=float("nan"),
                            error=type(e).__name__)
            if n <= exact_max_n:
                # the exact solve is slow enough that a handful of repeats is
                # the most we can afford; it is also the most reproducible of
                # the three, being a single call into a C solver
                ex, te = timeit(lambda: BE.exact_ot_M(M), warmup=1, repeats=3)
                t_exact = te["median"]
            else:
                ex, te = float("nan"), dict(median=float("nan"), min=float("nan"),
                                            iqr=float("nan"), repeats=0)
                t_exact = float("nan")
            row = dict(seed=s, n=n, exact=ex, t_exact=t_exact,
                       t_exact_stats=te, t_carried_stats=tc, drift=drift_arms,
                       carried=carried, t_carried=t_carried,
                       swgg=sw["cost"], t_swgg=sw["seconds"],
                       sinkhorn=sink, t_train_parent=t_train)
            out["rows"].append(row)
            if verbose:
                d = ex if ex == ex else min(carried, sw["cost"])
                print(f"  seed {s} n={n:>6}: exact {ex:.3f} ({t_exact:7.2f} s)  "
                      f"carried {carried/d:.2f}x ({1000*t_carried:6.1f} ms)  "
                      f"swgg {sw['cost']/d:.2f}x ({sw['seconds']:6.2f} s)")
    return out


# ------------------------------------------------------------------ (B)
def warm_chain_entropy_all(seeds=5, **kw):
    """All seeds, plus the COLD converged slicer's entropy on the same tasks --
    the arm the warm one must be compared against, not a random initialization."""
    return {str(s): warm_chain_entropy(seed=s, **kw) for s in range(seeds)}


def warm_chain_entropy(seed=0, T=7, n=256, epochs=1500, Kf=8, N=20000, k=16,
                       p=2, alpha=5.0, verbose=True):
    """Range and soft-permutation entropy at the END of each task of a WARM chain."""
    from softsort import SoftSort_p2 as SoftSort
    from lapsum import soft_permutation
    np.random.seed(SEED0 + seed); torch.manual_seed(SEED0 + seed)
    g = BE.build_geometry(seed, N=N, k=k, Kf=Kf)
    tasks = BE.manifold_tasks(g, n=n, T=T, rng=np.random.default_rng(SEED0 + seed))
    at = torch.tensor(float(alpha))
    model = BE.new_slicer_phi(Kf)
    out = {"task": [], "range": [], "entropy": [], "cost": [],
           "config": dict(seed=seed, T=T, n=n, epochs=epochs, Kf=Kf, alpha=alpha,
                          max_entropy=float(np.log(n)), chain="warm")}
    for t, (ix, iy) in enumerate(tasks):
        FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
        model, cost = BE.train_slicer_M(model, FX, FY, Mt, epochs=epochs,
                                        eta=0.0, seed=SEED0 + seed)
        with torch.no_grad():
            v = model(FX).squeeze()
            P = torch.clamp(soft_permutation(v, alpha=at), 1e-12, 1.0)
            H = float(-(P * torch.log(P)).sum(1).mean())
            rng_ = float(v.max() - v.min())
        # cold-converged comparison on the SAME task
        cm, ccost = BE.train_slicer_M(BE.new_slicer_phi(Kf), FX, FY, Mt,
                                      epochs=epochs, eta=0.0, seed=SEED0 + seed + 77777)
        with torch.no_grad():
            vc = cm(FX).squeeze()
            Pc = torch.clamp(soft_permutation(vc, alpha=at), 1e-12, 1.0)
            Hc = float(-(Pc * torch.log(Pc)).sum(1).mean())
            rngc = float(vc.max() - vc.min())
        out.setdefault("cold_entropy", []).append(Hc)
        out.setdefault("cold_range", []).append(rngc)
        out.setdefault("cold_cost", []).append(ccost)
        out["task"].append(t); out["range"].append(rng_)
        out["entropy"].append(H); out["cost"].append(cost)
        if verbose:
            print(f"  seed {seed} task {t}: warm range {rng_:7.0f} H={H:.3f} "
                  f"cost {cost:.3f}  |  cold range {rngc:7.0f} H={Hc:.3f} "
                  f"cost {ccost:.3f}")
    return out


# ------------------------------------------------------------------ (C)
ARMS = ("phi8", "phi3_trunc", "phi3_rebuilt", "ambient3", "ambient8", "ambient8_rot")


def _min_sep(F):
    """Smallest pairwise distance in feature space -- 0 means the map is not
    injective on this cloud, so the arm is not admissible under Prop. 13."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(F).query(F, k=2)
    return float(d[:, 1].min())


def matched_dim(seeds=5, T=7, n=256, epochs=1500, N=20000, k=16, p=2,
                rough=True, verbose=True):
    """Feature-map arms at matched input dimension, all with the geodesic cost.

    Two dimension-3 spectral arms, because they are not the same control:

      phi3_rebuilt  rebuilds the map at K=3. Since t = -2 log r/(lam_K - lam_1),
                    this ALSO changes the heat scale, so it varies dimension and
                    t together and cannot isolate either.
      phi3_trunc    keeps the first three coordinates of the K=8 map, at the K=8
                    value of t. This is the arm that isolates dimension.

    Likewise two ambient 8-D arms: zero-padding leaves five dead coordinates,
    which matches input WIDTH but not conditioning; ambient8_rot maps R^3 into
    R^8 by a fixed random orthonormal frame, which matches both.

    Injectivity of each feature map on the cloud is recorded, since an arm whose
    map is not injective is outside the standing class.
    """
    surf = dict(ROUGH) if rough else dict(max_h=0.3, L=8)
    out = {kk: [] for kk in ARMS}
    out["exact"] = []
    out["min_sep"] = []
    out["config"] = dict(seeds=seeds, T=T, n=n, epochs=epochs, N=N, k=k, p=p,
                         surface=surf, rough=rough, arms=list(ARMS))
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g8 = B.BumpySphere(s, N=N, k=k, **surf); g8.build_feature_map(K=8, t_ratio=0.05)
        g3 = B.BumpySphere(s, N=N, k=k, **surf); g3.build_feature_map(K=3, t_ratio=0.05)
        rgen = np.random.default_rng(SEED0 + s + 31337)
        Q = np.linalg.qr(rgen.normal(size=(8, 8)))[0][:, :3]      # R^3 -> R^8 isometry
        out["min_sep"].append(dict(
            phi8=_min_sep(g8.Phi), phi3_trunc=_min_sep(g8.Phi[:, :3]),
            phi3_rebuilt=_min_sep(g3.Phi), ambient3=_min_sep(g8.X),
            t_K8=float(g8.t), t_K3=float(g3.t)))
        tasks = BE.manifold_tasks(g8, n=n, T=T, rng=np.random.default_rng(SEED0 + s))
        rows = {kk: [] for kk in ARMS}; rows["exact"] = []
        for (ix, iy) in tasks:
            Mg = g8.geo_block(ix, iy) ** p
            Mgt = torch.tensor(Mg, dtype=torch.float32, device=DEVICE)
            a = torch.ones(n, device=DEVICE) / n
            rows["exact"].append(BE.exact_ot_M(Mg))
            arms = (
                ("phi8", (g8.Phi[ix], g8.Phi[iy])),
                ("phi3_trunc", (g8.Phi[ix][:, :3], g8.Phi[iy][:, :3])),
                ("phi3_rebuilt", (g3.Phi[ix], g3.Phi[iy])),
                ("ambient3", (g8.X[ix], g8.X[iy])),
                ("ambient8", (np.pad(g8.X[ix], ((0, 0), (0, 5))),
                              np.pad(g8.X[iy], ((0, 0), (0, 5))))),
                ("ambient8_rot", (g8.X[ix] @ Q.T, g8.X[iy] @ Q.T)))
            for name, (FXn, FYn) in arms:
                FXt = torch.tensor(np.ascontiguousarray(FXn),
                                   dtype=torch.float32, device=DEVICE)
                FYt = torch.tensor(np.ascontiguousarray(FYn),
                                   dtype=torch.float32, device=DEVICE)
                m, _ = BE.train_slicer_M(BE.new_slicer_phi(FXn.shape[1]), FXt, FYt,
                                         Mgt, epochs=epochs, eta=0.0, seed=SEED0 + s)
                rows[name].append(TE.stp_cost(m, FXt, FYt, Mgt, a, a)[0])
        for kk in rows:
            out[kk].append(rows[kk])
        if verbose:
            e = np.array(rows["exact"])
            print(f"  seed {s}: {time.time()-t0:.0f}s  " + "  ".join(
                f"{kk}={np.mean(np.array(rows[kk])/e):.2f}x" for kk in ARMS))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "scaling", "entropy", "matched", "matched_smooth"])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    if a.stage in ("all", "entropy"):
        print("=== warm-chain range and soft-permutation entropy ===")
        json.dump(warm_chain_entropy_all(seeds=5),
                  open("results/warm_chain_entropy.json", "w"), indent=1)
        print("wrote results/warm_chain_entropy.json")
    if a.stage in ("all", "matched"):
        print("=== feature-map arms at matched input dimension (ROUGH) ===")
        json.dump(matched_dim(seeds=5, rough=True),
                  open("results/matched_dim.json", "w"), indent=1)
        print("wrote results/matched_dim.json")
    if a.stage in ("all", "matched_smooth"):
        # Section 4.2 asserts the ordering is the same on the smooth surface;
        # nothing measured it there, so this measures it.
        print("=== feature-map arms at matched input dimension (SMOOTH M_h) ===")
        json.dump(matched_dim(seeds=5, rough=False),
                  open("results/matched_dim_smooth.json", "w"), indent=1)
        print("wrote results/matched_dim_smooth.json")
    if a.stage in ("all", "scaling"):
        print("=== scaling in n: cost and wall clock ===")
        json.dump(scaling(seeds=a.seeds), open("results/scaling.json", "w"), indent=1)
        print("wrote results/scaling.json")

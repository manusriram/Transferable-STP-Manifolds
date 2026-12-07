"""
bumpy_experiment.py -- min-STP transferability & slicer drift on the bumpy sphere M_h.

Stage 4 changes relative to transfer_experiment.py (everything else carries over):
  * cost matrix  : graph-geodesic block on M_h (Stage 1) instead of arccos<x,y>
  * slicer input : Phi(x) in R^K (Stage 2) instead of ambient coordinates
  * perturbation : W_xi(x) = <xi, Phi(x)>, xi ~ Lap_K(0, 2 I_K)   (eta > 0 enables it)

The task measures are the SAME drift sequence as before (vMF ring + spiral,
10 deg/task rotation, kappa annealing) drawn on the base sphere and snapped to
distinct cloud points; the manifold is fixed per seed.
"""

import argparse, json, os, time, copy
import numpy as np
import torch
import torch.optim as optim
import ot

import bumpy_sphere as B
import transfer_experiment as TE
from models import MLPWithSkipConnections
from softsort import SoftSort_p2 as SoftSort
from lapsum import soft_permutation

DEVICE = TE.DEVICE
SEED0 = 1000


# ----------------------------------------------------------------------
# geometry + tasks
# ----------------------------------------------------------------------
def build_geometry(seed, N=20000, k=16, Kf=8, t_ratio=0.05, L=8, s=2.0,
                   max_h=0.3, h_zero=False, verbose=False):
    g = B.BumpySphere(seed, N=N, k=k, L=L, s=s, max_h=max_h, h_zero=h_zero,
                      verbose=verbose)
    g.build_feature_map(K=Kf, t_ratio=t_ratio, verbose=verbose)
    return g


def manifold_tasks(g, n=256, T=7, deg=10.0, turns=3.0, kappa0=60.0,
                   kappa1=40.0, rng=None):
    """Base-sphere drift sequence (same as transfer_experiment) snapped to the cloud."""
    base = TE.make_tasks(n=n, T=T, deg_per_task=deg, turns=turns,
                         kappa0=kappa0, kappa1=kappa1, rng=rng)
    tasks = []
    for X, Y in base:
        ix = g.snap_unique(X)
        iy = g.snap_unique(Y)
        tasks.append((ix, iy))
    return tasks


def _feat(g, feat):
    """Slicer input: the intrinsic spectral map, or the ambient R^3 coordinates.

    The ambient inclusion is admissible by Cor. feature-map-two-tier and is
    available by construction, so it is the control that asks whether the
    intrinsic map earns its place.
    """
    return g.Phi if feat == "phi" else g.X


def task_tensors(g, ix, iy, p=2, feat="phi"):
    M = g.geo_block(ix, iy) ** p
    F = _feat(g, feat)
    FX = torch.tensor(F[ix], dtype=torch.float32, device=DEVICE)
    FY = torch.tensor(F[iy], dtype=torch.float32, device=DEVICE)
    Mt = torch.tensor(M, dtype=torch.float32, device=DEVICE)
    n = len(ix)
    a = torch.ones(n, device=DEVICE) / n
    return FX, FY, Mt, a, M


def exact_ot_M(M, numItermax=10_000_000):
    """Exact OT. numItermax is raised well above POT's default: at n >= 2048 the
    network simplex hits the default cap of 1e5 iterations and returns a
    non-optimal plan with a warning, which would silently inflate the exact-OT
    denominator and understate every ratio measured against it."""
    n, m = M.shape
    a, b = np.ones(n) / n, np.ones(m) / m
    return float(ot.emd2(a, b, M, numItermax=numItermax))


def w2_geo(g, ia, ib, Dfrom_a=None):
    """W_2 between empirical measures on cloud indices ia, ib with geodesic cost."""
    D = g.geo_block(ia, ib) if Dfrom_a is None else Dfrom_a[:, ib]
    n, m = len(ia), len(ib)
    a, b = np.ones(n) / n, np.ones(m) / m
    return float(np.sqrt(max(ot.emd2(a, b, D ** 2), 0.0)))


# ----------------------------------------------------------------------
# slicer on Phi(x)
# ----------------------------------------------------------------------
def new_slicer_phi(Kf, hidden=(64, 128, 128, 64)):
    return MLPWithSkipConnections(
        architecture=[Kf, *hidden, 1], activation="sin").to(DEVICE)


def _laplace_xi(Kf, gen, sigma2=2.0):
    """xi ~ Lap_K(0, sigma2 * I_K), the SYMMETRIC MULTIVARIATE Laplace.

    xi = sqrt(E) * Z with E ~ Exp(1) and Z ~ N(0, sigma2 I), which is the
    Gaussian scale mixture representation used in Remark `kernel-form`.

    NOT K iid one-dimensional Laplace coordinates, which is what this function
    used to return. That product law is a different distribution: its linear
    functionals are not Laplace (excess kurtosis 0.74 against Laplace's 3.0,
    two-sample KS p = 0 at 2e5 samples), so the identity

        <xi, Delta> ~ Lap_1(0, sqrt(1/2 Delta^T Sigma Delta))

    that Cor. `feature-map-two-tier` uses to derive c_- and c_+ does not hold
    for it; and it is not rotation invariant (KS p = 4e-45 comparing a
    canonical axis against a rotated one), so Props. `general-equivariance`
    and `equivariance` would be false for it. The scale-mixture form has both
    properties.
    """
    E = -torch.log(torch.rand(1, generator=gen))
    Z = torch.randn(Kf, generator=gen) * float(np.sqrt(sigma2))
    return torch.sqrt(E) * Z


def train_slicer_M(model, FX, FY, Mt, epochs=1500, lr=1e-3, alpha=5.0, eta=0.0,
                   seed=0, trace_every=0):
    """Identical two-pass LapSum / hard-sort estimator as transfer_experiment.train_slicer,
    but with precomputed cost Mt and feature inputs FX, FY; optional eta-perturbation
    g(x) = f(Phi(x)) + eta <xi, Phi(x)>, xi resampled every step."""
    n = FX.shape[0]
    a = torch.ones(n, device=DEVICE) / n
    hardsort = SoftSort(hard=True)
    alpha_t = torch.tensor(float(alpha))
    opt = optim.AdamW(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.StepLR(opt, step_size=500, gamma=0.9)
    gen = torch.Generator().manual_seed(seed)
    Kf = FX.shape[1]

    model_avg = copy.deepcopy(model)
    for q in model_avg.parameters():
        q.requires_grad_(False)

    # One xi per ITERATION, shared by both measures.  J_eta is an expectation
    # over lifts of a single perturbed slicer g_{eta,xi}; drawing xi separately
    # inside each call would perturb source and target by independent noise,
    # giving no common slicer and hence no lift.
    xi_cur = {"v": None}

    def f(m, F):
        out = m(F).squeeze()
        if eta > 0:
            out = out + eta * (F @ xi_cur["v"])
        return out

    trace = []
    for ep in range(epochs):
        if trace_every and (ep % trace_every == 0):
            trace.append((ep, TE.stp_cost(model, FX, FY, Mt, a, a)[0]))
        if eta > 0:
            xi_cur["v"] = _laplace_xi(Kf, gen).to(FX.device)
        TE._sync(model, model_avg)
        model_avg.eval(); model.train()
        opt.zero_grad()
        idx = torch.tensor(np.random.permutation(n), device=DEVICE)
        idy = torch.tensor(np.random.permutation(n), device=DEVICE)
        Xb, Yb = FX[idx], FY[idy]

        Px = soft_permutation(f(model, Xb), alpha=alpha_t)
        Px = torch.maximum(Px, torch.tensor(1e-6, device=Px.device))
        Py = hardsort(f(model_avg, Yb).unsqueeze(0)).squeeze()
        P1 = Px.T @ Py
        Px2 = hardsort(f(model_avg, Xb).unsqueeze(0)).squeeze()
        Py2 = soft_permutation(f(model, Yb), alpha=alpha_t)
        Py2 = torch.maximum(Py2, torch.tensor(1e-6, device=Py2.device))
        P2 = Px2.T @ Py2

        pi = (P1 + P2) / 2
        loss = (pi * Mt[idx][:, idy]).sum() / n
        loss.backward()
        opt.step(); sched.step()

    final = TE.stp_cost(model, FX, FY, Mt, a, a)[0]
    if trace_every:
        trace.append((epochs, final))
        return model, final, trace
    return model, final


# ----------------------------------------------------------------------
# Stage 1 calibration & Stage 3 distortion
# ----------------------------------------------------------------------
def run_calibration(N=20000, k=16, n=256, seeds=3):
    """Graph geodesic vs arccos<x,y> at h == 0 (validates the geometry stack)."""
    out = []
    for s in range(seeds):
        g0 = B.BumpySphere(seed=s, N=N, k=k, h_zero=True)
        rng = np.random.default_rng(SEED0 + s)
        tasks = manifold_tasks(g0, n=n, T=1, rng=rng)
        ix, iy = tasks[0]
        Dg = g0.geo_block(ix, iy)
        Dt = np.arccos(np.clip(g0.X[ix] @ g0.X[iy].T, -1.0, 1.0))
        ok = Dt > 1e-6
        rel = np.abs(Dg[ok] - Dt[ok]) / Dt[ok]
        out.append(dict(seed=s, rel_median=float(np.median(rel)), rel_mean=float(rel.mean()),
                        rel_p95=float(np.quantile(rel, .95)), rel_max=float(rel.max()),
                        ratio_mean=float((Dg[ok] / Dt[ok]).mean()), n_degenerate=int((~ok).sum()),
                        ot_graph=exact_ot_M(Dg ** 2), ot_true=exact_ot_M(Dt ** 2)))
    return out


def run_distortion(seed=0, Kf=8, t_ratio=0.05, N=20000, k=16, n_pairs=20000):
    g = build_geometry(seed, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
    d = g.distortion(n_pairs=n_pairs)
    return dict(seed=seed, Kf=Kf, t_ratio=t_ratio, t=float(g.t), lam=g.lam.tolist(),
                c_phi=d["c_phi"], L_phi=d["L_phi"], distortion=d["distortion"],
                c_phi_q01=d["c_phi_q01"], L_phi_q99=d["L_phi_q99"],
                dg=d["dg"].tolist(), dphi=d["dphi"].tolist())


def ablate_constants(seed=0, Ks=(4, 8, 16), t_ratios=(0.2, 0.05, 0.01), N=20000, k=16):
    """Prop. 23: t and K move c_Phi, L_Phi but not admissibility."""
    g = B.BumpySphere(seed, N=N, k=k)
    rows = []
    for Kf in Ks:
        for tr in t_ratios:
            g.build_feature_map(K=Kf, t_ratio=tr)
            d = g.distortion(n_pairs=10000)
            rows.append(dict(Kf=Kf, t_ratio=tr, t=float(g.t), c_phi=d["c_phi"],
                             L_phi=d["L_phi"], distortion=d["distortion"],
                             c_q01=d["c_phi_q01"], L_q99=d["L_phi_q99"]))
    return rows


# ----------------------------------------------------------------------
# Figure-1 analogue: transferability under drift on M_h
# ----------------------------------------------------------------------
def run_transfer(seeds=5, T=7, n=256, epochs=1500, deg=10.0, turns=3.0, Kf=8,
                 t_ratio=0.05, N=20000, k=16, eta=0.0, p=2, seed_start=0,
                 feat="phi", trace_every=25, verbose=True):
    res = {"random": [], "transferred": [], "transferred0": [], "exact": [],
           "drift": [], "final": [], "cold": [],
           "iters_warm": [], "iters_cold": [], "time_warm": [], "time_cold": [],
           "config": dict(seeds=seeds, T=T, n=n, epochs=epochs, deg_per_task=deg,
                          turns=turns, Kf=Kf, t_ratio=t_ratio, N=N, k=k, eta=eta, p=p,
                          seed_start=seed_start, feat=feat, trace_every=trace_every)}
    for s in range(seed_start, seed_start + seeds):
        t0 = time.time()
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = build_geometry(s, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
        rng = np.random.default_rng(SEED0 + s)
        tasks = manifold_tasks(g, n=n, T=T, deg=deg, turns=turns, rng=rng)
        ix0, iy0 = tasks[0]
        DX0, DY0 = g.geo_from(ix0), g.geo_from(iy0)

        r_row, x_row, e_row, d_row, f_row = [], [], [], [], []
        x0_row, c_row, iw_row, ic_row, tw_row, tc_row = [], [], [], [], [], []
        Kin = Kf if feat == "phi" else 3
        prev = None
        first = None
        for t, (ix, iy) in enumerate(tasks):
            FX, FY, Mt, a, M = task_tensors(g, ix, iy, p, feat=feat)
            e_row.append(exact_ot_M(M))
            d_row.append(w2_geo(g, ix0, ix, DX0) + w2_geo(g, iy0, iy, DY0))
            r_row.append(TE.stp_cost(new_slicer_phi(Kin), FX, FY, Mt, a, a)[0])
            model = new_slicer_phi(Kin)
            if prev is None:
                x_row.append(float("nan"))
            else:
                model.load_state_dict(prev)
                x_row.append(TE.stp_cost(model, FX, FY, Mt, a, a)[0])
            if first is None:
                x0_row.append(float("nan"))
            else:
                m0 = new_slicer_phi(Kin); m0.load_state_dict(first)
                x0_row.append(TE.stp_cost(m0, FX, FY, Mt, a, a)[0])

            tc0 = time.time()
            _, cold_final, cold_tr = train_slicer_M(
                new_slicer_phi(Kin), FX, FY, Mt, epochs=epochs, eta=eta,
                seed=SEED0 + s + 77777, trace_every=max(trace_every, 1))
            tc_row.append(time.time() - tc0); c_row.append(cold_final)

            tw0 = time.time()
            model, final, warm_tr = train_slicer_M(
                model, FX, FY, Mt, epochs=epochs, eta=eta, seed=SEED0 + s,
                trace_every=max(trace_every, 1))
            tw_row.append(time.time() - tw0); f_row.append(final)
            iw_row.append(TE.iters_to_target(warm_tr, cold_final))
            ic_row.append(TE.iters_to_target(cold_tr, cold_final))

            prev = copy.deepcopy(model.state_dict())
            if first is None:
                first = copy.deepcopy(model.state_dict())
        for key, row in zip(["random", "transferred", "transferred0", "exact",
                             "drift", "final", "cold", "iters_warm", "iters_cold",
                             "time_warm", "time_cold"],
                            [r_row, x_row, x0_row, e_row, d_row, f_row, c_row,
                             iw_row, ic_row, tw_row, tc_row]):
            res[key].append(row)
        if verbose:
            print(f"seed {s}: {time.time()-t0:.1f}s  rand={np.round(r_row,3)}  "
                  f"trans={np.round(x_row,3)}  exact={np.round(e_row,3)}")
    return res


# ----------------------------------------------------------------------
# eta > 0: bias of J_eta against STP, and transfer at fixed eta > 0
# ----------------------------------------------------------------------
def run_eta_bias(seed=0, T=3, n=256, epochs=1500, Kf=8, t_ratio=0.05, N=20000,
                 k=16, p=2, etas=(0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0),
                 n_mc=200, verbose=True):
    """Theorem quant-consistency predicts |J_eta - STP| -> 0 as eta -> 0, at a
    rate controlled by the tail constant.  For a slicer f trained at eta=0 we
    evaluate STP_p^p(mu,nu;f) exactly and J_eta(mu,nu;f) by Monte Carlo over xi,
    using ONE xi per sample shared by both measures, as the construction requires.

    No training is involved beyond producing f, so this is cheap and it is the
    one measurement in the paper that exercises a quantitative theorem in its
    own variable.
    """
    np.random.seed(SEED0 + seed); torch.manual_seed(SEED0 + seed)
    g = build_geometry(seed, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
    rng = np.random.default_rng(SEED0 + seed)
    tasks = manifold_tasks(g, n=n, T=T, rng=rng)
    gen = torch.Generator().manual_seed(SEED0 + seed)
    rows = []
    for t, (ix, iy) in enumerate(tasks):
        FX, FY, Mt, a, M = task_tensors(g, ix, iy, p)
        model, stp = train_slicer_M(new_slicer_phi(Kf), FX, FY, Mt,
                                    epochs=epochs, eta=0.0, seed=SEED0 + seed)
        # delta_f: min |f(z)-f(z')| over same-support pairs, the theorem's separation
        with torch.no_grad():
            fx = model(FX).squeeze().cpu().numpy()
            fy = model(FY).squeeze().cpu().numpy()
        sep = min(np.abs(np.diff(np.sort(fx))).min(), np.abs(np.diff(np.sort(fy))).min())
        row = dict(task=t, stp=float(stp), delta_f=float(sep), eta=[], J=[], bias=[])
        for eta in etas:
            vals = []
            reps = 1 if eta == 0 else n_mc
            for _ in range(reps):
                with torch.no_grad():
                    if eta == 0:
                        gx, gy = fx, fy
                    else:
                        xi = _laplace_xi(Kf, gen).to(FX.device)
                        gx = (model(FX).squeeze() + eta * (FX @ xi)).cpu().numpy()
                        gy = (model(FY).squeeze() + eta * (FY @ xi)).cpu().numpy()
                ox, oy = np.argsort(gx), np.argsort(gy)
                vals.append(float(M[ox, oy].mean()))
            J = float(np.mean(vals))
            row["eta"].append(float(eta)); row["J"].append(J)
            row["bias"].append(abs(J - float(stp)))
        rows.append(row)
        if verbose:
            print(f"  task {t}: STP={stp:.4f} delta_f={sep:.2e} "
                  f"bias={np.round(row['bias'], 4)}")
    return dict(rows=rows, config=dict(seed=seed, T=T, n=n, epochs=epochs, Kf=Kf,
                                       t_ratio=t_ratio, N=N, k=k, p=p,
                                       etas=list(etas), n_mc=n_mc))


# ----------------------------------------------------------------------
# Figure-2 analogue: slicer drift (center only) vs W_2 drift
# ----------------------------------------------------------------------
def run_drift(seeds=5, T=7, n=256, epochs=1500, deg=10.0, turns=3.0, Kf=8,
              t_ratio=0.05, N=20000, k=16, kappa0=60.0, kappa1=40.0, eta=0.0,
              p=2, m_eval=4096, seed_start=0, verbose=True):
    """f evaluated on a fixed subset of cloud points; CENTER ONLY (J_eta is invariant
    to adding a constant, not to rescaling). Standardized and raw stored for reference."""
    out = {"w2": [], "sup_center": [], "sup_std": [], "sup_raw": [],
           "config": dict(seeds=seeds, T=T, n=n, epochs=epochs, deg_per_task=deg,
                          turns=turns, Kf=Kf, t_ratio=t_ratio, N=N, k=k, kappa0=kappa0,
                          kappa1=kappa1, eta=eta, p=p, m_eval=m_eval,
                          seed_start=seed_start)}
    for s in range(seed_start, seed_start + seeds):
        t0 = time.time()
        np.random.seed(SEED0 + s); torch.manual_seed(SEED0 + s)
        g = build_geometry(s, N=N, k=k, Kf=Kf, t_ratio=t_ratio)
        rng = np.random.default_rng(SEED0 + s)
        tasks = manifold_tasks(g, n=n, T=T, deg=deg, turns=turns,
                               kappa0=kappa0, kappa1=kappa1, rng=rng)
        ix0, iy0 = tasks[0]
        DX0, DY0 = g.geo_from(ix0), g.geo_from(iy0)
        ev = np.random.default_rng(SEED0 + s).choice(g.N, m_eval, replace=False)
        Fev = torch.tensor(g.Phi[ev], dtype=torch.float32, device=DEVICE)

        model = new_slicer_phi(Kf)
        w2_row, vecs = [], []
        for t, (ix, iy) in enumerate(tasks):
            FX, FY, Mt, a, M = task_tensors(g, ix, iy, p)
            model, _ = train_slicer_M(model, FX, FY, Mt, epochs=epochs, eta=eta,
                                      seed=SEED0 + s)
            vecs.append(TE.eval_on_grid(model, Fev))
            w2_row.append(w2_geo(g, ix0, ix, DX0) + w2_geo(g, iy0, iy, DY0))

        v0 = vecs[0]
        c0 = v0 - v0.mean()
        s0 = TE._standardize(v0)
        out["w2"].append(w2_row)
        out["sup_center"].append([float(np.abs((v - v.mean()) - c0).max()) for v in vecs])
        out["sup_std"].append([float(np.abs(TE._standardize(v) - s0).max()) for v in vecs])
        out["sup_raw"].append([float(np.abs(v - v0).max()) for v in vecs])
        if verbose:
            print(f"seed {s}: {time.time()-t0:.1f}s  w2={np.round(w2_row,3)}  "
                  f"sup_c={np.round(out['sup_center'][-1],3)}")
    return out


# ----------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "calib", "distortion", "constants", "transfer",
                             "drift", "control", "ablateK", "ambient", "far",
                             "eta", "etabias"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--Kf", type=int, default=8)
    ap.add_argument("--t_ratio", type=float, default=0.05)
    ap.add_argument("--K", type=int, default=None, help="ablateK: run only this K")
    ap.add_argument("--tag", type=str, default="", help="suffix for chunked output json")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    R = "results/bumpy_"

    def dump(name, obj):
        path = R + name + a.tag + ".json"
        json.dump(obj, open(path, "w"), indent=1)
        print("wrote", path)

    kw = dict(seeds=a.seeds, seed_start=a.seed_start, epochs=a.epochs, Kf=a.Kf, t_ratio=a.t_ratio)
    if a.stage in ("all", "calib"):
        print("=== Stage 1 calibration (h == 0) ==="); dump("calibration", run_calibration())
    if a.stage in ("all", "distortion"):
        print("=== Stage 3 distortion ==="); dump("distortion", run_distortion(Kf=a.Kf, t_ratio=a.t_ratio))
    if a.stage in ("all", "constants"):
        print("=== Prop. 23 constants ablation ==="); dump("constants", ablate_constants())
    if a.stage in ("all", "transfer"):
        print("=== Figure 1 analogue: transferability ==="); dump("transfer", run_transfer(**kw))
    if a.stage in ("all", "drift"):
        print("=== Figure 2 analogue: slicer drift ==="); dump("drift", run_drift(**kw))
    if a.stage in ("all", "control"):
        print("=== no-drift control ===")
        dump("drift_control", run_drift(**kw, deg=0.0, kappa0=60.0, kappa1=60.0))
    if a.stage in ("all", "etabias"):
        print("=== Thm. quant-consistency: bias of J_eta vs eta ===")
        dump("eta_bias", run_eta_bias(Kf=a.Kf, t_ratio=a.t_ratio, epochs=a.epochs))
    if a.stage in ("all", "eta"):
        for e in (0.01, 0.1):
            print(f"=== transferability at eta={e} (Thm. transferability applies) ===")
            dump(f"transfer_eta{e}", run_transfer(**dict(kw, eta=e)))
    if a.stage in ("all", "ambient"):
        print("=== control: ambient R^3 coordinates as Phi ===")
        dump("transfer_ambient", run_transfer(**dict(kw, feat="ambient")))
    if a.stage in ("all", "far"):
        print("=== far-drift control: 30 deg/task (t=6 is 180 deg from t=0) ===")
        dump("transfer_far", run_transfer(**dict(kw, deg=30.0)))
    if a.stage in ("all", "ablateK"):
        for Kf in ((a.K,) if a.K else (4, 8, 16)):
            print(f"=== ablation: transferability, K={Kf} ===")
            kw2 = dict(kw); kw2["Kf"] = Kf
            dump(f"ablateK_{Kf}", run_transfer(**kw2))

"""
transfer_experiment.py -- Transferability under gradual drift on S^2.

Implements the Setup / Method paragraphs:
  * mu_t : equal-weight mixture of 6 vMF on a fixed latitude
  * nu_t : spherical spiral
  * task t: rotation by t*10 deg about a FIXED axis applied to BOTH measures,
            plus a mild change of the vMF concentrations
  * geodesic cost d(x,y)=arccos<x,y>, p=2  ->  cost matrix M = d^2
  * n = 256 samples per measure per task
  * slicer f: small MLP on ambient coordinates (Phi = ambient inclusion)
  * J_eta minimized with LapSum differentiable sorting (soft_permutation)
  * exact OT via POT on the geodesic cost matrix = lower bound

For each task t >= 1 we record the transport cost induced by the slicer
BEFORE any optimization on task t, under (a) random init and (b) transferred
init f*_{t-1}. Averaged over 5 seeds.

Outputs (in ./results and ./figures):
  results/transfer_results.json   raw per-seed numbers
  results/transfer_table.tex      filled-in LaTeX table body
  figures/fig_transfer_bars.pdf   the bar figure
"""

import argparse, json, os, time, copy
import numpy as np
import torch
import torch.optim as optim
import ot

import sphere_utils as S
from vmf import sample_vmf_mixture
from models import MLPWithSkipConnections
from softsort import SoftSort_p2 as SoftSort
from lapsum import soft_permutation

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------
# task sequence
# ----------------------------------------------------------------------
def vmf_ring_centers(K=6, lat=0.35):
    phis = np.linspace(0, 2 * np.pi, K, endpoint=False)
    r, z0 = np.cos(lat), np.sin(lat)
    return np.stack([r * np.cos(phis), r * np.sin(phis), np.full(K, z0)], axis=1)


def make_tasks(n=256, T=7, deg_per_task=10.0, axis=(1.0, 0.3, -0.2),
               K=6, lat=0.35, kappa0=60.0, kappa1=40.0, turns=3.0,
               noise=0.02, rng=None):
    """Return list of (X_t, Y_t) for t = 0..T-1 (both rotated by t*deg about `axis`).

    NOTE: `axis` must NOT be the ring's own symmetry axis (0,0,1). The K=6 vMF
    mixture is invariant under rotation by 360/K = 60 deg about that axis, so
    W_2(mu_0, mu_t) would rise and then fall back toward 0 at t=6 instead of
    increasing. A tilted axis breaks the symmetry and makes drift monotone.
    """
    rng = np.random.default_rng() if rng is None else rng
    centers = vmf_ring_centers(K, lat)
    tasks = []
    for t in range(T):
        ang = np.deg2rad(deg_per_task * t)
        R = S.rotation_matrix_axis(axis, ang)
        # mild concentration drift
        kap = kappa0 + (kappa1 - kappa0) * (t / max(T - 1, 1))
        X = sample_vmf_mixture(n, centers, kappa=kap, rng=rng, as_tensor=False)
        Y = S.sample_sphere_target(n, turns=turns, noise=noise, rng=rng).numpy()
        tasks.append((X @ R.T, Y @ R.T))
    return tasks


def cost_matrix(X, Y, p=2):
    """Geodesic ground cost raised to p:  M[i,j] = d(x_i,y_j)^p."""
    return S.geodesic_cost(X, Y) ** p


def exact_ot(X, Y, p=2):
    n, m = len(X), len(Y)
    a, b = np.ones(n) / n, np.ones(m) / m
    return ot.emd2(a, b, cost_matrix(X, Y, p))


def w2_drift(A, B):
    """W_2(A,B) between two empirical measures on S^2 (geodesic, p=2)."""
    n, m = len(A), len(B)
    a, b = np.ones(n) / n, np.ones(m) / m
    return float(np.sqrt(max(ot.emd2(a, b, cost_matrix(A, B, 2)), 0.0)))


# ----------------------------------------------------------------------
# slicer  (Phi = ambient inclusion, so input dim = 3)
# ----------------------------------------------------------------------
def new_slicer(hidden=(64, 128, 128, 64)):
    return MLPWithSkipConnections(
        architecture=[3, *hidden, 1], activation="sin").to(DEVICE)


@torch.no_grad()
def stp_cost(model, Xt, Yt, Mt, a, b, return_plan=False):
    """Transport cost of the plan induced by slicer f: 1D OT on f(X),f(Y), paired with M.

    For equal uniform marginals the 1-D optimal plan is the monotone matching, so
    the cost is a gather of n entries of M and not a dense n x n product. This
    matters for the timings of Section 4.1: ot.emd_1d returns a DENSE n x n plan,
    and (plan * Mt).sum() is O(n^2), which at n = 4096 dominated the measured
    evaluation cost and made an O(n) operation scale quadratically. The dense
    plan is still built when a caller asks for it (only make_plan_figures does).
    The two paths agree to float32 rounding; see test_stp_cost_paths().
    """
    model.eval()
    fx, fy = model(Xt).squeeze(), model(Yt).squeeze()
    n = fx.shape[0]
    uniform = (a.shape == b.shape == (n,)
               and bool(torch.allclose(a, a.new_full((n,), 1.0 / n)))
               and bool(torch.allclose(b, b.new_full((n,), 1.0 / n))))
    if uniform and not return_plan:
        ox, oy = torch.argsort(fx), torch.argsort(fy)
        return float(Mt[ox, oy].mean()), None
    plan = ot.emd_1d(fx, fy, a, b)
    return float((plan * Mt).sum().item()), plan


def test_stp_cost_paths(n=512, seed=0, tol=1e-5):
    """The O(n) and dense paths return the same cost."""
    torch.manual_seed(seed)
    Xt, Yt = torch.randn(n, 3), torch.randn(n, 3)
    Mt = torch.rand(n, n)
    a = torch.ones(n) / n
    m = new_slicer()
    c_fast, _ = stp_cost(m, Xt, Yt, Mt, a, a)
    c_dense, _ = stp_cost(m, Xt, Yt, Mt, a, a, return_plan=True)
    assert abs(c_fast - c_dense) < tol, (c_fast, c_dense)
    return c_fast, c_dense


@torch.no_grad()
def _sync(model, model_avg):
    for p, q in zip(model.parameters(), model_avg.parameters()):
        q.data.copy_(p.data)


def train_slicer(model, X, Y, epochs=600, lr=1e-3, alpha=5.0, p=2, log=None,
                 trace_every=0):
    """Minimize J_eta with the symmetric two-pass LapSum/hardsort estimator."""
    n = len(X)
    Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    Yt = torch.tensor(Y, dtype=torch.float32, device=DEVICE)
    Mt = torch.tensor(cost_matrix(X, Y, p), dtype=torch.float32, device=DEVICE)
    a = torch.ones(n, device=DEVICE) / n
    b = torch.ones(n, device=DEVICE) / n

    hardsort = SoftSort(hard=True)
    alpha_t = torch.tensor(float(alpha))
    opt = optim.AdamW(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.StepLR(opt, step_size=500, gamma=0.9)

    model_avg = copy.deepcopy(model)
    for q in model_avg.parameters():
        q.requires_grad_(False)

    best = stp_cost(model, Xt, Yt, Mt, a, b)[0]
    trace = []
    for ep in range(epochs):
        _sync(model, model_avg)          # decay=0 in the reference loop
        model_avg.eval(); model.train()
        opt.zero_grad()

        idx = torch.tensor(np.random.permutation(n), device=DEVICE)
        idy = torch.tensor(np.random.permutation(n), device=DEVICE)
        Xb, Yb = Xt[idx], Yt[idy]

        # pass 1: gradient through X-branch
        Px = soft_permutation(model(Xb).squeeze(), alpha=alpha_t)
        Px = torch.maximum(Px, torch.tensor(1e-6, device=Px.device))
        Py = hardsort(model_avg(Yb).squeeze().unsqueeze(0)).squeeze()
        P1 = Px.T @ Py
        # pass 2: gradient through Y-branch
        Px2 = hardsort(model_avg(Xb).squeeze().unsqueeze(0)).squeeze()
        Py2 = soft_permutation(model(Yb).squeeze(), alpha=alpha_t)
        Py2 = torch.maximum(Py2, torch.tensor(1e-6, device=Py2.device))
        P2 = Px2.T @ Py2

        pi = (P1 + P2) / 2
        loss = (pi * Mt[idx][:, idy]).sum() / n
        loss.backward()
        opt.step(); sched.step()

        if log is not None and ep % 100 == 0:
            log.append((ep, float(loss.item()), stp_cost(model, Xt, Yt, Mt, a, b)[0]))
        if trace_every and (ep % trace_every == 0):
            trace.append((ep, stp_cost(model, Xt, Yt, Mt, a, b)[0]))

    final = stp_cost(model, Xt, Yt, Mt, a, b)[0]
    if trace_every:
        trace.append((epochs, final))
        return model, min(best, final), final, trace
    return model, min(best, final), final


# ----------------------------------------------------------------------
# slicer drift:  ||f*_t - f*_0||_inf  vs  W_2 drift
# ----------------------------------------------------------------------
def fibonacci_sphere(m=4096):
    """Near-uniform grid on S^2, used to approximate the sup norm on C(S^2)."""
    i = np.arange(m) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / m)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


@torch.no_grad()
def eval_on_grid(model, G):
    model.eval()
    return model(G).squeeze().cpu().numpy()


def _standardize(v):
    """Canonical representative of the gauge class {a*f + c : a>0}.

    The induced 1D plan is invariant to increasing affine maps of f, so the raw
    sup norm ||f_t - f_0||_inf is not well defined on the trained networks.
    Centering and scaling to unit variance on the grid fixes that freedom.
    """
    return (v - v.mean()) / (v.std() + 1e-12)


def run_slicer_drift(seeds=5, T=7, n=256, epochs=1500, deg=10.0, p=2,
                     kappa0=60.0, kappa1=40.0, turns=3.0, m_grid=4096, verbose=True):
    """Sequential chain f*_0 -> f*_1 -> ... ; record W_2 drift and slicer drift.

    Warm-starting is deliberate: Theorem (transferability) is an existence
    statement (for every f*_{t-1} there EXISTS a nearby f*_t), so the nearby
    minimizer must be *selected*. Independently initialized runs could land in
    far-apart minimizers without contradicting the theorem.
    """
    G = torch.tensor(fibonacci_sphere(m_grid), dtype=torch.float32, device=DEVICE)
    out = {"w2": [], "sup": [], "sup_raw": [],
           "config": dict(seeds=seeds, T=T, n=n, epochs=epochs, deg_per_task=deg,
                          p=p, kappa0=kappa0, kappa1=kappa1, turns=turns,
                          m_grid=m_grid)}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(1000 + s); torch.manual_seed(1000 + s)
        rng = np.random.default_rng(1000 + s)
        tasks = make_tasks(n=n, T=T, deg_per_task=deg, turns=turns,
                           kappa0=kappa0, kappa1=kappa1, rng=rng)
        X0, Y0 = tasks[0]

        model = new_slicer()
        w2_row, vecs = [], []
        for t, (X, Y) in enumerate(tasks):
            model, _, _ = train_slicer(model, X, Y, epochs=epochs, p=p)
            vecs.append(eval_on_grid(model, G))
            w2_row.append(w2_drift(X0, X) + w2_drift(Y0, Y))

        v0, v0n = vecs[0], _standardize(vecs[0])
        sup_row = [float(np.abs(_standardize(v) - v0n).max()) for v in vecs]
        raw_row = [float(np.abs(v - v0).max()) for v in vecs]

        out["w2"].append(w2_row)
        out["sup"].append(sup_row)
        out["sup_raw"].append(raw_row)
        if verbose:
            print(f"seed {s}: {time.time()-t0:.1f}s  "
                  f"w2={np.round(w2_row,3)}  sup={np.round(sup_row,3)}")
    return out


# ----------------------------------------------------------------------
# main experiment
# ----------------------------------------------------------------------
def iters_to_target(trace, target):
    """First traced iteration whose cost is <= target; None if never reached."""
    for ep, c in trace:
        if c <= target:
            return int(ep)
    return None


def run(seeds=5, T=7, n=256, epochs=1500, deg=10.0, p=2, turns=3.0, verbose=True,
        trace_every=25):
    """Transferability under drift, with a per-task cold-start control.

    Arms recorded per (seed, task):
      random        cost of a fresh slicer, before any optimization on task t
      transferred   cost of f*_{t-1},       before any optimization on task t
      transferred0  cost of f*_0,           before any optimization on task t
      final         warm-started converged cost (the f*_t that continues the chain)
      cold          FRESH-initialized converged cost, same budget, same task
    Timing and iterations-to-target compare the warm and cold optimizations
    against the cold-start converged cost as the target.
    """
    res = {"random": [], "transferred": [], "transferred0": [], "exact": [],
           "drift": [], "final": [], "cold": [],
           "iters_warm": [], "iters_cold": [], "time_warm": [], "time_cold": [],
           "config": dict(seeds=seeds, T=T, n=n, epochs=epochs,
                          deg_per_task=deg, p=p, turns=turns,
                          trace_every=trace_every)}
    for s in range(seeds):
        t0 = time.time()
        np.random.seed(1000 + s); torch.manual_seed(1000 + s)
        rng = np.random.default_rng(1000 + s)
        tasks = make_tasks(n=n, T=T, deg_per_task=deg, turns=turns, rng=rng)

        r_row, x_row, e_row, d_row, f_row = [], [], [], [], []
        x0_row, c_row, iw_row, ic_row, tw_row, tc_row = [], [], [], [], [], []
        X0, Y0 = tasks[0]
        prev = None
        first = None
        for t, (X, Y) in enumerate(tasks):
            Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
            Yt = torch.tensor(Y, dtype=torch.float32, device=DEVICE)
            Mt = torch.tensor(cost_matrix(X, Y, p), dtype=torch.float32, device=DEVICE)
            a = torch.ones(n, device=DEVICE) / n
            b = torch.ones(n, device=DEVICE) / n

            e_row.append(exact_ot(X, Y, p))
            d_row.append(w2_drift(X0, X) + w2_drift(Y0, Y))

            # (a) random init, evaluated before any optimization on task t
            r_row.append(stp_cost(new_slicer(), Xt, Yt, Mt, a, b)[0])

            # (b) transferred init f*_{t-1}, before any optimization on task t
            if prev is None:
                x_row.append(float("nan"))
                model = new_slicer()
            else:
                model = new_slicer()
                model.load_state_dict(prev)
                x_row.append(stp_cost(model, Xt, Yt, Mt, a, b)[0])

            # (b') transferred from f*_0 -- probes the eps-tau relation directly
            if first is None:
                x0_row.append(float("nan"))
            else:
                m0 = new_slicer(); m0.load_state_dict(first)
                x0_row.append(stp_cost(m0, Xt, Yt, Mt, a, b)[0])

            # (c) COLD control: fresh init, same budget, same task
            tc0 = time.time()
            _, _, cold_final, cold_tr = train_slicer(
                new_slicer(), X, Y, epochs=epochs, p=p, trace_every=max(trace_every, 1))
            tc_row.append(time.time() - tc0)
            c_row.append(cold_final)

            # (d) WARM: continue the chain
            tw0 = time.time()
            model, _, final, warm_tr = train_slicer(
                model, X, Y, epochs=epochs, p=p, trace_every=max(trace_every, 1))
            tw_row.append(time.time() - tw0)
            f_row.append(final)

            iw_row.append(iters_to_target(warm_tr, cold_final))
            ic_row.append(iters_to_target(cold_tr, cold_final))

            prev = copy.deepcopy(model.state_dict())
            if first is None:
                first = copy.deepcopy(model.state_dict())

        res["random"].append(r_row); res["transferred"].append(x_row)
        res["transferred0"].append(x0_row); res["cold"].append(c_row)
        res["iters_warm"].append(iw_row); res["iters_cold"].append(ic_row)
        res["time_warm"].append(tw_row); res["time_cold"].append(tc_row)
        res["exact"].append(e_row); res["drift"].append(d_row); res["final"].append(f_row)
        if verbose:
            print(f"seed {s}: {time.time()-t0:.1f}s  "
                  f"rand={np.round(r_row,3)}  trans={np.round(x_row,3)}  "
                  f"exact={np.round(e_row,3)}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--T", type=int, default=7)
    ap.add_argument("--deg", type=float, default=10.0)
    ap.add_argument("--out", type=str, default="results/transfer_results.json")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    r = run(seeds=a.seeds, T=a.T, n=a.n, epochs=a.epochs, deg=a.deg)
    with open(a.out, "w") as fh:
        json.dump(r, fh, indent=2)
    print("wrote", a.out)

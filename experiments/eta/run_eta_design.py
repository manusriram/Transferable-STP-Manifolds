"""
run_eta_design.py -- the experiment the paper's title and abstract need.

WHAT IS BEING TESTED
--------------------
Theorem `transferability` is stated at a FIXED eta > 0, in terms of J_eta, over
a Lipschitz ball F. Every run in the paper that reached good plan quality was at
eta = 0, where admissibility (iii) fails and the theorem has no input; and the
one run that did evaluate J_eta in a scale-controlled class sat at 2.25x exact
OT, WORSE than the 2.13x of 1024 untrained random directions. So "the theorem
applies" and "the method works" were disjoint, and that is what six rounds of
review have called the paper's central weakness. This file closes it.

WHY THE CONSTRAINED CLASS LOOKED USELESS, AND WHY THAT WAS AN ARTIFACT
----------------------------------------------------------------------
Two separate mistakes, both ours.

(1) The Lipschitz ball was never the problem. At eta = 0 the objective depends
    on f only through orderings, so it is invariant under f -> f/c. Taking the
    converged unconstrained slicer (1.169x exact OT, range 1995, Lipschitz 1904)
    and dividing by its Lipschitz constant gives Lipschitz 1.000 and a
    BIT-IDENTICAL plan. F therefore already contains a slicer at 1.169x. Our
    earlier claim that "the large output range is not incidental to the method"
    was false: the range is entirely incidental, an artifact of optimizing a
    scale-invariant objective in an unconstrained parameterization.

(2) What was broken was the surrogate, not the class. LapSum's alpha is a
    smoothing BANDWIDTH -- larger alpha is softer -- and the sharpness of the
    soft permutation depends only on range(f)/alpha, identically across four
    decades of range. Training used alpha = 5 fixed. An unconstrained net grows
    range(f) ~ 1e3-1e4, giving range/alpha ~ 200-2000 and a usable surrogate. A
    spectrally normalized slicer has range(f) ~ 20, giving range/alpha ~ 4, at
    which the soft permutation is numerically UNIFORM (row entropy = log n) and
    carries no ordering information at all. The constrained class was being
    optimized through a surrogate that had gone blind at its scale.

THE CLASS USED HERE
-------------------
f = raw / range(raw), the range detached. The slicer therefore has range exactly
1 and a measured Lipschitz constant of order 1, so it lies in a fixed bounded
class, and eta = 0.1 is a perturbation of 10% of the slicer's own scale rather
than the ~1e-4 of the unconstrained runs. The bandwidth is alpha = 1/kappa with
kappa chosen on pilot seeds.

DESIGN
------
Pilot (PILOT_SEEDS, disjoint from the confirmatory run and from every other
experiment in the paper): sweep kappa, endpoint = converged cost / exact OT at
eta = ETA. Choose kappa* = argmin. Freeze. The sweep is reported whatever it
says.

Confirmatory (CONF_SEED0 + 0..seeds-1, disjoint from the pilot and from the
rest of the paper), with kappa* frozen and never re-tuned:
  - train a parent IN THE CLASS, AT eta > 0, on the task at angle 0;
  - carry it untrained to tasks rotated by ANGLES degrees;
  - evaluate J_eta directly by Monte Carlo over xi, one xi per sample shared by
    both measures, which is the functional the theorem is about;
  - control A: a random slicer from the same class (transfer vs no transfer);
  - control B: a slicer cold-trained in the same class AT THAT TASK, which is
    the reference the theorem's epsilon is measured against;
  - epsilon(tau) := J_eta(carried) - J_eta(cold at that task);
  - tau := W_2(mu_0, mu_t) + W_2(nu_0, nu_t) in the geodesic metric.

PRIMARY ENDPOINT, pre-specified, ONE test:
  within-seed Spearman rho between tau and epsilon, tested against 0 by a
  one-sample t-test on the per-seed rho. This is the epsilon-tau relation of
  Theorem `transferability`, in the theorem's own functional, in a bounded
  class, at eta > 0.

SECONDARY, also pre-specified:
  (a) J_eta(carried) < J_eta(random) at every angle, seed level;
  (b) the cold-trained class's quality against the 2.13x training-free floor --
      i.e. whether the theorem's class is competitive at all.

Usage:  python3 run.py experiments/eta/run_eta_design.py --stage pilot
        python3 run.py experiments/eta/run_eta_design.py --stage confirm --seeds 20
"""

import argparse, copy, json, os, time
import numpy as np
import torch

import bumpy_experiment as BE
import bumpy_sphere as B
import sphere_utils as S
import transfer_experiment as TE
from bounded_slicer import empirical_lipschitz
from lapsum import soft_permutation
from softsort import SoftSort_p2 as SoftSort

DEVICE = TE.DEVICE

PILOT_SEEDS = (901, 902, 903)
CONF_SEED0 = 77000
KAPPA_GRID = (50.0, 100.0, 200.0, 400.0)
ANGLES = (0.0, 10.0, 30.0, 60.0, 90.0)
ETA = 0.1
N_MC = 400


class UnitRange(torch.nn.Module):
    """f = raw / range(raw), range detached: range(f) = 1 by construction.

    The normalizer must be a property of f, not of the point set f is called
    on. Definition `lift` asks for ONE slicer g_{eta,xi} on At(mu) u At(nu);
    if the range were recomputed separately on each measure's support, the
    source would carry f/r_X and the target f/r_Y, which is a measure-dependent
    eta and not J_eta for any single f. Call `bind(F_union)` with the two
    supports stacked before training or evaluating, and the same divisor is
    then used for both. Measured on M_h, r_X/r_Y sits within 1.5% of one, so
    this changes the numbers little, but it is what makes the reported quantity
    the functional the theorem is about.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net
        self._ref = None

    def bind(self, F_union):
        """Fix the normalizer to the range over this point set."""
        self._ref = F_union
        return self

    def _scale(self, F):
        ref = self._ref if self._ref is not None else F
        v = self.net(ref).squeeze()
        return (v.max() - v.min()).detach().clamp(min=1e-12)

    def forward(self, F):
        return (self.net(F).squeeze() / self._scale(F)).unsqueeze(-1)

    def eval(self):
        self.net.eval()
        return self


def new_slicer(Kf=8):
    return UnitRange(BE.new_slicer_phi(Kf)).to(DEVICE)


def train(model, FX, FY, Mt, epochs=1500, lr=1e-3, kappa=100.0, eta=ETA,
          seed=0, Kf=8):
    """The paper's two-pass LapSum estimator, in the unit-range class, at eta."""
    n = FX.shape[0]
    if hasattr(model, "bind"):
        model.bind(torch.cat([FX, FY], 0))
    hardsort = SoftSort(hard=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=500, gamma=0.9)
    gen = torch.Generator().manual_seed(seed)
    mavg = copy.deepcopy(model)
    if hasattr(mavg, "bind"):
        mavg.bind(torch.cat([FX, FY], 0))
    for q in mavg.parameters():
        q.requires_grad_(False)
    alpha_t = torch.tensor(1.0 / kappa)

    def val(m, F, xi):
        v = m(F).squeeze()
        return v + eta * (F @ xi) if (eta > 0 and xi is not None) else v

    for ep in range(epochs):
        TE._sync(model, mavg)
        mavg.eval(); model.train(); opt.zero_grad()
        xi = BE._laplace_xi(Kf, gen).to(FX.device) if eta > 0 else None
        idx = torch.tensor(np.random.permutation(n), device=DEVICE)
        idy = torch.tensor(np.random.permutation(n), device=DEVICE)
        Xb, Yb = FX[idx], FY[idy]
        Px = torch.maximum(soft_permutation(val(model, Xb, xi), alpha=alpha_t),
                           torch.tensor(1e-6, device=DEVICE))
        Py = hardsort(val(mavg, Yb, xi).unsqueeze(0)).squeeze()
        Px2 = hardsort(val(mavg, Xb, xi).unsqueeze(0)).squeeze()
        Py2 = torch.maximum(soft_permutation(val(model, Yb, xi), alpha=alpha_t),
                            torch.tensor(1e-6, device=DEVICE))
        loss = (((Px.T @ Py + Px2.T @ Py2) / 2) * Mt[idx][:, idy]).sum() / n
        loss.backward(); opt.step(); sched.step()
    return model


@torch.no_grad()
def J_eta(model, FX, FY, M, eta=ETA, n_mc=N_MC, Kf=8, seed=0):
    """J_eta by Monte Carlo: one xi per sample, shared by both measures."""
    gen = torch.Generator().manual_seed(seed)
    if hasattr(model, "bind"):
        model.bind(torch.cat([FX, FY], 0))
    f0x, f0y = model(FX).squeeze(), model(FY).squeeze()
    tot = 0.0
    for _ in range(n_mc):
        xi = BE._laplace_xi(Kf, gen).to(FX.device)
        gx = (f0x + eta * (FX @ xi)).cpu().numpy()
        gy = (f0y + eta * (FY @ xi)).cpu().numpy()
        tot += float(M[np.argsort(gx), np.argsort(gy)].mean())
    return tot / n_mc


def _geom(seed, N=20000, k=16, Kf=8):
    g = B.BumpySphere(seed, N=N, k=k, max_h=0.3, L=8)
    g.build_feature_map(K=Kf, t_ratio=0.05)
    return g


def pilot(epochs=1500, n=256, Kf=8, p=2, verbose=True):
    out = {"kappa_grid": list(KAPPA_GRID), "rows": [],
           "config": dict(seeds=list(PILOT_SEEDS), epochs=epochs, n=n, Kf=Kf,
                          p=p, eta=ETA, klass="unit-range",
                          endpoint="converged cost / exact OT at eta=ETA")}
    for s in PILOT_SEEDS:
        np.random.seed(s); torch.manual_seed(s)
        g = _geom(s, Kf=Kf)
        ix, iy = BE.manifold_tasks(g, n=n, T=1, rng=np.random.default_rng(s))[0]
        FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
        ex = BE.exact_ot_M(M); Dg = g.geo_block(ix, ix)
        for kappa in KAPPA_GRID:
            torch.manual_seed(s)
            m = train(new_slicer(Kf), FX, FY, Mt, epochs=epochs, kappa=kappa,
                      eta=ETA, seed=s, Kf=Kf)
            c = TE.stp_cost(m, FX, FY, Mt, a, a)[0]
            out["rows"].append(dict(
                seed=int(s), kappa=float(kappa), ratio=float(c / ex),
                lip=float(empirical_lipschitz(m, FX, Dg, n_pairs=4000))))
            if verbose:
                print("  seed %d kappa %-6.0f -> %.3fx exact OT  (Lip %.2f)"
                      % (s, kappa, c / ex, out["rows"][-1]["lip"]))
    means = {k: float(np.mean([r["ratio"] for r in out["rows"]
                               if r["kappa"] == k])) for k in KAPPA_GRID}
    out["mean_ratio"] = means
    out["kappa_star"] = float(min(means, key=means.get))
    if verbose:
        print("\n  mean ratio by kappa:", {k: round(v, 3) for k, v in means.items()})
        print("  kappa* =", out["kappa_star"])
    return out


def confirm(kappa, seeds=20, epochs=1500, n=256, Kf=8, p=2, verbose=True):
    out = {"angles": list(ANGLES), "rows": [],
           "config": dict(seed0=CONF_SEED0, seeds=seeds, epochs=epochs, n=n,
                          Kf=Kf, p=p, eta=ETA, kappa=float(kappa), n_mc=N_MC,
                          klass="unit-range", angles=list(ANGLES),
                          functional="J_eta",
                          primary="within-seed Spearman(tau, epsilon), "
                                  "one-sample t on per-seed rho")}
    for si in range(seeds):
        s = CONF_SEED0 + si
        t0 = time.time()
        np.random.seed(s); torch.manual_seed(s)
        g = _geom(si % 5, Kf=Kf)          # 5 surfaces, 20 measure-seeds
        base = TE.make_tasks(n=n, T=1, deg_per_task=0.0,
                             rng=np.random.default_rng(s))[0]
        tasks = []
        for deg in ANGLES:
            R = S.rotation_matrix_axis((1.0, 0.3, -0.2), np.deg2rad(deg))
            tasks.append((g.snap_unique(base[0] @ R.T),
                          g.snap_unique(base[1] @ R.T)))
        ix0, iy0 = tasks[0]
        DX0, DY0 = g.geo_from(ix0), g.geo_from(iy0)
        FX0, FY0, Mt0, a0, M0 = BE.task_tensors(g, ix0, iy0, p)
        parent = train(new_slicer(Kf), FX0, FY0, Mt0, epochs=epochs,
                       kappa=kappa, eta=ETA, seed=s, Kf=Kf)
        row = dict(seed=int(s), tau=[], J_carried=[], J_random=[], J_cold=[],
                   eps=[], exact=[], ratio_carried=[], ratio_cold=[])
        for (ix, iy), deg in zip(tasks, ANGLES):
            FX, FY, Mt, a, M = BE.task_tensors(g, ix, iy, p)
            ex = BE.exact_ot_M(M)
            torch.manual_seed(s + 99991)
            cold = train(new_slicer(Kf), FX, FY, Mt, epochs=epochs,
                         kappa=kappa, eta=ETA, seed=s + 99991, Kf=Kf)
            jc = J_eta(parent, FX, FY, M, seed=s)
            jr = J_eta(new_slicer(Kf), FX, FY, M, seed=s)
            jd = J_eta(cold, FX, FY, M, seed=s)
            row["tau"].append(BE.w2_geo(g, ix0, ix, DX0)
                              + BE.w2_geo(g, iy0, iy, DY0))
            row["J_carried"].append(jc); row["J_random"].append(jr)
            row["J_cold"].append(jd); row["eps"].append(jc - jd)
            row["exact"].append(ex)
            row["ratio_carried"].append(jc / ex); row["ratio_cold"].append(jd / ex)
        out["rows"].append(row)
        if verbose:
            print("  seed %d (%.0fs): J_eta/exact carried %s | cold %s"
                  % (s, time.time() - t0,
                     np.round(np.array(row["ratio_carried"]), 2),
                     np.round(np.array(row["ratio_cold"]), 2)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot", choices=["pilot", "confirm"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--kappa", type=float, default=None)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    if a.stage == "pilot":
        print("=== PILOT: bandwidth for the unit-range class at eta =", ETA, "===")
        r = pilot(epochs=a.epochs)
        json.dump(r, open("results/eta_design_pilot.json", "w"), indent=1)
        print("wrote results/eta_design_pilot.json")
    else:
        k = a.kappa
        if k is None:
            k = json.load(open("results/eta_design_pilot.json"))["kappa_star"]
        print("=== CONFIRMATORY: kappa* = %g frozen from the pilot ===" % k)
        r = confirm(k, seeds=a.seeds, epochs=a.epochs)
        json.dump(r, open("results/eta_design_confirm.json", "w"), indent=1)
        print("wrote results/eta_design_confirm.json")

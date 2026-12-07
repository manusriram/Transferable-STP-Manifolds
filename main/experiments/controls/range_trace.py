"""
range_trace.py -- does the unconstrained slicer's output range grow DURING
training, and is the soft permutation numerically a hard sort at convergence?

Section 5.1 explains the warm/cold gap by the output range growing against a
fixed LapSum scale. A referee objection: if the soft permutation were already a
hard sort, its gradient would be zero and AdamW could not improve -- yet that is
the only configuration reaching 1.20x. The explanation needs the range to grow
DURING training, which is testable.

Records ||f||_inf and the effective smoothing alpha*range every 50 steps, plus
the entropy of the soft permutation, which measures how far from a hard sort it is.
"""
import json, os
import numpy as np, torch
import bumpy_experiment as BE, transfer_experiment as TE
from lapsum import soft_permutation

DEVICE = TE.DEVICE

def trace(seed=0, n=256, epochs=1500, Kf=8, N=20000, k=16, p=2, alpha=5.0, every=50):
    np.random.seed(BE.SEED0+seed); torch.manual_seed(BE.SEED0+seed)
    g = BE.build_geometry(seed, N=N, k=k, Kf=Kf)
    tasks = BE.manifold_tasks(g, n=n, T=1, rng=np.random.default_rng(BE.SEED0+seed))
    FX, FY, Mt, a, M = BE.task_tensors(g, *tasks[0], p)
    model = BE.new_slicer_phi(Kf)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    from softsort import SoftSort_p2 as SoftSort
    hardsort = SoftSort(hard=True); at = torch.tensor(float(alpha))
    import copy
    ma = copy.deepcopy(model)
    for q in ma.parameters(): q.requires_grad_(False)
    out = {"step": [], "range": [], "entropy": [], "cost": []}
    for ep in range(epochs):
        TE._sync(model, ma); ma.eval(); model.train(); opt.zero_grad()
        idx = torch.tensor(np.random.permutation(n), device=DEVICE)
        idy = torch.tensor(np.random.permutation(n), device=DEVICE)
        Xb, Yb = FX[idx], FY[idy]
        Px = soft_permutation(model(Xb).squeeze(), alpha=at)
        Px = torch.maximum(Px, torch.tensor(1e-6, device=Px.device))
        Py = hardsort(ma(Yb).squeeze().unsqueeze(0)).squeeze()
        P1 = Px.T @ Py
        Px2 = hardsort(ma(Xb).squeeze().unsqueeze(0)).squeeze()
        Py2 = soft_permutation(model(Yb).squeeze(), alpha=at)
        Py2 = torch.maximum(Py2, torch.tensor(1e-6, device=Py2.device))
        P2 = Px2.T @ Py2
        loss = (((P1+P2)/2) * Mt[idx][:, idy]).sum()/n
        loss.backward(); opt.step()
        if ep % every == 0 or ep == epochs-1:
            with torch.no_grad():
                v = model(FX).squeeze()
                rng_ = float(v.max()-v.min())
                P = soft_permutation(v, alpha=at)
                P = torch.clamp(P, 1e-12, 1.0)
                H = float(-(P*torch.log(P)).sum(1).mean())   # 0 = hard sort
                c = TE.stp_cost(model, FX, FY, Mt, a, a)[0]
            out["step"].append(ep); out["range"].append(rng_)
            out["entropy"].append(H); out["cost"].append(c)
    return out

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    r = {str(s): trace(seed=s) for s in range(3)}
    json.dump(r, open("results/range_trace.json", "w"), indent=1)
    for s, t in r.items():
        print(f"seed {s}: range {t['range'][0]:.2f} -> {t['range'][-1]:.0f}   "
              f"row entropy {t['entropy'][0]:.3f} -> {t['entropy'][-1]:.4f}   "
              f"cost {t['cost'][0]:.3f} -> {t['cost'][-1]:.3f}")
    print("wrote results/range_trace.json")

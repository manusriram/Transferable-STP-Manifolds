"""
test_stp_cost.py -- the O(n) and dense paths of stp_cost must agree.

stp_cost computes the cost of the plan a slicer induces. For equal uniform
marginals the 1-D optimal plan is the monotone matching, so the cost is a
gather of n entries of M; the dense n x n plan ot.emd_1d returns is only needed
when a caller wants the plan itself. Replacing the dense product by the gather
changed the reported timings of Section 4.1 by a factor of about 7, so the
equivalence is worth a test rather than an argument.

The one case where the two CAN differ is ties in the slicer values: with ties
the 1-D optimal plan is not unique, and two optimal 1-D plans can lift to
different costs under M. That is exactly the degeneracy Definition 4 excludes
by requiring injectivity, so the test records the size of the effect rather
than asserting it away.

Usage:  python3 run.py tests/test_stp_cost.py
"""

import numpy as np
import torch

import transfer_experiment as TE

DEVICE = TE.DEVICE


class _Replay(torch.nn.Module):
    """Returns a fixed value vector per call, so a case can pin f(X) and f(Y)."""

    def __init__(self, u, v):
        super().__init__()
        self.u, self.v, self.calls = u, v, 0

    def forward(self, _):
        self.calls += 1
        return self.u if self.calls % 2 else self.v

    def eval(self):
        return self


def _case(name, fx_fn, n, seed=0, tol=1e-5):
    torch.manual_seed(seed)
    Mt = torch.rand(n, n, device=DEVICE)
    a = torch.ones(n, device=DEVICE) / n
    fx, fy = fx_fn(n)
    X = Y = torch.zeros(n, 1, device=DEVICE)      # unused by _Replay
    c_fast, _ = TE.stp_cost(_Replay(fx, fy), X, Y, Mt, a, a)
    c_dense, _ = TE.stp_cost(_Replay(fx, fy), X, Y, Mt, a, a, return_plan=True)
    ok = abs(c_fast - c_dense) < tol
    n_ties = int(n - len(torch.unique(fx)) + n - len(torch.unique(fy)))
    print(f"  {name:28s} n={n:5d}  fast {c_fast:.8f}  dense {c_dense:.8f}  "
          f"diff {abs(c_fast-c_dense):.2e}  ties {n_ties:5d}  {'OK' if ok else 'DIFFER'}")
    return ok, abs(c_fast - c_dense), n_ties


def main():
    print("distinct slicer values (the case the paper's Definition 4 requires):")
    allok = True
    for n in (64, 256, 1024, 4096):
        ok, _, _ = _case("continuous values", lambda k: (torch.randn(k), torch.randn(k)), n)
        allok &= ok

    print("\nreal slicers on real features:")
    for n in (256, 1024):
        torch.manual_seed(0)
        X = torch.randn(n, 3, device=DEVICE); X /= X.norm(dim=1, keepdim=True)
        Y = torch.randn(n, 3, device=DEVICE); Y /= Y.norm(dim=1, keepdim=True)
        M = (torch.arccos((X @ Y.T).clamp(-1, 1)) ** 2)
        a = torch.ones(n, device=DEVICE) / n
        m = TE.new_slicer()
        cf, _ = TE.stp_cost(m, X, Y, M, a, a)
        cd, _ = TE.stp_cost(m, X, Y, M, a, a, return_plan=True)
        ok = abs(cf - cd) < 1e-5
        allok &= ok
        print(f"  {'untrained MLP, geodesic M':28s} n={n:5d}  fast {cf:.8f}  "
              f"dense {cd:.8f}  diff {abs(cf-cd):.2e}  {'OK' if ok else 'DIFFER'}")

    print("\nTIES -- the 1-D plan is not unique, so the paths may legitimately differ:")
    for frac in (0.5, 1.0):
        def tied(k, f=frac):
            v = torch.randn(k)
            q = max(1, int(k * (1 - f)) + 1)
            return (torch.round(v * q) / q, torch.round(torch.randn(k) * q) / q)
        _case(f"quantized, ~{int(100*frac)}% tied", tied, 256)

    print("\nall distinct-value cases agree:", allok)
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())

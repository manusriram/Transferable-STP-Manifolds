"""
bounded_slicer.py -- a slicer with a fixed output scale, so that F of
Assumption `slicer-family` has a numerical B, and eta means something.

The unconstrained MLP used elsewhere reaches |f| ~ 1e3-1e4, so:

  * ||f*_t - f*_0||_inf is reported far outside any ball {||f||_inf <= B},
    and at eta = 0 the objective depends on f only through orderings, so the
    raw sup-norm is not even a well-defined function of the problem;
  * the perturbation eta W_xi with ||Phi|| ~ 1 is ~1e-4 of the slicer's own
    scale even at eta = 1, so every "eta > 0" run is numerically eta = 0;
  * the separation delta_f between slicer values on the atoms is ~1e-2 against
    a range of 1e4, i.e. a relative separation of 1e-6, which makes the bound
    of Theorem `quant-consistency` vacuous at every eta that can be run.

What this module provides is a slicer whose LIPSCHITZ CONSTANT is controlled,
by spectrally normalizing every layer; `empirical_lipschitz` then measures the
realized constant, which the runs report. It does NOT bound ||f||_inf by B:
the output scale B multiplies an already-normalized network, and the realized
sup-norm on the sphere reaches ~20B. So the class is "Lip(f) <= L for a
measured L", not the full ball {Lip(f) <= L, ||f||_inf <= B} of Assumption
`slicer-family`. That is enough to make eta, delta_f and the drift norm
comparable across runs and to stop the unbounded growth that made them
meaningless, and it is what the runs claim -- no more.
"""

import numpy as np
import torch
import torch.nn as nn

from models import MLPWithSkipConnections


class BoundedSlicer(nn.Module):
    """A slicer with a controlled scale.

    Every Linear layer is spectrally normalized, so each has operator norm 1 and
    the composition is Lipschitz with a constant of order 1 (the sin activation
    is 1-Lipschitz; skip connections make the analytic product a loose upper
    bound, so `empirical_lipschitz` measures the realized constant instead). The
    output is then scaled by `L`.

    Spectral normalization rather than an output squash: wrapping an
    unconstrained MLP in B*tanh(mlp/B) collapses the slicer, because the raw
    output reaches ~1e4 while B ~ 1, tanh saturates, and distinct atoms map to
    bit-identical values -- delta_f = 0 exactly, so the slicer is not injective
    on the atoms and the construction's standing hypothesis fails. Constraining
    the weights keeps the map injective while bounding its scale, which is what
    the class F of Assumption `slicer-family` asks for.
    """

    def __init__(self, in_dim, hidden=(64, 128, 128, 64), B=1.0, activation="sin"):
        super().__init__()
        self.net = MLPWithSkipConnections(
            architecture=[in_dim, *hidden, 1], activation=activation)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.utils.parametrizations.spectral_norm(m)
        self.B = float(B)

    def forward(self, x):
        return self.B * self.net(x)


@torch.no_grad()
def empirical_lipschitz(model, F, D, n_pairs=20000, seed=0):
    """max |f(x)-f(x')| / d(x,x') over random pairs.

    F : (N, K) features the slicer consumes.
    D : callable(i, j) -> geodesic distances, or an (N, N) block.
    """
    rng = np.random.default_rng(seed)
    N = F.shape[0]
    i = rng.integers(0, N, n_pairs)
    j = rng.integers(0, N, n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    v = model(F).squeeze().cpu().numpy()
    num = np.abs(v[i] - v[j])
    den = D[i, j] if not callable(D) else D(i, j)
    ok = np.isfinite(den) & (den > 1e-9)
    return float(np.max(num[ok] / den[ok]))


@torch.no_grad()
def value_separation(model, FX, FY):
    """delta_f: the smallest gap between slicer values within either support.

    This is the quantity the bias bound of Theorem `quant-consistency` divides
    by eta, so it is what decides whether that bound is active.
    """
    fx = np.sort(model(FX).squeeze().cpu().numpy())
    fy = np.sort(model(FY).squeeze().cpu().numpy())
    return float(min(np.diff(fx).min(), np.diff(fy).min()))

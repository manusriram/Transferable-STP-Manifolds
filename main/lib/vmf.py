"""
vmf.py  --  Exact von Mises-Fisher sampling on S^2, drop-in for sphere_utils.

On S^2 (ambient R^3) the vMF marginal of w = <x, mu> is proportional to e^{k w}
on [-1, 1], so w has a closed-form inverse CDF -- NO rejection sampling needed
(the general Wood/Ulrich algorithm is only needed on higher-dim spheres). This
makes vMF on S^2 as cheap and vectorizable as the wrapped-normal sampler.

Concentration guide (S^2): angular std ~ 1/sqrt(kappa) radians for large kappa.
So the wrapped-normal sigma=0.14 blobs in sphere_utils correspond to kappa ~ 50.

All samplers return float32 CPU torch tensors of shape (N, 3), so they are
interchangeable with sample_sphere_source / sample_sphere_target.
"""

import numpy as np
import torch


def _tangent_basis(mu):
    mu = np.asarray(mu, float)
    mu = mu / np.linalg.norm(mu)
    a = np.array([1.0, 0.0, 0.0]) if abs(mu[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = a - (a @ mu) * mu
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(mu, t1)
    return t1, t2, mu


def sample_vmf(n, mu, kappa=50.0, rng=None):
    """Exact vMF(mu, kappa) sampling on S^2 via closed-form inverse-CDF."""
    rng = np.random.default_rng() if rng is None else rng
    U = rng.random(n)
    if kappa < 1e-8:                       # uniform-on-sphere limit
        w = 2.0 * U - 1.0
    else:                                  # w ~ (k/2 sinh k) e^{k w} on [-1,1]
        w = 1.0 + np.log(U + (1.0 - U) * np.exp(-2.0 * kappa)) / kappa
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    r = np.sqrt(np.clip(1.0 - w * w, 0.0, None))
    t1, t2, m = _tangent_basis(mu)
    pts = (r * np.cos(theta))[:, None] * t1 \
        + (r * np.sin(theta))[:, None] * t2 \
        + w[:, None] * m
    return pts


def sample_vmf_mixture(n, mus, kappa=50.0, weights=None, rng=None, as_tensor=True):
    """Mixture of vMF blobs. `mus`: (K,3) mean directions; `kappa`: scalar or (K,)."""
    rng = np.random.default_rng() if rng is None else rng
    mus = np.asarray(mus, float)
    K = len(mus)
    kappas = np.full(K, kappa, float) if np.isscalar(kappa) else np.asarray(kappa, float)
    weights = np.ones(K) / K if weights is None else np.asarray(weights, float) / np.sum(weights)
    counts = rng.multinomial(n, weights)
    parts = [sample_vmf(c, mus[k], kappas[k], rng) for k, c in enumerate(counts) if c > 0]
    pts = np.concatenate(parts, axis=0)
    rng.shuffle(pts)
    return torch.tensor(pts, dtype=torch.float32) if as_tensor else pts


# --- convenience: vMF versions of the source/target used in the notebook -----
def sample_sphere_source_vmf(n, K=6, lat=0.35, kappa=60.0, rng=None):
    """K vMF blobs on a latitude ring -- vMF analog of sample_8gaussians."""
    phis = np.linspace(0, 2 * np.pi, K, endpoint=False)
    r, z0 = np.cos(lat), np.sin(lat)
    mus = np.stack([r * np.cos(phis), r * np.sin(phis), np.full(K, z0)], axis=1)
    return sample_vmf_mixture(n, mus, kappa=kappa, rng=rng)


def sample_sphere_target_vmf(n, kappa=60.0, rng=None):
    """Two antipodal-ish vMF caps -- a simple, distinct vMF target."""
    mus = np.array([[0.0, 0.0, 1.0], [np.sin(1.2), 0.0, np.cos(1.2)]])
    return sample_vmf_mixture(n, mus, kappa=kappa, rng=rng)

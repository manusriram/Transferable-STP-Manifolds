"""
sphere_utils.py

    Euclidean (R^2)                         Sphere (S^2)
    -----------------------------------     ------------------------------------
    sample_8gaussians / sample_moons    ->  sample_sphere_source / _target  (N,3 unit)
    transform_points (rotate + scale)   ->  rotate_points (SO(3), no scale)
    ot.dist(X,Y,'euclidean')            ->  geodesic_cost(X,Y) = arccos(<x,y>)
    planner / plot_level_curves (2D)    ->  planner_sphere / plot_level_curves_sphere (3D)


All samplers return float32 CPU torch tensors of shape (N, 3), so calls like
    sample_sphere_source(N).detach().numpy()
work exactly like the original.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _np(a):
    if isinstance(a, torch.Tensor):
        return a.detach().cpu().numpy()
    return np.asarray(a, dtype=float)


def _unit(x, axis=-1, eps=1e-12):
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + eps)


def _exp_map(base, v):
    """Riemannian exp map on S^2: move from `base` along tangent vector `v`."""
    vn = np.linalg.norm(v, axis=-1, keepdims=True)
    vn = np.clip(vn, 1e-12, None)
    return np.cos(vn) * base + np.sin(vn) * (v / vn)


# ----------------------------------------------------------------------
# 1. distributions on S^2
# ----------------------------------------------------------------------
def sample_sphere_clusters(n, centers, sigma=0.18, rng=None):
    """Mixture of wrapped-normal blobs (tangent Gaussian pushed through exp_map)."""
    rng = np.random.default_rng() if rng is None else rng
    centers = _unit(np.asarray(centers, float))
    idx = rng.integers(0, len(centers), size=n)
    base = centers[idx]                                    # (n,3)
    z = rng.normal(size=(n, 3)) * sigma
    v = z - np.sum(z * base, axis=-1, keepdims=True) * base  # project to tangent
    return _exp_map(base, v)


def sample_sphere_source(n, K=6, lat=0.35, sigma=0.14, rng=None):
    """Analog of sample_8gaussians: K wrapped-normal blobs on a latitude ring."""
    phis = np.linspace(0, 2 * np.pi, K, endpoint=False)
    r, z0 = np.cos(lat), np.sin(lat)
    centers = np.stack([r * np.cos(phis), r * np.sin(phis), np.full(K, z0)], axis=1)
    pts = sample_sphere_clusters(n, centers, sigma, rng)
    return torch.tensor(pts, dtype=torch.float32)


def sample_sphere_target(n, turns=3.0, noise=0.02, rng=None):
    """Analog of sample_moons: a spherical spiral from north pole to south pole."""
    rng = np.random.default_rng() if rng is None else rng
    t = np.linspace(0, 1, n)
    theta = np.pi * t                       # polar 0..pi
    phi = 2 * np.pi * turns * t             # winding azimuth
    pts = np.stack([np.sin(theta) * np.cos(phi),
                    np.sin(theta) * np.sin(phi),
                    np.cos(theta)], axis=1)
    pts = _unit(pts + noise * rng.normal(size=pts.shape))
    return torch.tensor(pts, dtype=torch.float32)


# ----------------------------------------------------------------------
# 2. the drift: a gradual rotation in SO(3)  (replaces rotate + scale)
# ----------------------------------------------------------------------
def rotation_matrix_axis(axis, angle):
    """Rodrigues' rotation about `axis` by `angle`."""
    a = _unit(np.asarray(axis, float))
    K = np.array([[0, -a[2], a[1]],
                  [a[2], 0, -a[0]],
                  [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def rotate_points(points, t, axis=(0.3, 1.0, 0.2), max_angle=np.pi / 2):
    """Rotate points on S^2 by angle t*max_angle about `axis`. Stays on the sphere."""
    R = rotation_matrix_axis(axis, t * max_angle)
    return _np(points) @ R.T


# ----------------------------------------------------------------------
# 3. ground cost = geodesic (great-circle) distance
# ----------------------------------------------------------------------
def geodesic_cost(X, Y):
    """Numpy geodesic distance matrix, M[i,j] = arccos(<x_i, y_j>).  (for building M)."""
    Xn, Yn = _unit(_np(X)), _unit(_np(Y))
    return np.arccos(np.clip(Xn @ Yn.T, -1.0, 1.0))


def geodesic_cost_torch(X, Y, eps=1e-6):
    """Differentiable geodesic cost (clamped so arccos' gradient stays finite)."""
    Xn = torch.nn.functional.normalize(X, dim=-1)
    Yn = torch.nn.functional.normalize(Y, dim=-1)
    return torch.arccos((Xn @ Yn.t()).clamp(-1 + eps, 1 - eps))


# ----------------------------------------------------------------------
# 4. visualization on the sphere
# ----------------------------------------------------------------------
def _set_axes_equal_3d(ax):
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def _wire_sphere(ax, n=24, color="lightgray", alpha=0.15):
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(x, y, z, color=color, alpha=alpha, linewidth=0.4)


def _slerp(a, b, num=16):
    a, b = _unit(a), _unit(b)
    om = np.arccos(np.clip(a @ b, -1.0, 1.0))
    if om < 1e-6:
        return np.stack([a, b])
    t = np.linspace(0, 1, num)[:, None]
    return (np.sin((1 - t) * om) * a[None] + np.sin(t * om) * b[None]) / np.sin(om)


def planner_sphere(X, Y, P, ax=None, title=None, show_cost=False,
                   threshold=1e-9, max_lines=4000, geodesic=True,
                   lw_min=0.15, lw_max=0.5):
    """Sphere analog of `planner`: clouds + transport arcs on S^2. Always makes a legend."""
    X, Y, P = _np(X), _np(Y), _np(P)
    if ax is None:
        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(111, projection="3d")
    _wire_sphere(ax)
    pmax = P.max() if P.size and P.max() > 0 else 1.0
    ij = np.argwhere(P > threshold)
    if len(ij) > max_lines:
        order = np.argsort(P[ij[:, 0], ij[:, 1]])[::-1]
        ij = ij[order[:max_lines]]
    for i, j in ij:
        w = float(P[i, j] / pmax)
        seg = _slerp(X[i], Y[j]) if geodesic else np.stack([X[i], Y[j]])
        ax.plot(seg[:, 0], seg[:, 1], seg[:, 2],
                color="gray", alpha=min(1.0, w), lw=lw_min + (lw_max - lw_min) * w, zorder=1)
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=7, c="tab:red", label="X (source)")
    ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], s=7, c="tab:green", label="Y (target)")
    ax.legend(loc="upper right", fontsize=8)
    if title is not None:
        ax.set_title(title)
    _set_axes_equal_3d(ax)
    ax.set_axis_off()
    return ax


def plot_level_curves_sphere(model, device="cpu", n_points=120, ax=None,
                             cmap="viridis", alpha=0.9, X=None, Y=None, show=False):
    """Color the sphere surface by the learned slicer value f(x). (replaces plot_level_curves)"""
    u = np.linspace(0, 2 * np.pi, n_points)
    v = np.linspace(0, np.pi, n_points)
    uu, vv = np.meshgrid(u, v)
    xs = np.sin(vv) * np.cos(uu)
    ys = np.sin(vv) * np.sin(uu)
    zs = np.cos(vv)
    pts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
    model.eval()
    with torch.no_grad():
        f = model(torch.tensor(pts, dtype=torch.float32, device=device))
        f = f.cpu().numpy().reshape(xs.shape)
    span = f.max() - f.min()
    fn = (f - f.min()) / (span + 1e-9)
    if ax is None:
        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(xs, ys, zs, facecolors=plt.get_cmap(cmap)(fn),
                    rstride=1, cstride=1, linewidth=0, antialiased=False,
                    shade=False, alpha=alpha)
    if X is not None:
        Xn = _np(X); ax.scatter(Xn[:, 0], Xn[:, 1], Xn[:, 2], s=6, c="k")
    if Y is not None:
        Yn = _np(Y); ax.scatter(Yn[:, 0], Yn[:, 1], Yn[:, 2], s=6, c="crimson")
    ax.set_title("Slicer level sets on $S^2$")
    _set_axes_equal_3d(ax)
    ax.set_axis_off()
    if show:
        plt.show()
    return ax

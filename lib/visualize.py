"""
visualize.py  --  Missing module required by SequenceTransfer.ipynb

The notebook does `from visualize import planner`, but no visualize.py ships
with the Min-STP repo. This provides a `planner` that matches every call site
in the notebook:

    planner(X, Y, P, ax=..., title=..., show_cost=False)

- X : (Nx, 2) source points  (numpy array or torch tensor)
- Y : (Ny, 2) target points
- P : (Nx, Ny) transport plan (numpy array)
- ax: optional matplotlib Axes to draw on
- title: subplot title
- show_cost: if True, annotate the transported mass/cost

It draws the two point clouds and the transport lines, and it ALWAYS creates a
legend -- the notebook calls `ax.get_legend().remove()`, which errors if no
legend exists.
"""

import numpy as np
import matplotlib.pyplot as plt


def _to_numpy(a):
    try:
        import torch
        if isinstance(a, torch.Tensor):
            return a.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(a)


def planner(X, Y, P, ax=None, title=None, show_cost=False,
            threshold=1e-9, line_color="gray", max_lines=20000):
    """Scatter source/target clouds and overlay the OT plan P as weighted lines."""
    X = _to_numpy(X)
    Y = _to_numpy(Y)
    P = _to_numpy(P)

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    pmax = P.max() if P.size and P.max() > 0 else 1.0

    # Draw transport edges, opacity/width scaled by transported mass.
    ij = np.argwhere(P > threshold)
    if len(ij) > max_lines:  # guard against huge dense plans
        order = np.argsort(P[ij[:, 0], ij[:, 1]])[::-1]
        ij = ij[order[:max_lines]]
    for i, j in ij:
        w = P[i, j] / pmax
        ax.plot([X[i, 0], Y[j, 0]], [X[i, 1], Y[j, 1]],
                c=line_color, alpha=float(min(1.0, w)),
                lw=0.5 + 1.5 * float(w), zorder=1)

    ax.scatter(X[:, 0], X[:, 1], s=12, c="tab:blue",
               label="X (source)", zorder=2)
    ax.scatter(Y[:, 0], Y[:, 1], s=12, c="tab:orange",
               label="Y (target)", zorder=2)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.6)

    if title is not None:
        ax.set_title(title)
    if show_cost:
        total = float((P > threshold).sum())
        ax.text(0.02, 0.98, f"active edges: {int(total)}",
                transform=ax.transAxes, va="top", fontsize=8)
    ax.set_aspect("equal")
    return ax

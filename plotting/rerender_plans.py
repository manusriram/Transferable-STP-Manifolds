"""
rerender_plans.py -- redraw the plan figures from the cached couplings, with
the transport paths following the surface.

On S^2 the segments are great-circle arcs (the geodesics of the cost).
On M_h they are the k-NN graph shortest paths -- the very paths whose lengths
define d_g -- traced from Dijkstra predecessors, so a drawn curve is the
geodesic the cost charges for.
"""
import argparse, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import dijkstra

import figstyle; figstyle.use()

# A 3-D axes reserves far more height than the sphere fills, so the default
# title sits a long way above the drawing. TITLE_Y pulls it back down into
# that gap; TITLE_SIZE is set against the 12-pt body text, not the 9-pt default.
TITLE_Y, TITLE_SIZE = 0.92, 14

import sphere_utils as S
import bumpy_sphere as B

TASKS = (0, 3, 6)
COSTS = json.load(open("results/plan_figures_eta.json"))


def _title(surf, t, row):
    c = COSTS[surf][str(t)]["exact" if row == 0 else "sliced"]
    lbl = "exact OT" if row == 0 else r"$J_\eta$"
    return rf"$t={t}$, {lbl}: {c:.3f}"


def _edges(P, top):
    """(i, j, weight) for the `top` heaviest destinations of each source."""
    cols = np.argsort(-P, axis=1)[:, :top]
    w = np.take_along_axis(P, cols, axis=1)
    n = P.shape[0]
    out = []
    for i in range(n):
        for c in range(cols.shape[1]):
            if w[i, c] > 0.02 / n:
                out.append((i, int(cols[i, c]), float(w[i, c])))
    return out


def _draw(ax, curves, wmax):
    for seg, m in curves:
        r = float(m / wmax)
        ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], c="gray",
                alpha=float(0.12 + 0.55 * r),
                lw=float(0.20 + 0.45 * r), zorder=1)


def sphere(top_bary=4):
    d = np.load("results/plan_arrays_sphere.npz")
    fig = plt.figure(figsize=(11.5, 7.0))
    for col, t in enumerate(TASKS):
        X, Y = d[f"X_{t}"], d[f"Y_{t}"]
        for row, key in enumerate(("Pex", "Psl")):
            P = d[f"{key}_{t}"]
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            S._wire_sphere(ax)
            ed = (_edges(P, 1) if row == 0 else _edges(P, top_bary))
            wmax = max(e[2] for e in ed)
            _draw(ax, [(S._slerp(X[i], Y[j]), m) for i, j, m in ed], wmax)
            ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=7, c="tab:red", zorder=3)
            ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], s=7, c="tab:green", zorder=3)
            ax.set_title(_title("sphere", t, row), fontsize=TITLE_SIZE,
                         y=TITLE_Y)
            S._set_axes_equal_3d(ax); ax.set_axis_off()
    fig.tight_layout()
    fig.savefig("figures/fig_sliced_plans.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote figures/fig_sliced_plans.png")


def bumpy(seed=0, N=20000, k=16, top_bary=4):
    d = np.load("results/plan_arrays_bumpy.npz")
    cloud = d["cloud"]
    print("  rebuilding the k-NN graph for the geodesic paths ...", flush=True)
    g = B.BumpySphere(seed, N=N, k=k, max_h=0.3, L=8)
    assert np.allclose(g.X, cloud), "cloud mismatch: geometry differs from the cached run"

    sub = np.random.default_rng(0).choice(len(cloud), 6000, replace=False)
    fig = plt.figure(figsize=(11.5, 7.0))
    for col, t in enumerate(TASKS):
        ix, iy = d[f"ix_{t}"], d[f"iy_{t}"]
        _, pred = dijkstra(g.G, directed=False, indices=ix,
                           return_predecessors=True)

        def path(i, j):                      # cloud indices along ix[i] -> iy[j]
            v, out = iy[j], [iy[j]]
            for _ in range(4000):
                v = pred[i, v]
                if v < 0:
                    break
                out.append(v)
            return cloud[out[::-1]]

        for row, key in enumerate(("Pex", "Psl")):
            P = d[f"{key}_{t}"]
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            ax.scatter(cloud[sub, 0], cloud[sub, 1], cloud[sub, 2], s=.6,
                       c="#dcdcdc", alpha=.35, linewidth=0, zorder=0)
            ed = (_edges(P, 1) if row == 0 else _edges(P, top_bary))
            wmax = max(e[2] for e in ed)
            _draw(ax, [(path(i, j), m) for i, j, m in ed], wmax)
            ax.scatter(*cloud[ix].T, s=7, c="tab:red", zorder=3)
            ax.scatter(*cloud[iy].T, s=7, c="tab:green", zorder=3)
            ax.set_title(_title("bumpy", t, row), fontsize=TITLE_SIZE,
                         y=TITLE_Y)
            ax.set_axis_off()
            lim = np.abs(cloud).max() * .78
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            try: ax.set_box_aspect((1, 1, 1))
            except Exception: pass
        print(f"  M_h task {t} drawn", flush=True)
    fig.tight_layout()
    fig.savefig("figures/fig_bumpy_plans.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote figures/fig_bumpy_plans.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="both")
    ap.add_argument("--top", type=int, default=4)
    a = ap.parse_args()
    if a.which in ("both", "sphere"): sphere(top_bary=a.top)
    if a.which in ("both", "bumpy"):  bumpy(top_bary=a.top)

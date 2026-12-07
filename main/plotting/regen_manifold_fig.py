"""
regen_manifold_fig.py -- redraw figures/fig_bumpy_manifold.png.

The original of this figure had no script left in the repository, so this
rebuilds it from the same geometry the experiments use: the height field h and
three eigenvectors of the Coifman--Lafon alpha=1 graph Laplacian, which are the
coordinates of Phi_{K,t}.

The fields live on the N-point cloud; they are carried to a smooth lat-lon mesh
by nearest neighbour purely for rendering, so what is drawn is the cloud field.
"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from scipy.spatial import cKDTree

import figstyle; figstyle.use()
import bumpy_sphere as B

SEED, N, K = 0, 20000, 8
MODES = (1, 2, 4)          # the eigenvectors the caption names
NLAT, NLON = 220, 440


def mesh(coef, eps):
    th = np.linspace(1e-3, np.pi - 1e-3, NLAT)
    ph = np.linspace(0, 2 * np.pi, NLON)
    T, P = np.meshgrid(th, ph, indexing="ij")
    U = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
    h = eps * B.grf_h(U.reshape(-1, 3), coef).reshape(T.shape)
    return U, (1.0 + h)[..., None] * U, h


def panel(ax, X, field, cmap):
    v = np.abs(field).max()
    norm = colors.Normalize(-v, v) if cmap == "coolwarm" else \
           colors.Normalize(field.min(), field.max())
    ax.plot_surface(X[..., 0], X[..., 1], X[..., 2], rstride=1, cstride=1,
                    facecolors=matplotlib.colormaps[cmap](norm(field)),
                    linewidth=0, antialiased=False, shade=False)
    ax.set_axis_off()
    lim = np.abs(X).max() * 0.80
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    try: ax.set_box_aspect((1, 1, 1))
    except Exception: pass
    ax.view_init(elev=18, azim=-62)


def sci(x):
    """7.12e-04 -> 7.12\\times 10^{-4}; the caller supplies the $ $."""
    e = int(np.floor(np.log10(abs(x))))
    return rf"{x / 10 ** e:.2f}\times 10^{{{e}}}"


def main():
    print("building geometry ...", flush=True)
    g = B.BumpySphere(SEED, N=N, k=16, max_h=0.3, L=8)
    g.build_feature_map(K=K, t_ratio=0.05)
    coef = B.grf_coefficients(SEED, L=8, s=2.0)

    U, X, hmesh = mesh(coef, g.eps)
    tree = cKDTree(g.U)
    _, nn = tree.query(U.reshape(-1, 3))

    fig = plt.figure(figsize=(11.0, 2.9))
    ax = fig.add_subplot(1, 4, 1, projection="3d")
    panel(ax, X, hmesh, "coolwarm")
    ax.set_title(r"$\mathcal{M}_h$, color $= h$", fontsize=13, y=0.99)

    for c, j in enumerate(MODES, start=2):
        f = g.phi_all[:, j][nn].reshape(U.shape[:2])
        ax = fig.add_subplot(1, 4, c, projection="3d")
        panel(ax, X, f, "viridis")
        ax.set_title(rf"$\varphi_{{{j}}}$, $\lambda_{{{j}}}={sci(g.lam_all[j])}$",
                     fontsize=13, y=0.99)
        print(f"  mode {j}: lambda = {g.lam_all[j]:.3e}", flush=True)

    fig.tight_layout()
    fig.savefig("figures/fig_bumpy_manifold.png", dpi=200, bbox_inches="tight")
    print("wrote figures/fig_bumpy_manifold.png")


if __name__ == "__main__":
    main()

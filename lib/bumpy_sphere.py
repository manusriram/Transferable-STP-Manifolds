"""
bumpy_sphere.py -- intrinsic geometry stack for the manifold

    M_h = { (1 + h(u)) u : u in S^2 },   h = truncated Gaussian random field.

Stage 0  background cloud  : N Fibonacci points pushed to M_h; task samples are
                             snapped to distinct cloud points (exact eigenvector
                             values at every sample, no Nystrom needed).
Stage 1  geodesic cost     : k-NN graph with ambient edge lengths; multi-source
                             Dijkstra gives the sample-to-sample geodesic block.
Stage 2  feature map       : Coifman-Lafon alpha=1 normalized graph Laplacian,
                             Phi_{K,t}(x) = c (e^{-lam_1 t/2} phi_1(x), ..., e^{-lam_K t/2} phi_K(x)).

One realization of h per seed; the manifold is fixed, only the measures drift.
"""

import numpy as np
from scipy.special import sph_harm_y
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh


# ----------------------------------------------------------------------
# manifold: truncated GRF on S^2
# ----------------------------------------------------------------------
def _angles(u):
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    theta = np.arccos(np.clip(u[:, 2], -1.0, 1.0))        # polar
    phi = np.arctan2(u[:, 1], u[:, 0]) % (2 * np.pi)      # azimuth
    return theta, phi


def real_sph_harm(l, m, theta, phi):
    """Real spherical harmonic Y_{lm} (scipy: sph_harm_y(n=l, m, theta=polar, phi=azimuth))."""
    if m == 0:
        return np.real(sph_harm_y(l, 0, theta, phi))
    Y = sph_harm_y(l, abs(m), theta, phi)
    return np.sqrt(2.0) * (np.real(Y) if m > 0 else np.imag(Y))


def grf_coefficients(seed, L=8, s=2.0, l_min=2):
    """a_{lm} ~ N(0, C_l), C_l proportional to l^{-2s}, for l = l_min..L."""
    rng = np.random.default_rng(seed)
    coef = {}
    for l in range(l_min, L + 1):
        C_l = float(l) ** (-2.0 * s)
        for m in range(-l, l + 1):
            coef[(l, m)] = rng.normal(0.0, np.sqrt(C_l))
    return coef


def grf_h(u, coef):
    """Unscaled h(u) = sum_{lm} a_{lm} Y_{lm}(u) on unit vectors u."""
    theta, phi = _angles(u)
    h = np.zeros(len(u))
    for (l, m), a in coef.items():
        h += a * real_sph_harm(l, m, theta, phi)
    return h


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


# ----------------------------------------------------------------------
# the geometry stack
# ----------------------------------------------------------------------
class BumpySphere:
    def __init__(self, seed, N=20000, k=16, L=8, s=2.0, max_h=0.3,
                 h_zero=False, verbose=False):
        self.seed, self.N, self.k = seed, N, k
        self.U = fibonacci_sphere(N)                       # base sphere
        if h_zero:
            self.h = np.zeros(N)
            self.eps = 0.0
        else:
            coef = grf_coefficients(seed, L=L, s=s)
            h_raw = grf_h(self.U, coef)
            self.eps = max_h / np.abs(h_raw).max()         # scale so max|h| = max_h
            self.h = self.eps * h_raw
        assert (1.0 + self.h).min() > 0, "1+h must stay positive (star-shaped)"
        self.X = (1.0 + self.h)[:, None] * self.U          # push to M_h
        self._tree_base = cKDTree(self.U)
        self._build_graph(verbose)
        self.Phi = None

    # ---------------- stage 1: k-NN graph + geodesics ----------------
    def _build_graph(self, verbose):
        tree = cKDTree(self.X)
        d, j = tree.query(self.X, k=self.k + 1)
        d, j = d[:, 1:], j[:, 1:]
        i = np.repeat(np.arange(self.N), self.k)
        W = coo_matrix((d.ravel(), (i, j.ravel())), shape=(self.N, self.N))
        W = W.maximum(W.T).tocsr()                         # symmetrize
        self.G = W
        self.knn_d = d
        self.sigma = float(np.median(d[:, -1]))             # kernel bandwidth
        if verbose:
            print(f"  graph: N={self.N} k={self.k} edges={W.nnz//2} sigma={self.sigma:.4f}")

    def geo_block(self, idx_a, idx_b):
        """Geodesic (graph shortest-path) distances between two index sets."""
        D = dijkstra(self.G, directed=False, indices=np.asarray(idx_a))
        return D[:, np.asarray(idx_b)]

    def geo_from(self, idx_a):
        return dijkstra(self.G, directed=False, indices=np.asarray(idx_a))

    # ---------------- stage 0: snapping samples to the cloud ----------------
    def snap_unique(self, U_samples, k_cand=48):
        """Nearest *unused* cloud point for each base-sphere sample (no duplicates)."""
        _, cand = self._tree_base.query(U_samples, k=k_cand)
        used = np.zeros(self.N, bool)
        out = np.empty(len(U_samples), int)
        for n in range(len(U_samples)):
            for c in cand[n]:
                if not used[c]:
                    used[c] = True
                    out[n] = c
                    break
            else:
                raise RuntimeError("snap_unique: exhausted candidates; raise k_cand or N")
        return out

    # ---------------- stage 2: Coifman-Lafon alpha=1 Laplacian ----------------
    def build_feature_map(self, K=8, t_ratio=0.05, verbose=False):
        """Phi_{K,t}(x) = c (e^{-lam_1 t/2} phi_1(x), ..., e^{-lam_K t/2} phi_K(x)).

        alpha=1 density normalization: W -> W / (q q^T), q = row sums, so the
        eigenvectors approximate the Laplace-Beltrami eigenfunctions of M_h even
        though the pushed-forward Fibonacci cloud is non-uniform on M_h.
        t is chosen so that e^{-lam_K t/2} / e^{-lam_1 t/2} = t_ratio (>= 1e-2).
        """
        W = self.G.copy()
        W.data = np.exp(-(W.data ** 2) / self.sigma ** 2)
        q = np.asarray(W.sum(axis=1)).ravel()
        Qi = diags(1.0 / q)
        Wt = Qi @ W @ Qi                                    # alpha = 1
        d = np.asarray(Wt.sum(axis=1)).ravel()
        Dh = diags(1.0 / np.sqrt(d))
        A = Dh @ Wt @ Dh                                    # symmetric, spectrum in (-1, 1]
        # ARPACK's start vector comes from a process-level saved seed that
        # advances across calls, so without v0 two calls in one process return
        # eigenvectors with different (arbitrary) signs.  The MLP slicer eats Phi
        # directly and is not sign-equivariant, so that made whole runs depend on
        # process layout.  Pin v0 and canonicalize the sign of each eigenvector.
        v0 = np.full(A.shape[0], 1.0 / np.sqrt(A.shape[0]))
        mu, V = eigsh(A, k=K + 1, which="LA", v0=v0)
        order = np.argsort(-mu)
        mu, V = mu[order], V[:, order]
        for c in range(V.shape[1]):                         # sign canonicalization
            j = int(np.argmax(np.abs(V[:, c])))
            if V[j, c] < 0:
                V[:, c] = -V[:, c]
        lam = 1.0 - mu                                      # eigenvalues of I - A
        phi = (Dh @ V)                                      # random-walk eigenvectors
        phi = phi / np.sqrt((phi ** 2).mean(axis=0, keepdims=True))   # unit RMS
        self.lam_all, self.phi_all = lam, phi
        lam1, lamK = lam[1], lam[K]
        t = -2.0 * np.log(t_ratio) / (lamK - lam1)
        w = np.exp(-lam[1:K + 1] * t / 2.0)
        Phi = phi[:, 1:K + 1] * w[None, :]
        c = 1.0 / np.linalg.norm(Phi, axis=1).mean()        # mean ||Phi|| = 1
        self.Phi = c * Phi
        self.K, self.t, self.t_ratio, self.c_scale = K, t, t_ratio, c
        self.lam = lam[1:K + 1]
        if verbose:
            print(f"  laplacian: lam_1={lam1:.3e} lam_K={lamK:.3e} t={t:.1f} "
                  f"tail ratio={w[-1]/w[0]:.3f}")
        return self.Phi

    # ---------------- stage 3: distortion of Phi vs geodesic ----------------
    def distortion(self, n_src=128, n_pairs=20000, d_min=None, rng=None):
        """Ratios ||Phi(x)-Phi(x')|| / d_g(x,x') over random pairs."""
        rng = np.random.default_rng(self.seed if rng is None else rng)
        src = rng.choice(self.N, n_src, replace=False)
        Dg = self.geo_from(src)                              # (n_src, N)
        i = rng.integers(0, n_src, n_pairs)
        j = rng.integers(0, self.N, n_pairs)
        dg = Dg[i, j]
        dphi = np.linalg.norm(self.Phi[src[i]] - self.Phi[j], axis=1)
        d_min = 2.0 * self.sigma if d_min is None else d_min
        keep = np.isfinite(dg) & (dg > d_min)
        dg, dphi = dg[keep], dphi[keep]
        r = dphi / dg
        return dict(dg=dg, dphi=dphi, ratio=r,
                    c_phi=float(r.min()), L_phi=float(r.max()),
                    distortion=float(r.max() / r.min()),
                    c_phi_q01=float(np.quantile(r, 0.01)),
                    L_phi_q99=float(np.quantile(r, 0.99)))

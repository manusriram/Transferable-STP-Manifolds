"""
spectrum_calibration.py -- what one unit of graph-Laplacian time is worth in
manifold units.

Section~\\ref{sec:bumpy} reports heat scales t in the units of the alpha=1 graph
Laplacian, which are not comparable to the t->0 expansion of
Proposition~\\ref{curvature-constants} without a conversion. The conversion is
read off the exact sphere, where the answer is known: the first nontrivial
Laplace--Beltrami eigenvalue of S^2 is lambda_1 = 2, with multiplicity 3
(the ell=1 triple). Running the same pipeline at h == 0 and reading off the
triple gives the scale factor

    t_manifold = t_graph * lambda_1^graph / 2 .

The triple is not exactly degenerate on a finite graph, so this reports the
spread as well as the mean; the spread bounds the accuracy of the conversion.

Usage:  python3 run.py experiments/bumpy/spectrum_calibration.py
"""

import json, os
import numpy as np

import bumpy_sphere as B

TRUE_LAMBDA_1 = 2.0        # first nontrivial eigenvalue of the unit S^2


GRID = [(10000, 16), (20000, 12), (20000, 16), (20000, 24), (40000, 16)]


def sphere_lambda1(grid=None, K=8, t_ratio=0.05, N=20000, k=16):
    """Calibrate on the exact sphere, and sweep the discretization.

    Seeding does nothing here: at h == 0 the Fibonacci cloud is deterministic,
    so repeating the computation at several seeds returns bit-identical rows and
    carries no replication at all. The quantity that does move the calibration
    is the discretization -- the cloud size N and the neighbour count k, which
    together set the graph bandwidth -- so that is what is swept. The spread
    over the grid is the uncertainty the conversion actually inherits.
    """
    rows = []
    for (Ni, ki) in (grid or GRID):
        g = B.BumpySphere(0, N=Ni, k=ki, max_h=0.0, L=8)   # h == 0: exact sphere
        g.build_feature_map(K=K, t_ratio=t_ratio)
        lam = np.asarray(g.lam, float)
        triple = lam[:3]                                   # the ell = 1 block
        rows.append(dict(
            N=int(Ni), k=int(ki),
            lam=[float(v) for v in lam],
            triple=[float(v) for v in triple],
            lambda1=float(triple.mean()),
            t_graph=float(g.t),
            # The conversion is meant to CANCEL the discretization scale: the
            # graph Laplacian's eigenvalues scale with the bandwidth, and
            # t = -2 log r / (lam_K - lam_1) scales inversely, so the product
            # t * lam_1 / 2 should be stable across the grid even though
            # lam_1 alone is not. Whether it is, is the test of the calibration.
            t_manifold=float(g.t * triple.mean() / TRUE_LAMBDA_1),
            triple_spread=float((triple.max() - triple.min()) / triple.mean()),
            # the ell=2 block is the next FIVE eigenvalues; comparing the block
            # means rather than single members is the stable form of the check
            gap_to_ell2=float(lam[3:8].mean() / triple.mean())))   # true 6/2 = 3
    ref = [r for r in rows if r["N"] == N and r["k"] == k] or rows
    lam1 = float(ref[0]["lambda1"])
    l_all = np.array([r["lambda1"] for r in rows])
    tm = np.array([r["t_manifold"] for r in rows])
    return dict(rows=rows, lambda1=lam1,
                lambda1_grid_min=float(l_all.min()),
                lambda1_grid_max=float(l_all.max()),
                lambda1_grid_spread=float((l_all.max() - l_all.min()) / lam1),
                scale=float(lam1 / TRUE_LAMBDA_1),
                ell2_ratio=float(np.mean([r["gap_to_ell2"] for r in rows])),
                ell2_ratio_at_ref=float(ref[0]["gap_to_ell2"]),
                t_manifold_grid_min=float(tm.min()),
                t_manifold_grid_max=float(tm.max()),
                t_manifold_grid_spread=float((tm.max() - tm.min()) / tm.mean()),
                config=dict(grid=[list(x) for x in (grid or GRID)], K=K,
                            t_ratio=t_ratio, reference=[N, k],
                            true_lambda1=TRUE_LAMBDA_1,
                            note="h==0 is deterministic; the sweep is over the "
                                 "discretization, not over seeds"))


def convert(graph_t, scale):
    """t in graph units -> t in manifold units."""
    return float(graph_t) * scale


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    out = sphere_lambda1()
    print("ell=1 block over the discretization grid:")
    for r in out["rows"]:
        print("  N=%-6d k=%-3d  lambda_1 %.4e  triple spread %.1f%%  "
              "lam_{ell=2}/lam_{ell=1} %.3f (true 3)"
              % (r["N"], r["k"], r["lambda1"], 100 * r["triple_spread"],
                 r["gap_to_ell2"]), "  t_graph %8.0f -> t_manifold %.3f"
              % (r["t_graph"], r["t_manifold"]))
    print("\nlambda_1^graph = %.4e at the reference (N=20000, k=16);"
          " %.1f%% spread over the grid" % (out["lambda1"],
                                            100 * out["lambda1_grid_spread"]))
    print("  ->  t_manifold = %.4e * t_graph" % out["scale"])
    print("  CONVERTED scale at K=8, r=0.05: %.3f to %.3f over the grid"
          " (%.0f%% spread) against %.0f%% in lambda_1 alone"
          % (out["t_manifold_grid_min"], out["t_manifold_grid_max"],
             100 * out["t_manifold_grid_spread"],
             100 * out["lambda1_grid_spread"]))
    # the heat scales the paper quotes, converted with this factor
    const = json.load(open("results/bumpy_constants.json"))
    print("\nheat scales in manifold units:")
    for K in (4, 8, 16):
        ts = [c["t"] for c in const if c["Kf"] == K]
        if ts:
            print("  K=%-3d t_graph %s  ->  t_manifold %s" % (
                K, np.array2string(np.array(sorted(ts)), precision=0),
                np.array2string(np.array([convert(t, out["scale"]) for t in sorted(ts)]),
                                precision=2)))
    json.dump(out, open("results/spectrum_calibration.json", "w"), indent=1)
    print("\nwrote results/spectrum_calibration.json")

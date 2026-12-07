"""
make_task_figure.py -- figures/fig_task_sequence.pdf
The S^2 drift sequence: source (6 vMF on a latitude ring) -> target (single
pole-to-pole spherical spiral), with the exact OT plan drawn as geodesic arcs.
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ot, os
import transfer_experiment as TE
import sphere_utils as S

os.makedirs("figures", exist_ok=True)
rng = np.random.default_rng(0)
n, T = 256, 7
tasks = TE.make_tasks(n=n, T=T, rng=rng)
X0, Y0 = tasks[0]

plt.rcParams.update({"font.size": 8})
fig = plt.figure(figsize=(14, 2.5))
a = np.ones(n) / n
for i, (X, Y) in enumerate(tasks):
    ax = fig.add_subplot(1, T, i + 1, projection="3d")
    M = S.geodesic_cost(X, Y) ** 2
    P = ot.emd(a, a, M)
    cost = float((P * M).sum())
    drift = TE.w2_drift(X0, X) + TE.w2_drift(Y0, Y)
    S.planner_sphere(X, Y, P, ax=ax,
                     title=f"$t={i}$\n$W_2^2$={cost:.2f}, drift={drift:.2f}")
    ax.get_legend().remove()
    ax.title.set_size(8)
fig.tight_layout()
fig.savefig("figures/fig_task_sequence.pdf", bbox_inches="tight")
fig.savefig("figures/fig_task_sequence.png", dpi=200, bbox_inches="tight")
print("wrote figures/fig_task_sequence.pdf / .png")

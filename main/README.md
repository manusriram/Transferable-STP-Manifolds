# Experiments — Transferable Sliced Transport Plans on Riemannian Manifolds

Everything reported in the paper is produced by the scripts below. Run each one
from this folder through `run.py`, which makes the other folders importable:

```bash
python3 run.py experiments/eta/run_main_eta.py --surface bumpy --seeds 10
```

Outputs land in `results/` (JSON + LaTeX fragments) and `figures/` (PDF + PNG).
`../paper/figures/` holds the copies the paper uses.

## Layout

| folder | contents |
|---|---|
| `run.py` | launcher: puts the source folders on the import path and runs a script from this folder |
| `lib/` | shared modules: sphere and bumpy-sphere geometry, slicers, sliced baselines, plot style |
| `experiments/sphere/` | the S^2 transfer protocol, slicer drift, the S^2 sliced baseline |
| `experiments/bumpy/` | the `M_h` protocol and the graph-Laplacian time calibration |
| `experiments/eta/` | the runs at `eta = 0.1` behind the reported results, timing and `Lip(f)` |
| `experiments/controls/` | controls and robustness runs: bounded slicer, eps-tau, rough surface, scaling |
| `analysis/` | `stats_report.py`, every inferential number in the paper |
| `plotting/` | figure and table scripts |
| `tools/` | notebook builders and the chunked-result merger |
| `tests/` | `tests/test_stp_cost.py` |
| `notebooks/` | the two working notebooks (first cell calls `run.setup()`) |
| `third_party/min_stp/` | three files from Liu et al.'s Min-STP repository, which you add yourself (see the last section) |
| `results/` | JSON and LaTeX outputs |
| `figures/` | figure outputs |

## Requirements

See `../requirements.txt`. No GPU is needed.

## Reproducing everything

The numbers in the camera-ready paper come from the runs listed in the top-level
`README.md` under "Reproducing the paper". The list below also includes earlier
`eta = 0` runs and controls.

```bash
# S^2: transferability under drift (+ cold-start control), and slicer drift
python3 run.py experiments/sphere/transfer_experiment.py --seeds 5 --epochs 1500
python3 run.py experiments/sphere/run_slicer_drift.py

# M_h (bumpy sphere): geometry calibration, feature-map constants, transfer
python3 run.py experiments/bumpy/bumpy_experiment.py --stage calib
python3 run.py experiments/bumpy/bumpy_experiment.py --stage distortion
python3 run.py experiments/bumpy/bumpy_experiment.py --stage constants
python3 run.py experiments/bumpy/bumpy_experiment.py --stage transfer  --seeds 5 --epochs 1500
python3 run.py experiments/bumpy/bumpy_experiment.py --stage ambient   --seeds 5 --epochs 1500   # control
python3 run.py experiments/bumpy/bumpy_experiment.py --stage far       --seeds 5 --epochs 1500   # control
python3 run.py experiments/bumpy/bumpy_experiment.py --stage drift     --seeds 5 --epochs 1500
python3 run.py experiments/bumpy/bumpy_experiment.py --stage control   --seeds 5 --epochs 1500   # control
python3 run.py experiments/bumpy/bumpy_experiment.py --stage ablateK   --seeds 5 --epochs 1500
python3 run.py experiments/bumpy/bumpy_experiment.py --stage etabias   --epochs 1500
python3 run.py experiments/bumpy/bumpy_experiment.py --stage eta       --seeds 5 --epochs 1500

# scale-constrained slicer: drift, bias-vs-eta, and the training-free baseline
python3 run.py experiments/controls/run_bounded.py --stage all --seeds 5 --epochs 1500
python3 run.py experiments/controls/eta_window.py --epochs 1500 --n_mc 300000
python3 run.py experiments/controls/eps_tau.py --seeds 5 --epochs 1500            # epsilon-tau, parent fixed
python3 run.py experiments/controls/run_linear_transfer.py                        # optimized/carried linear slicer
python3 run.py experiments/controls/run_scale_controls.py --stage all --seeds 5   # warm-vs-cold bounded, best-of-N MLPs
python3 run.py experiments/controls/run_alpha_tracking.py --stage all --seeds 5  # alpha tracking ||f||; linear w/ same surrogate
python3 run.py experiments/controls/eps_tau.py --stage bumpy --seeds 5           # eps-tau on M_h at eta=0 and 0.1
python3 run.py experiments/controls/eps_tau.py --stage euclid --seeds 5          # prior Euclidean construction
python3 run.py experiments/controls/run_rough.py --stage all --seeds 5           # rough surface; J_eta eps-tau
python3 run.py experiments/controls/run_scaling.py --stage all --seeds 5         # n-scaling; warm-chain entropy; matched dim

# every inferential number in the paper
python3 run.py analysis/stats_report.py

# figures and LaTeX tables
python3 run.py plotting/make_figure_table.py
python3 run.py plotting/make_bumpy_figures.py
python3 run.py plotting/make_plan_figures.py
```

## What each file does

| file | role |
|---|---|
| `experiments/sphere/transfer_experiment.py` | S^2 task sequence, slicer training, transfer + cold-start arms, slicer drift |
| `experiments/bumpy/bumpy_experiment.py` | same protocol on `M_h`, plus the geometry stages and all controls |
| `lib/bumpy_sphere.py` | the bumpy sphere: k-NN graph, graph geodesic, Coifman–Lafon Laplacian, feature map `Phi_{K,t}`, distortion |
| `lib/sphere_utils.py`, `lib/vmf.py` | sphere sampling, geodesic cost, 3-D plotting |
| `third_party/min_stp/lapsum.py`, `softsort.py` | differentiable sorting used by the training loop |
| `third_party/min_stp/models.py` | the MLP slicer |
| `analysis/stats_report.py` | **every p-value, correlation and interval reported in the paper** |
| `plotting/make_figure_table.py` | S^2 bar figure and the per-task cost table |
| `plotting/make_bumpy_figures.py` | all `M_h` figures and LaTeX fragments |
| `plotting/make_plan_figures.py` | the two transport-plan figures, from the reported protocol |
| `lib/bounded_slicer.py` | slicer with spectrally normalized layers, so `Lip(f)` is controlled and measured |
| `lib/sliced_baselines.py` | min-SWGG and the single-coordinate slice: training-free comparators |
| `experiments/controls/run_bounded.py` | drift, bias-vs-eta and the SWGG sweep under the constrained slicer |
| `experiments/controls/eta_window.py` | dense float64 sweep of eta across the threshold where the bound is active |
| `experiments/controls/eps_tau.py` | epsilon-tau with the parent held fixed, and the chain control |
| `experiments/controls/run_linear_transfer.py` | optimized and carried linear directions |
| `experiments/controls/run_scaling.py` | cost and wall clock against n; warm-chain entropy; matched-dimension feature maps |
| `experiments/controls/run_rough.py` | intrinsic vs Euclidean on a rough surface; epsilon-tau measured in J_eta |
| `experiments/controls/run_alpha_tracking.py` | warm-vs-cold with the smoothing scale tracking the slicer; matched-surrogate linear slicer |
| `experiments/controls/run_scale_controls.py` | warm-vs-cold under the bounded slicer; best of N untrained MLPs |
| `plotting/make_drift_figure.py` | the S^2 drift figure (previously only inside a notebook) |

## Experimental arms

Per (seed, task) the transfer experiments record:

- `random` — a fresh slicer, evaluated before any optimization on task `t`
- `transferred` — `f*_{t-1}`, evaluated before any optimization on task `t`
- `transferred0` — `f*_0`, evaluated on task `t` (probes the ε–τ relation directly)
- `final` — the warm-started converged cost, i.e. the `f*_t` continuing the chain
- `cold` — **fresh-initialized converged cost, same budget, same task**
- `iters_warm` / `iters_cold` — iterations to reach the cold converged cost
- `time_warm` / `time_cold` — wall clock per task

Controls: `ambient` (the R^3 inclusion as `Phi` instead of the spectral map),
`far` (30°/task, so `t=6` is 180° from `t=0`), `control` (no rotation, κ frozen).

## Conventions

- **Seeds** are `1000 + s` for `s = 0..4`, set on `numpy`, `torch` and the local `Generator`.
- **Dispersion** is the sample standard deviation (`ddof=1`).
- **Per-task tests** are paired t-tests across the 5 seeds; the seed-level test is a
  one-sample t on the 5 per-seed mean gaps. Wilcoxon is reported alongside (its floor
  at n=5 is 0.0625). Bonferroni is over the 6 per-task tests within a surface.
- **Drift correlations** are Spearman against the actual `W_2` drift, not the task
  index, and the treatment-vs-control comparison applies a Fisher-z transform first.

## Two bugs fixed after the first draft

1. **`bumpy_sphere.build_feature_map`** called `eigsh` without `v0`. ARPACK's start
   vector comes from a process-level seed that advances across calls, so two builds
   in one process returned eigenvectors with different signs; the MLP consumes `Phi`
   directly and is not sign-equivariant, which made results depend on process layout.
   `v0` is now pinned and each eigenvector's sign is canonicalized.
2. **`bumpy_experiment.train_slicer_M`** drew `xi` inside the closure, which is called
   four times per iteration, so at `eta > 0` source and target were perturbed by
   *independent* noise. `J_eta` is an expectation over lifts of a **single** perturbed
   slicer, so there was no common slicer and no lift. `xi` is now drawn once per
   iteration and shared.

Neither affected any `eta = 0` number except through (1).

## Third-party code

The experiments import `lapsum.py`, `softsort.py` and `models.py` from Liu et al.'s
Min-STP repository (https://github.com/xinranliueva/Min-STP). That repository has no
license, so these files are not redistributed here. `third_party/min_stp/README.md`
shows how to add them.

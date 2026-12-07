"""
run_slicer_drift.py -- compute slicer drift ||f*_t - f*_0||_inf vs W_2 drift.

Two runs:
  results/slicer_drift.json          drift sequence (10 deg/task, kappa 60->40)
  results/slicer_drift_control.json  NO-DRIFT control (0 deg/task, kappa fixed)

The control is the key sanity check: in the sequential chain, task t's slicer has
had t*1500 more gradient steps than task 0's, so ANY drift metric trends upward
from cumulative training alone. If the control is flat and the main run is not,
the trend is attributable to distributional drift rather than training time.
"""
import json, os
import transfer_experiment as TE

os.makedirs("results", exist_ok=True)

print("=== main: 10 deg/task, kappa 60->40 ===")
main = TE.run_slicer_drift(seeds=5, T=7, n=256, epochs=1500, deg=10.0)
json.dump(main, open("results/slicer_drift.json", "w"), indent=2)

print("\n=== control: 0 deg/task, kappa fixed at 60 ===")
ctrl = TE.run_slicer_drift(seeds=5, T=7, n=256, epochs=1500, deg=0.0,
                           kappa0=60.0, kappa1=60.0)
json.dump(ctrl, open("results/slicer_drift_control.json", "w"), indent=2)

print("\nwrote results/slicer_drift.json and results/slicer_drift_control.json")

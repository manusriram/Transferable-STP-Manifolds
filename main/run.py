"""Run any script in this folder with the paths it expects.

    python3 run.py experiments/eta/run_main_eta.py --surface bumpy --seeds 10

The scripts import each other by bare module name (``import bumpy_sphere``) and
read and write ``results/`` and ``figures/`` relative to this folder. This
launcher puts every source subfolder on the import path, changes into this
folder, and runs the script as ``__main__`` with the remaining arguments.
Notebooks call ``run.setup()`` in their first cell for the same effect.
"""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIRS = [
    "lib",
    "third_party/min_stp",
    "experiments/sphere",
    "experiments/bumpy",
    "experiments/eta",
    "experiments/controls",
    "analysis",
    "plotting",
    "tools",
    "tests",
]


def setup():
    """Put the source folders on sys.path and make this folder the working directory."""
    os.chdir(ROOT)
    for d in reversed(SOURCE_DIRS):
        p = os.path.join(ROOT, d)
        if p not in sys.path:
            sys.path.insert(0, p)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) > 1 else 1)
    script = os.path.abspath(sys.argv[1])
    if not os.path.isfile(script):
        script = os.path.join(ROOT, sys.argv[1])
    if not os.path.isfile(script):
        sys.exit(f"run.py: no such script: {sys.argv[1]}")
    setup()
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()

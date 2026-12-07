"""
figstyle.py -- one matplotlib style for every figure in the paper.

The manuscript is set in Times (newtxtext/newtxmath), so the figures are too:
with a local LaTeX we hand the text to LaTeX and load newtx there, and without
one we fall back to STIX, which is a Times clone and renders $J_\\eta$, $K$ and
the rest close enough to the body text to be indistinguishable at print size.
Computer Modern is deliberately not used -- it is the wrong face for a Times
manuscript.

    import figstyle; figstyle.use()
"""
import shutil

import matplotlib
import matplotlib.pyplot as plt

USETEX = shutil.which("latex") is not None


def use(size=9):
    """Apply the Times/LaTeX style. `size` is the base font size in points."""
    plt.rcParams.update({
        "text.usetex": USETEX,
        # newtx is what the manuscript loads, so ask LaTeX for it as well;
        # without this matplotlib would silently typeset in Computer Modern.
        "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": size,
        "axes.titlesize": size,
        "axes.labelsize": size,
        "xtick.labelsize": size - 1,
        "ytick.labelsize": size - 1,
        "legend.fontsize": size - 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    })
    return USETEX

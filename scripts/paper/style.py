"""Shared matplotlib style for the paper-1 figures (docs/paper-writing/figures/, not in git).

JFM page: \\textwidth = 32 pc = 5.31 in; CUP Times text, so the figures use LaTeX (newtx Times) for every label,
with math in LaTeX notation ($\\Delta P_x$, $k/k_c$, ...). Needs `module load texlive/2023` before python.

Legends: northwest, northeast or outside east (legend_east), as fits each panel. One colour and line style per
model throughout the paper (MODEL); DNS is always black.

    from style import apply, save, MODEL, FIGDIR, W1, W2
"""
import os, shutil, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
FIGDIR = ROOT / "docs" / "paper-writing" / "figures"
STORE = Path(os.environ.get("THINFILM_STORE", "/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml"))
DATA = Path(os.environ.get("THINFILM_DATA", STORE / "datasets"))
SC = STORE / "codes/ml-models/structured_closure"
FINAL = "abl22_tgt_mxtw_osfull_linqxx_seed{}"   # final model (23 Dec): ΔM_x + ΔT_w + linear-only q_xx, seed 0 reported, `_sg2` at run time
FKEY = "linq"                                   # its key prefix in broadband_stats.pkl and oracle_errors.npz
MXTW = "abl22_tgt_mxtw_osfull_seed{}"           # comparison: ΔM_x + ΔT_w target, same inputs/constraints/band
MSEED = 1                                       # its seed (seed rule, rank_table.py)
LUMPED = "mlp_lumped_s0.5_L10_ext22_osfull_seed{}"          # comparison: lumped target (final model until 18 Dec)
OLDBAND = "mlp_lumped_s0.5_L10_ext22_seed{}"                # lumped target, forced (old) band, ablation row
# CAND: the comparison model of the third slot (MODEL["cand"]): run pattern, key prefix in the caches, seeds, shown seed, label,
# bar letter, file suffix. Default: lumped target, seed 1 (seed rule). --stepb: the lumped model trained on the 11-step d_t q
# (step bursts, docs/plans/step-burst-plan.md), seed 2; files get the suffix _stepb. The figures with the lumped model as
# the final one, and the former --linqxx option, are in git at 9a74406.
STEPB = "stepb_e2e_lumped_osfull_seed{}"
WITH_STEPB = "--stepb" in sys.argv
assert "--linqxx" not in sys.argv, "linqxx is the final model now (FINAL); no --linqxx option"
CAND = dict(run=LUMPED, key="seed", seeds=range(5), shown=1, label="Learned, lumped", letter="L", suffix="")
if WITH_STEPB:
    CAND = dict(run=STEPB, key="sb", seeds=range(3), shown=2, label=r"Learned, 11-step $\partial_t q$", letter="S", suffix="_stepb")

W1 = 5.31          # full text width (in)
W2 = 2.55          # half width

INK, GRID = "#1a1a19", "#dddddd"
BLUE, ORANGE, GREEN, RED, VIOLET, GREY, AQUA, MAGENTA = (
    "#2a78d6", "#eb6834", "#008300", "#e34948", "#6250d6", "#7b7b77", "#1baf7a", "#e87ba4")

# label, colour, line style, marker
MODEL = {
    "dns":     dict(label="DNS", color="k", ls="-", marker="o"),
    "lavalle": dict(label="Lavalle", color=ORANGE, ls="--", marker="s"),
    "learned": dict(label="Learned", color=BLUE, ls="-", marker="^"),
    "oldband": dict(label="Forced band", color=VIOLET, ls="-.", marker="v"),
    "oracle":  dict(label="Exact correction", color=GREEN, ls=":", marker="D"),
    "os":      dict(label="Orr--Sommerfeld", color=GREY, ls="-", marker="x"),
    "ensemble": dict(label="5-seed ensemble", color=MAGENTA, ls="-", marker="P"),
    "mxtw":    dict(label=r"Learned $\Delta M_x{+}\Delta T_w$", color=RED, ls="-.", marker="<"),
    "cand":    dict(label=CAND["label"], color=AQUA, ls=(0, (3, 1, 1, 1, 1, 1)), marker="d"),
}

def apply(fontsize=9):
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}\usepackage{amsmath}",
        "font.family": "serif", "font.size": fontsize, "axes.labelsize": fontsize, "axes.titlesize": fontsize,
        "legend.fontsize": fontsize - 1, "xtick.labelsize": fontsize - 1, "ytick.labelsize": fontsize - 1,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1.1, "lines.markersize": 3.5, "legend.frameon": False, "legend.handlelength": 1.8,
        "axes.grid": False, "figure.dpi": 100, "savefig.dpi": 300, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def legend_east(ax, **kw):
    """Legend outside the axes on the east side."""
    return ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0, **kw)


def panel(ax, s, x=-0.02, y=1.02):
    """Panel label (a), (b), ... at the northwest corner, above the axes."""
    ax.text(x, y, rf"({s})", transform=ax.transAxes, ha="right", va="bottom")


def save(fig, name):
    """docs/paper-writing/figures/<name>.pdf and .png (<name>_stepb with --stepb)."""
    name += CAND["suffix"]
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", FIGDIR / f"{name}.pdf")

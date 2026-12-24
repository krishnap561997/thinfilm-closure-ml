"""Figure 10: one-factor ablation about the final model (dM_x + dT_w + linear q_xx, 2x64, full-band OS penalty), 22-case split.
(a) Held-out NRMSE of S (mean over the 7 held-out cases); (b) spatial growth rate against Orr-Sommerfeld: maximum
error over the band / peak growth (lin_err_ki, median over the 7 cases). Open marker: scored on its own, narrower forced band,
so not comparable with the other rows. Marker: mean over seeds 0-2; bar: range over seeds; grey ticks in (a): per-case seed mean.
All rows share the target dM_x + dT_w. The neighbourhood row has no q_xx term (compare with "No q_xx").
Runs: run_sweep.sh SWEEP=finalabl; from runs/<run>/metrics.json. The version about the lumped base is in the git history (359915e).
module load texlive/2023; python scripts/paper/fig10_ablation.py
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, panel, W1, SC, BLUE, GREY, MXTW, FINAL
import matplotlib.pyplot as plt  # noqa: E402

ROWS = [  # label, run pattern, group
    ("Final model", FINAL, 0),
    (r"No $q_{xx}$", MXTW, 1),
    (r"$q_{xx}$ in the network", "ablF_in_qxxnet_seed{}", 1),
    (r"Neighbourhood, no $q_{xx}$", "ablF_in_both_seed{}", 1),
    (r"No $h_{xx}$", "ablF_in_no_hxx_seed{}", 1),
    (r"Only $h$, $h_x$ (+ linear $q_{xx}$)", "ablF_in_h_hx_seed{}", 1),
    (r"$1\times16$", "ablF_arch_1x16_seed{}", 2),
    (r"$2\times32$", "ablF_arch_2x32_seed{}", 2),
    (r"$3\times128$", "ablF_arch_3x128_seed{}", 2),
    ("OS penalty, forced band", "ablF_con_forced_seed{}", 3),
    ("No OS penalty", "ablF_con_flat_seed{}", 3),
    ("No constraints", "ablF_con_none_seed{}", 3),
]


def load(run, key, seeds=(0, 1, 2)):
    return np.array([[v[key] for v in json.load(open(SC / "runs" / run.format(s) / "metrics.json"))["eval"].values()]
                     for s in seeds], float)   # (seeds, cases)


def main():
    apply()
    fig, axs = plt.subplots(1, 2, figsize=(W1, 3.4), sharey=True, constrained_layout=True)
    y = np.arange(len(ROWS))[::-1].astype(float)
    for yy, (lab, run, g) in zip(y, ROWS):
        A = load(run, "nrmse"); K = load(run, "lin_err_ki")
        c = BLUE if g == 0 else "k"
        axs[0].plot(A.mean(0), [yy] * A.shape[1], "|", color=GREY, ms=5, alpha=0.8)
        for ax, m in ((axs[0], A.mean(1)), (axs[1], np.nanmedian(K, 1))):
            ax.plot([m.min(), m.max()], [yy] * 2, color=c, lw=1.2); ax.plot(m.mean(), yy, "o", color=c, ms=4.5, mfc="w" if ax is axs[1] and "forced" in run else c)
            if g == 0: ax.axvline(m.mean(), color=BLUE, lw=0.5, ls=":")
        k = np.nanmedian(K, 1)
        print(f"{run[:-7]:32s} nrmse {A.mean():.3f} [{A.mean(1).min():.3f}, {A.mean(1).max():.3f}]  growth {k.mean():.3f} [{k.min():.3f}, {k.max():.3f}]")
    for ax in axs:
        for i in range(1, len(ROWS)):
            if ROWS[i][2] != ROWS[i - 1][2]: ax.axhline(y[i] + 0.5, color="0.85", lw=0.6)
        ax.tick_params(axis="y", which="both", right=False)
    axs[0].set_yticks(y); axs[0].set_yticklabels([r[0] for r in ROWS], fontsize=7)
    axs[0].set_xlim(left=0); axs[0].set_xlabel(r"Held-out NRMSE of $S$")
    axs[1].set_xscale("log"); axs[1].set_xlabel("Max.\\ error of growth rate / peak")
    panel(axs[0], "a"); panel(axs[1], "b")
    save(fig, "fig10_ablation")


if __name__ == "__main__":
    main()

"""Figure 14: broadband held-out snapshots h(x, t = 2000) for three cases, DNS, Lavalle and the final model (seed 0).

Each case: four stacked strips (DNS, Lavalle, learned, learned dM_x + dT_w target seed 0) on the ROM grid; the noise realisations differ, so the waves
are not expected to line up, only their size, spacing and shape.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from style import apply, save, MODEL, W1, panel, WITH_LINQ
from bb_common import BB, rundir, short

CASES = ["Re020_Ca0_010_theta45", "Re080_Ca0_010_theta90", "Re120_Ca0_010_theta45"]
T = 2000.0


def last(name, case):
    if name == "dns":
        xr = BB.load_rom(rundir("lavalle", case), T - 1)[1]
        t, H = BB.load_dns(case, T - 1, xr); return xr, H[-1]
    t, x, H = BB.load_rom(rundir(name, case), T - 1); return x, np.asarray(H[-1])


def main():
    apply()
    NAMES = ["dns", "lavalle", "learned", "mxtw"] + (["linqxx"] if WITH_LINQ else [])
    fig = plt.figure(figsize=(W1, 7.6 if len(NAMES) == 4 else 8.6))
    outer = fig.add_gridspec(3, 1, hspace=0.42)
    for i, case in enumerate(CASES):
        g = outer[i].subgridspec(len(NAMES), 1, hspace=0.08)
        ymax = 0
        axs = []
        for j, name in enumerate(NAMES):
            ax = fig.add_subplot(g[j]); axs.append(ax)
            x, h = last(name, case); ymax = max(ymax, h.max())
            ax.plot(x, h, color=MODEL[name]["color"], lw=0.7)
            ax.set_xlim(0, 800)
            ax.text(0.01, 0.9, MODEL[name]["label"], transform=ax.transAxes, ha="left", va="top", fontsize=7,
                    color=MODEL[name]["color"])
            if j < len(NAMES) - 1: ax.set_xticklabels([])
            ax.set_ylabel(r"$h$", labelpad=2)
        for ax in axs: ax.set_ylim(0, 1.12 * ymax); ax.set_yticks([0, 1, 2])
        axs[0].set_title(short(case), fontsize=8, pad=3)
        panel(axs[0], "abc"[i])
        if i == 2: axs[-1].set_xlabel(r"$x$")
    save(fig, "fig14_broadband_snapshots")


if __name__ == "__main__":
    main()

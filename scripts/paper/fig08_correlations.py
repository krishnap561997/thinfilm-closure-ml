"""Figure 8: space-time structure of the closure. (a-d) R(xi, tau) of h, S, Delta M_x, Delta T_w for the dense run
Re 120 Ca 0.01 beta 45 deg (profiles every 0.01 over 10 time units), with the ridge xi = c tau (c from h) dashed;
(e) history gain R^2_D - R^2_B and (f) neighbour gain R^2_B - R^2_A of the memory test against tau, for S,
Delta M_x and Delta T_w (bursts: tau <= 0.5; dense runs: tau 0.5-2). Data: scripts/burst/closure_xt.py stats and
fit/memory.csv (autocorrelations are sign-independent, so the code's S = -S_paper does not matter).
module load texlive/2023; python scripts/paper/fig08_correlations.py
"""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, W1, SC, panel, legend_east, BLUE, ORANGE, GREEN
import matplotlib.pyplot as plt  # noqa: E402

XT = SC / "closure_xt"
KEY = "dense__Re120_Ca0_010_theta45"
FIELDS = [("h", r"$h$"), ("S", r"$S$"), ("Mx", r"$\Delta M_x$"), ("Tw", r"$\Delta T_w$")]
TG = [("S", r"$S$", "k", "o"), ("Mx", r"$\Delta M_x$", BLUE, "s"), ("Tw", r"$\Delta T_w$", ORANGE, "^")]


def main():
    apply()
    z = dict(np.load(XT / "stats" / f"{KEY}.npz"))
    fig = plt.figure(figsize=(W1, 4.3))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.07], height_ratios=[1, 0.9], hspace=0.55, wspace=0.12)
    for i, (k, lab) in enumerate(FIELDS):
        a = fig.add_subplot(gs[0, i])
        im = a.pcolormesh(z["xi"], z["tau"], z[f"R_{k}__{k}"], cmap="RdBu_r", vmin=-1, vmax=1, shading="auto", rasterized=True)
        a.plot(z["c_h"] * z["tau"], z["tau"], "k--", lw=0.7)
        a.set_xlim(-8, 8); a.set_title(f"({'abcd'[i]}) " + lab, fontsize=8, loc="left"); a.set_xlabel(r"$\xi$")
        if i == 0: a.set_ylabel(r"$\tau$")
        else: a.tick_params(labelleft=False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 4])); cb.set_label(r"$R(\xi,\tau)$")
    rows = list(csv.DictReader(open(XT / "fit/memory.csv")))
    gb = gs[1, :].subgridspec(1, 3, width_ratios=[1, 1, 0.42], wspace=0.7)
    for j, (col, ylab, s) in enumerate((("gain_hist", r"History gain $R^2_D-R^2_B$", "e"), ("gain_nbr", r"Neighbour gain $R^2_B-R^2_A$", "f"))):
        a = fig.add_subplot(gb[0, j])
        for k, lab, c, mk in TG:
            for data, mf in (("burst", c), ("dense", "none")):
                rr = [r for r in rows if r["target"] == k and r["data"] == data]
                t = np.array([float(r["tau"]) for r in rr]); g = np.array([float(r[col]) for r in rr]); o = np.argsort(t)
                a.plot(t[o], g[o], "-", marker=mk, color=c, mfc=mf, ms=3.5, lw=0.8,
                       label=(lab if data == "burst" else None))
        a.axhline(0, color="0.6", lw=0.5); a.set_xscale("log"); a.set_xlabel(r"$\tau$"); a.set_ylabel(ylab)
        panel(a, s)
        if j == 1:
            from matplotlib.lines import Line2D
            hs, ls_ = a.get_legend_handles_labels()
            hs += [Line2D([], [], color="k", marker="o", ls=""), Line2D([], [], color="k", marker="o", mfc="none", ls="")]
            ls_ += ["Bursts", "Dense runs"]
            legend_east(a, handles=hs, labels=ls_, fontsize=7)
    g = [float(r["gain_hist"]) for r in rows if r["target"] in ("S", "Mx", "Tw")]
    print(f"history gain over S, Mx, Tw: {min(g):+.4f} .. {max(g):+.4f}")
    save(fig, "fig08_correlations")


if __name__ == "__main__":
    main()

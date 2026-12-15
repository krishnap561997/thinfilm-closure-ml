"""Figure 2: temporal growth rate and phase speed against k, Lavalle (2015) and Orr-Sommerfeld, at Re 20, 120, 200
(Ca 0.01, beta 45 deg). Inset: Lavalle/OS maximum temporal growth rate against delta_lin over the 85 OS case-table
points.  module load texlive/2023; python scripts/paper/fig02_dispersion.py
"""
import csv, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, MODEL, W1, STORE, ROOT, panel, BLUE, ORANGE, GREEN
sys.path.insert(0, str(ROOT / "analysis/orr_sommerfeld"))
import os_solver as osv  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

CASES = [(20, 0.01, 45), (120, 0.01, 45), (200, 0.01, 45)]
COL = [GREEN, BLUE, ORANGE]


def curves(Re, Ca, beta, n=60):
    cotb = 1 / math.tan(math.radians(beta))
    row = [r for r in TABLE if float(r["Re"]) == Re and float(r["Ca"]) == Ca and float(r["beta_deg"]) == beta][0]
    kc = max(float(row["os_k_c"]), float(row["lav_k_c"]))
    k = np.linspace(0.01 * kc, 1.15 * kc, n)
    cos, clav, guess = [], [], None
    for kk in k:
        c = osv.temporal(kk, Re, Ca, cotb, c_guess=guess); guess = c; cos.append(c)
        clav.append(osv.lavalle_temporal(kk, Re, Ca, cotb))
    return k, np.array(cos), np.array(clav), float(row["delta_lin"])


TABLE = list(csv.DictReader(open(STORE / "analysis/orr_sommerfeld/case_table.csv")))


def main():
    apply()
    fig, ax = plt.subplots(1, 2, figsize=(W1, 2.3), constrained_layout=True)
    for (Re, Ca, b), col in zip(CASES, COL):
        k, co, cl, dl = curves(Re, Ca, b)
        lab = rf"$\mathrm{{Re}}={Re}$ ($\delta={dl:.1f}$)"
        ax[0].plot(k, k * co.imag, color=col, ls="-", label=lab)
        ax[0].plot(k, k * cl.imag, color=col, ls="--")
        ax[1].plot(k, co.real, color=col, ls="-")
        ax[1].plot(k, cl.real, color=col, ls="--")
    ax[0].axhline(0, color="0.6", lw=0.5)
    ax[0].set_xlabel(r"$k$"); ax[0].set_ylabel(r"$\omega_i = k\,c_i$")
    ax[1].set_xlabel(r"$k$"); ax[1].set_ylabel(r"$c_r$")
    ax[0].set_ylim(-0.002, 0.075); ax[1].set_ylim(top=3.4)
    from matplotlib.lines import Line2D
    hs, ls_ = ax[0].get_legend_handles_labels()
    hs += [Line2D([], [], color="k", ls="-"), Line2D([], [], color="k", ls="--")]
    ls_ += ["Orr--Sommerfeld", "Lavalle"]
    ax[1].legend(hs, ls_, loc="upper right", fontsize=7)
    panel(ax[0], "a"); panel(ax[1], "b")
    # inset: Lavalle / OS maximum growth over the 85 points
    rows = [r for r in TABLE if r["os_growth_max"] and r["lav_growth_max"]]
    dl = np.array([float(r["delta_lin"]) for r in rows])
    ratio = np.array([float(r["lav_growth_max"]) / float(r["os_growth_max"]) for r in rows])
    ins = ax[0].inset_axes([0.6, 0.58, 0.37, 0.36])
    ins.semilogx(dl, ratio, "k.", ms=2.5)
    ins.axhline(1, color="0.6", lw=0.5)
    ins.set_xlabel(r"$\delta$", fontsize=7, labelpad=0); ins.set_ylabel(r"$\omega_{i,\max}^{\mathrm{Lav}}/\omega_{i,\max}^{\mathrm{OS}}$", fontsize=6, labelpad=1)
    ins.tick_params(labelsize=6)
    print(f"{len(rows)} points; ratio {ratio.min():.2f}-{ratio.max():.2f}")
    save(fig, "fig02_dispersion")


if __name__ == "__main__":
    main()

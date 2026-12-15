"""Figure 3: DNS validation.
(a-c) Liu & Gollub (1994) saturated wave profiles at 1.5, 3 and 4.5 Hz (Re 19.33, beta 6.4 deg) against the present
DNS (their figs 3a, 6 and 7a; fig 6 lies beyond our domain, so our saturated waves at 75-100 cm are shifted onto
its window); (d, e) Denner et al. (2018) case C3: h and u_s near x = 0.256 m, experiment, Denner's DNS, Dhopeshwar
et al. (2025) and the present DNS; (f) mesh study: crest-aligned h, median over waves, levels 13, 14, 15.
Curves from the npz dumps of liu_gollub_compare.py, denner_compare.py and mesh_study/compare_levels.py
(job scripts/paper/jobs/dumps_validation.sh).  module load texlive/2023; python scripts/paper/fig03_validation.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, W1, DATA, panel, BLUE, ORANGE, GREY, MODEL
import matplotlib.pyplot as plt  # noqa: E402

V = DATA / "BasC/DNS/validation"


def main():
    apply()
    fig, ax = plt.subplots(2, 3, figsize=(W1, 3.9), constrained_layout=True)
    z = np.load(V / "liu_gollub/comparison/liu_gollub_profiles.npz")
    for a, fg, s in zip(ax[0], ("fig3a", "fig6", "fig7a"), "abc"):
        xe, he = z[fg + "_xe"], z[fg + "_he"]
        a.plot(xe, he, color="k", lw=1.0, label="Liu \\& Gollub (1994)")
        a.plot(z[fg + "_xs"], z[fg + "_h"], color=BLUE, lw=0.9, ls="--", label="Present DNS")
        a.set_xlim(xe.min(), xe.min() + 25 if fg == "fig3a" else xe.min() + 15)
        a.set_xlabel(r"$x$ (cm)"); a.set_title(rf"$f={float(z[fg + '_f']):g}$\,Hz", fontsize=8)
        panel(a, s)
    ax[0, 0].set_ylabel(r"$h/h_N$")
    ax[0, 0].legend(loc="upper left", fontsize=6.5)
    for a in ax[0]:
        a.set_ylim(0.6, 1.55)
    d = np.load(V / "denner2018/comparison/denner_C3_C6_profiles.npz")
    for a, q, lab, s in ((ax[1, 0], "h", r"$h/h_N$", "d"), (ax[1, 1], "us", r"$u_s/u_N$", "e")):
        k = f"C3_{q}"
        a.plot(d[k + "_exp_x"], d[k + "_exp"], "D", ms=2.5, mfc="none", color="k", label="Experiment")
        a.plot(d[k + "_dnsD_x"], d[k + "_dnsD"], color=GREY, lw=1.6, label="Denner et al. (2018)")
        if k + "_dh_x" in d.files:
            a.plot(d[k + "_dh_x"], d[k + "_dh"], color=ORANGE, lw=0.9, ls="-.", label="Dhopeshwar et al. (2025)")
        a.plot(d[k + "_ours_x"], d[k + "_ours"], color=BLUE, lw=0.9, ls="--", label="Present DNS")
        a.set_xlabel(r"$x$ (m)"); a.set_ylabel(lab); a.set_title("Denner C3", fontsize=8); a.set_xlim(0.2, 0.3)
        panel(a, s)
    ax[1, 0].set_ylim(0.4, 3.0)
    ax[1, 0].legend(loc="upper left", fontsize=6, handlelength=1.6)
    m = np.load(DATA / "BasC/DNS/param_space/ClosureData/mesh_study/levels_13_14_15/crest_aligned_levels.npz")
    a = ax[1, 2]
    for lv, col, ls in (("L13", ORANGE, ":"), ("L14", BLUE, "--"), ("L15", "k", "-")):
        a.plot(m["xi"], m[f"{lv}_h"], color=col, ls=ls, lw=0.9, label=f"Level {lv[1:]}")
    a.set_xlim(-40, 20); a.set_xlabel(r"$\xi=x-x_{\mathrm{crest}}$"); a.set_ylabel(r"$h$"); a.set_title("Mesh study", fontsize=8)
    a.set_ylim(0.4, 2.45); a.legend(loc="upper left", fontsize=6.5)
    panel(a, "f")
    save(fig, "fig03_validation")


if __name__ == "__main__":
    main()

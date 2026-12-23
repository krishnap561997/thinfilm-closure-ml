"""Figure 16: where the error sits on a wave.

(a) A priori, dense DNS run Re 120, Ca 0.01, beta 45 (closure_xt stats): crest-conditioned mean h and the closure S
    (paper sign, S = -S_code) for the three crest terciles, and the residual e_S of the local regression
    S ~ f(h, q, h_x, q_x, h_xx; Re, Ca, beta) (out-of-fold, closure_xt.py fit (a)), i.e. the part no local closure
    of these inputs captures.
(b) A posteriori, broadband held-out: crest-aligned mean profile of the top-tercile main crests, DNS, Lavalle,
    final model seed 0, dM_x + dT_w and lumped seed 1, for three cases (different noise realisations, so shapes are compared on average).
"""
import numpy as np
import matplotlib.pyplot as plt
from style import apply, save, MODEL, W1, panel, legend_east, SC, FKEY, MSEED, CAND
from bb_common import stats, short

XT = SC / "closure_xt/stats/dense__Re120_Ca0_010_theta45.npz"
CASES = ["Re020_Ca0_010_theta45", "Re080_Ca0_010_theta90", "Re120_Ca0_010_theta45"]
TC = ["#9ec5ef", "#5a9be0", "#1f5fa8"]


def main():
    apply(); z = np.load(XT)
    n = z["crest_h"].shape[1]; xi = (np.arange(n) - n // 2) * float(z["xi"][1] - z["xi"][0])
    fig = plt.figure(figsize=(W1, 4.6))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.6, height_ratios=[1, 1])
    a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[0, 1]); a3 = fig.add_subplot(gs[0, 2])
    names = ["lower", "middle", "upper"]
    for i in range(3):
        a1.plot(xi, z["crest_h"][i], color=TC[i], label=f"{names[i]} tercile")
        a2.plot(xi, -z["crest_S"][i], color=TC[i])
        a3.plot(xi, -z["crest_eS"][i], color=TC[i])
    a1.set_ylabel(r"$\langle h\rangle$"); a2.set_ylabel(r"$\langle S\rangle$"); a3.set_ylabel(r"$\langle e_S\rangle$")
    ylim = max(abs(np.r_[-z["crest_S"].ravel()]).max(), 1e-3) * 1.1
    a2.set_ylim(-ylim, ylim); a3.set_ylim(-ylim, ylim)
    for a, s in zip((a1, a2, a3), ("a", "b", "c")):
        a.set_xlabel(r"$x - x_{\mathrm{crest}}$"); a.set_xlim(xi[0], xi[-1]); panel(a, s)
        if a is not a1: a.axhline(0, color="0.7", lw=0.5)
    legend_east(a3, handles=a1.get_lines(), title=r"crest height")
    R = stats()
    for j, case in enumerate(CASES):
        b = fig.add_subplot(gs[1, j])
        for src, m in (("dns", "dns"), ("lavalle", "lavalle"), (f"{FKEY}0", "learned"), (f"mxtw{MSEED}", "mxtw"), (f"{CAND['key']}{CAND['shown']}", "cand")):
            v = R[(case, src)]
            b.plot(v["xi"], v["shape"], color=MODEL[m]["color"], ls=MODEL[m]["ls"], label=MODEL[m]["label"])
        b.set_xlim(-25, 25); b.set_xlabel(r"$x - x_{\mathrm{crest}}$")
        if j == 0: b.set_ylabel(r"$\langle h\rangle_{\mathrm{top}}$")
        b.set_title(short(case).replace(", $\\mathit{Ca}", "\n$\\mathit{Ca}"), fontsize=7, pad=2)
        panel(b, "def"[j], y=1.18)
        if j == 2: legend_east(b)
    save(fig, "fig16_wave_shape")


if __name__ == "__main__":
    main()

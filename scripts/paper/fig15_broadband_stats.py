"""Figure 15: broadband held-out statistics.

(a) PDF distance of h to the DNS per case (Wasserstein-1 / std h_DNS): Lavalle, final model seed 0, the range over
    seeds 0-4, the 5-seed ensemble when available; grey bar = realisation spread (min-max over five noise
    realisations of the forced-band learned model, broadband_noise_floor.csv), the distance two ROM realisations of
    the same model can differ by.
(b-e) Chang et al. (1996)-style downstream evolution for Re 120, beta 45: mean main-crest height, substrate
    thickness, crest spacing and pulse speed in bins of 60 h_N, DNS, Lavalle, seed 0.
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from style import apply, save, MODEL, W1, panel, legend_east, GREY, WITH_LINQ, CAND
from bb_common import BB, stats, tick
import broadband_stats as BS

CASE_B = "Re120_Ca0_010_theta45"
NF = BB.OUT + "/broadband_noise_floor.csv"


def main():
    apply(); R = stats(); C = BB.CASES; xc = np.arange(len(C))
    nf = pd.read_csv(NF)
    fig = plt.figure(figsize=(W1, 5.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.45], hspace=0.42)
    ax = fig.add_subplot(gs[0])
    for i, c in enumerate(C):
        v = nf[(nf.case == c) & nf.closure.str.startswith("mlp_lumped_s0.5_L10_ext22_seed0_sg2")].pdf_dist
        ax.fill_between([i - 0.3, i + 0.3], v.min(), v.max(), color=GREY, alpha=0.25, lw=0,
                        label="Realisation spread" if i == 0 else None)
        s = [R[(c, f"seed{k}")]["pdf_dist"] for k in range(5) if (c, f"seed{k}") in R]
        ax.plot([i + 0.08] * 2, [min(s), max(s)], color=MODEL["learned"]["color"], lw=2.5, alpha=0.35,
                solid_capstyle="butt", label="Seeds 0--4" if i == 0 else None)
    ax.plot(xc - 0.08, [R[(c, "lavalle")]["pdf_dist"] for c in C], ls="none", **{k: MODEL["lavalle"][k] for k in ("color", "marker", "label")})
    ax.plot(xc + 0.08, [R[(c, "seed0")]["pdf_dist"] for c in C], ls="none", color=MODEL["learned"]["color"],
            marker=MODEL["learned"]["marker"], label="Learned (seed 0)")
    if all((c, "mxtw0") in R for c in C):
        ax.plot(xc + 0.32, [R[(c, "mxtw0")]["pdf_dist"] for c in C], ls="none", color=MODEL["mxtw"]["color"],
                marker=MODEL["mxtw"]["marker"], label=MODEL["mxtw"]["label"] + " (seed 0)")
    if WITH_LINQ:   # linqxx: seed 0 marker and range over seeds 0-4
        for i, c in enumerate(C):
            s = [R[(c, f"{CAND['key']}{k}")]["pdf_dist"] for k in CAND["seeds"] if (c, f"{CAND['key']}{k}") in R]
            ax.plot([i + 0.44] * 2, [min(s), max(s)], color=MODEL["linqxx"]["color"], lw=2.5, alpha=0.35,
                    solid_capstyle="butt", label=f"{CAND['label']}, seeds 0--{len(CAND['seeds']) - 1}" if i == 0 else None)
        ax.plot(xc + 0.44, [R[(c, f"{CAND['key']}{CAND['shown']}")]["pdf_dist"] for c in C], ls="none", color=MODEL["linqxx"]["color"],
                marker=MODEL["linqxx"]["marker"], label=f"{CAND['label']} (seed {CAND['shown']})")
    if all((c, "ensemble") in R for c in C):
        ax.plot(xc + 0.2, [R[(c, "ensemble")]["pdf_dist"] for c in C], ls="none",
                **{k: MODEL["ensemble"][k] for k in ("color", "marker", "label")})
    ax.set_xticks(xc); ax.set_xticklabels([tick(c) for c in C], fontsize=7)
    ax.set_xlim(-0.5, len(C) - 0.5); ax.set_ylim(0, None)
    ax.set_ylabel(r"$d_{\mathrm{PDF}}(h)$"); legend_east(ax); panel(ax, "a")

    g = gs[1].subgridspec(2, 2, hspace=0.35, wspace=0.35)
    xb = 0.5 * (BS.BINS[1:] + BS.BINS[:-1])
    lab = {"crest": r"$\langle h_{\max}\rangle$", "substrate": r"$\langle h_{\min}\rangle$",
           "spacing": r"$\langle \lambda\rangle$", "speed": r"$c_{\mathrm{p}}$"}
    for n, key in enumerate(["crest", "substrate", "spacing", "speed"]):
        b = fig.add_subplot(g[n // 2, n % 2])
        for src, m in (("dns", "dns"), ("lavalle", "lavalle"), ("seed0", "learned"), ("mxtw0", "mxtw")) + (((f"{CAND['key']}{CAND['shown']}", "linqxx"),) if WITH_LINQ else ()):
            b.plot(xb, R[(CASE_B, src)]["binned"][key], color=MODEL[m]["color"], ls=MODEL[m]["ls"],
                   marker=MODEL[m]["marker"], ms=2.5, label=MODEL[m]["label"])
        b.set_ylabel(lab[key]); b.set_xlim(0, 800)
        if n < 2: b.set_xticklabels([])
        else: b.set_xlabel(r"$x$")
        panel(b, "bcde"[n])
        if n == 1: legend_east(b)
    save(fig, "fig15_broadband_stats")


if __name__ == "__main__":
    main()

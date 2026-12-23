"""Figure 11: linear growth in the ROM. (a-c) comb-inlet ROM at Re 20, 120, 200 (Ca 0.01, beta 45 deg): spatial growth
-k_i against omega/omega_c for Lavalle, the flat-exact MLP without OS penalty (lambda_lin = 0), the forced-band model
(both lumped target), the lumped and dM_x + dT_w models (seed 1) and the final model (seed 0), against OS (line) and the comb DNS (circles); shaded: forced band
(0.05 omega_c to min(2 omega_max, 0.95 omega_c)) and full band (to 0.95 omega_c). The former panel (d), periodic-box
growth / DNS, was removed 22 Dec: that fit runs from 2|h_n| ~ 0.06 to 0.25, so it measures early nonlinear growth, not
linear growth (scripts/paper/periodic_growth_check.py).
module load texlive/2023; python scripts/paper/fig11_linear.py
"""
import csv, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, W1, SC, STORE, ROOT, FINAL, OLDBAND, panel, legend_east, MODEL, BLUE, ORANGE, VIOLET, GREY, RED, MXTW, MSEED, CAND
sys.path.insert(0, str(ROOT / "scripts/structured-closure"))
sys.path.insert(0, str(ROOT / "analysis/orr_sommerfeld/b6_rom")); sys.path.insert(0, str(ROOT / "analysis/orr_sommerfeld"))
from comb_growth_fig import modes  # noqa: E402
from fig05_os_dns import os_kc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

CASES = [("Re020_Ca0_010_theta45", 20), ("Re120_Ca0_010_theta45", 120), ("Re200_Ca0_010_theta45", 200)]
TAB = {r["case"]: r for r in csv.DictReader(open(STORE / "analysis/orr_sommerfeld/case_table.csv"))}
L0 = "mlp_lumped_s0.5_L0_seed0"


def comb_runs(case):
    return [("Lavalle", STORE / "analysis/orr_sommerfeld/b6_rom" / case / "lavalle", ORANGE, "s"),
            (r"Lumped, $\lambda_{\mathrm{lin}}=0$", SC / "rom" / L0 / f"comb_{case}", GREY, "v"),
            ("Lumped, forced band", SC / "rom" / OLDBAND.format(0) / f"comb_{case}", VIOLET, "D"),
            (CAND["label"], SC / "rom" / CAND["run"].format(CAND["shown"]) / f"comb_{case}", MODEL["cand"]["color"], "d"),
            (MODEL["mxtw"]["label"], SC / "rom" / MXTW.format(MSEED) / f"comb_{case}", MODEL["mxtw"]["color"], MODEL["mxtw"]["marker"]),
            ("Learned", SC / "rom" / FINAL.format(0) / f"comb_{case}", BLUE, "^")]


def main():
    apply()
    fig = plt.figure(figsize=(W1, 2.1))
    gs = fig.add_gridspec(1, 3, wspace=0.42)
    for j, (case, Re) in enumerate(CASES):
        a = fig.add_subplot(gs[0, j]); r = TAB[case]
        wc, wm = float(r["os_omega_c"]), float(r["os_omega_max"])
        a.axvspan(0.05, 0.95, color="0.93", lw=0); a.axvspan(0.05, min(2 * wm, 0.95 * wc) / wc, color="0.85", lw=0)
        C = [{k: float(v) for k, v in rr.items()} for rr in csv.DictReader(open(STORE / f"analysis/orr_sommerfeld/comb_dns/comb_modes_{case}.csv"))]
        w = np.array([c["omega"] for c in C]) / wc; rel = np.array([c["reliable"] for c in C]) > 0; o = np.argsort(w)
        a.plot(w[o], np.array([c["os_mki"] for c in C])[o], color=GREY, lw=1.4, label="Orr--Sommerfeld")
        a.plot(w[rel], np.array([c["dns_mki"] for c in C])[rel], "o", mfc="none", color="k", ms=3.2, label="DNS")
        for lab, d, col, mk in comb_runs(case):
            M = modes(str(d))
            if M is None: print(case, lab, "no modes"); continue
            a.plot(M[:, 0] / wc, M[:, 1], mk, color=col, ms=2.6, label=lab)
        a.set_xlim(0, 1); a.set_ylim(bottom=0); a.set_xlabel(r"$\omega/\omega_c$")
        a.set_title(rf"$\mathrm{{Re}}={Re}$", fontsize=8)
        if j == 0: a.set_ylabel(r"$-k_i$")
        panel(a, "abc"[j])
        if j == 2: legend_east(a, fontsize=6.5)
    save(fig, "fig11_linear")


if __name__ == "__main__":
    main()

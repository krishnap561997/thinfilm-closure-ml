"""Figure 12 (split in two).
fig12a_periodic_profiles: 4x2 grid, one row per single-wave box (two validation, two test), saturated crest-aligned,
time-averaged profiles of h (left) and q (right) over one box: DNS, Lavalle, the final model (seed 0), dM_x + dT_w and lumped (seed 1).
fig12b_periodic_growth_crest: (a) linear growth rate and (b) mean crest height, ROM against DNS, all single-wave boxes
(filled: validation, open: test). Profiles and statistics from scripts/periodic/periodic_compare.py (stats(); last 20 %
of each run).
module load texlive/2023; python scripts/paper/fig12_periodic.py
"""
import csv, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, W1, SC, ROOT, FINAL, MXTW, MODEL, panel, legend_east, ORANGE, BLUE, MSEED, CAND
sys.path.insert(0, str(ROOT / "scripts/periodic"))
import periodic_compare as PC  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

BOXES = [("Re120_Ca0_010_theta45_k0p280_n1", "$\\mathrm{Re}=120$, $\\mathrm{Ca}=0.01$, $\\beta=45^\\circ$, $k=0.28$, val."),
         ("Re040_Ca0_040_theta45_k0p357_n1", "$\\mathrm{Re}=40$, $\\mathrm{Ca}=0.04$, $\\beta=45^\\circ$, $k=0.36$, val."),
         ("Re200_Ca0_010_theta6_4_k0p298_n1", "$\\mathrm{Re}=200$, $\\mathrm{Ca}=0.01$, $\\beta=6.4^\\circ$, $k=0.30$, test"),
         ("Re250_Ca0_010_theta45_k0p328_n1", "$\\mathrm{Re}=250$, $\\mathrm{Ca}=0.01$, $\\beta=45^\\circ$, $k=0.33$, test")]
FIN = FINAL.format(0) + "_sg2"
MXT = MXTW.format(MSEED) + "_sg2"   # ΔM_x + ΔT_w target, rows in rom/periodic/compare_mxtw_seed1.csv
CND = CAND["run"].format(CAND["shown"]) + "_sg2"   # lumped target seed 1 (compare.csv); --stepb: compare_stepb.csv


def profiles(xs):
    fig = plt.figure(figsize=(W1, 6.4))
    gs = fig.add_gridspec(4, 2, hspace=0.42, wspace=0.22, left=0.08, right=0.83, top=0.95, bottom=0.07)
    for j, (case, title) in enumerate(BOXES):
        t, h, q, lx, n = PC.load_dns(case); D = PC.stats(case, t, h, q, lx, n)
        R = {cl: PC.stats(case, *PC.load_rom(os.path.join(PC.OUT, cl, case)), lx, n) for cl in ("lavalle", FIN, MXT, CND)}
        for i, key in enumerate(("hprof", "qprof")):
            a = fig.add_subplot(gs[j, i])
            a.plot(xs, D[key], color="k", lw=1.1, label="DNS")
            a.plot(xs, R["lavalle"][key], color=ORANGE, ls="--", lw=0.9, label="Lavalle")
            a.plot(xs, R[FIN][key], color=BLUE, lw=0.9, label="Learned")
            a.plot(xs, R[MXT][key], color=MODEL["mxtw"]["color"], ls=MODEL["mxtw"]["ls"], lw=0.9, label=MODEL["mxtw"]["label"])
            a.plot(xs, R[CND][key], color=MODEL["cand"]["color"], ls=MODEL["cand"]["ls"], lw=0.9, label=MODEL["cand"]["label"])
            a.set_xlim(0, 1)
            a.set_ylabel(r"$h$" if i == 0 else r"$q$")
            if i == 0:
                panel(a, "abcd"[j])
                a.text(0.0, 1.04, title, transform=a.transAxes, ha="left", va="bottom", fontsize=7)
            if j < 3: a.tick_params(labelbottom=False)
            else: a.set_xlabel(r"$x/L_{\mathrm{box}}$")
            if j == 0 and i == 1: legend_east(a, fontsize=7)
    save(fig, "fig12a_periodic_profiles")


def scatter():
    fig = plt.figure(figsize=(W1, 2.45))
    gb = fig.add_gridspec(1, 2, wspace=0.38, left=0.1, right=0.97, top=0.9, bottom=0.18)
    rows = [r for s in dict.fromkeys(("", "_mxtw_seed1", "_linqxx", CAND["suffix"])) for r in csv.DictReader(open(SC / f"rom/periodic/compare{s}.csv"))]
    for k, (col, dcol, lab, s) in enumerate((("growth", "growth_dns", r"$\omega_i$", "a"), ("hmax", "hmax_dns", r"$\overline{h}_{\max}$", "b"))):
        a = fig.add_subplot(gb[0, k])
        allv = []
        for cl, c, mk, lb in (("lavalle", ORANGE, "s", "Lavalle"), (FIN, BLUE, "^", "Learned"), (MXT, MODEL["mxtw"]["color"], MODEL["mxtw"]["marker"], MODEL["mxtw"]["label"]), (CND, MODEL["cand"]["color"], MODEL["cand"]["marker"], CAND["label"])):
            for st, mf in (("validation", c), ("test", "none")):
                rr = [r for r in rows if r["closure"] == cl and r["set"] == st and r["case"].endswith("_n1")]
                xv = [float(r[dcol]) for r in rr]; yv = [float(r[col]) for r in rr]; allv += xv + yv
                a.plot(xv, yv, mk, color=c, mfc=mf, ms=3.6, label=f"{lb}, {st}")
        lo, hi = min(allv), max(allv); pad = 0.05 * (hi - lo)
        a.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.6", lw=0.6)
        a.set_xlim(lo - pad, hi + pad); a.set_ylim(lo - pad, hi + pad); a.set_aspect("equal")
        a.set_xlabel(lab + r" (DNS)"); a.set_ylabel(lab + r" (ROM)")
        panel(a, s)
        if k == 0:
            fig.legend(*a.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.53, 0.0), ncol=4, fontsize=6.5)
    save(fig, "fig12b_periodic_growth_crest")


def main():
    apply()
    xs = (np.arange(PC.NP) + 0.5) / PC.NP
    profiles(xs)
    scatter()


if __name__ == "__main__":
    main()

"""Figure 11: linear growth in the ROM. (a-c) comb-inlet ROM at Re 20, 120, 200 (Ca 0.01, beta 45 deg): spatial growth
-k_i against omega/omega_c for Lavalle, the flat-exact MLP without OS penalty (lambda_lin = 0), the forced-band model
and the final (full-band) model, seed 0, against OS (line) and the comb DNS (circles); shaded: forced band
(0.05 omega_c to min(2 omega_max, 0.95 omega_c)) and full band (to 0.95 omega_c). (d) periodic single-wave boxes:
ROM linear growth divided by the DNS growth against k/k_c, Lavalle, flat-exact only, forced band and final (seed 0).
module load texlive/2023; python scripts/paper/fig11_linear.py
"""
import csv, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, W1, SC, STORE, ROOT, FINAL, OLDBAND, panel, legend_east, MODEL, BLUE, ORANGE, VIOLET, GREY, RED, WITH_LINQ, LINQ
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
            (r"Flat-exact, $\lambda_{\mathrm{lin}}=0$", SC / "rom" / L0 / f"comb_{case}", RED, "v"),
            ("Forced band", SC / "rom" / OLDBAND.format(0) / f"comb_{case}", VIOLET, "D"),
            ("Final (full band)", SC / "rom" / FINAL.format(0) / f"comb_{case}", BLUE, "^")] + (
           [(r"$+$ linear $q_{xx}$", SC / "rom" / LINQ.format(0) / f"comb_{case}", MODEL["linqxx"]["color"], "d")] if WITH_LINQ else [])


def main():
    apply()
    fig = plt.figure(figsize=(W1, 4.1))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.5, wspace=0.42)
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
    # (d) periodic
    a = fig.add_subplot(gs[1, :2])
    rows = list(csv.DictReader(open(SC / "rom/periodic/compare.csv")))
    if WITH_LINQ:
        rows += list(csv.DictReader(open(SC / "rom/periodic/compare_linqxx.csv")))
    kc = {k: float(v["os_k_c"]) for k, v in TAB.items()}
    for name, col, mk, lab in (("lavalle", ORANGE, "s", "Lavalle"), ("abl22_con_flat_seed0_sg2", RED, "v", r"Flat-exact, $\lambda_{\mathrm{lin}}=0$"),
                               (OLDBAND.format(0) + "_sg2", VIOLET, "D", "Forced band"), (FINAL.format(0) + "_sg2", BLUE, "^", "Final (full band)")) + (((LINQ.format(0) + "_sg2", MODEL["linqxx"]["color"], "d", r"$+$ linear $q_{xx}$"),) if WITH_LINQ else ()):
        xs, ys = [], []
        for r in rows:
            m = re.match(r"(\S+)_k0p(\d+)_n(\d)", r["case"])
            if r["closure"] != name or m.group(3) != "1": continue
            base = m.group(1)
            if base not in kc: kc[base] = os_kc(base)
            xs.append(float("0." + m.group(2)) / kc[base]); ys.append(float(r["growth"]) / float(r["growth_dns"]))
        a.plot(xs, ys, mk, color=col, ms=3.2, label=lab, mfc=col if name != "lavalle" else "none")
        print(f"{lab:30s} growth/DNS mean |err| {np.mean(np.abs(np.array(ys) - 1)):.3f} (n {len(ys)})")
    a.axhline(1, color="k", lw=0.7, label="DNS")
    a.set_xlim(0, 1); a.set_xlabel(r"$k/k_c$"); a.set_ylabel(r"$\omega_i^{\mathrm{ROM}}/\omega_i^{\mathrm{DNS}}$")
    legend_east(a, fontsize=6.5); panel(a, "d")
    save(fig, "fig11_linear")


if __name__ == "__main__":
    main()

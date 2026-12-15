"""Figure 5: Orr-Sommerfeld against DNS. (a, b) spatial growth rate -k_i and phase speed omega/k_r against omega for
the comb-forced DNS at Re 20, 120, 200 (Ca 0.01, beta 45 deg); (c, d) periodic-box DNS linear growth and phase
speed divided by OS, against k/k_c, for all 26 boxes (validation and test).
module load texlive/2023; python scripts/paper/fig05_os_dns.py
"""
import csv, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, W1, STORE, DATA, panel, BLUE, ORANGE, GREEN
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

CASES = [("Re020_Ca0_010_theta45", 20, GREEN), ("Re120_Ca0_010_theta45", 120, BLUE), ("Re200_Ca0_010_theta45", 200, ORANGE)]


def os_kc(case):
    """OS cut-off wavenumber (temporal growth = 0) for a case not in the 85-point table."""
    import math
    from style import ROOT
    sys.path.insert(0, str(ROOT / "analysis/orr_sommerfeld")); import os_solver as osv
    m = re.match(r"Re(\d+)_Ca(\d)_(\d+)_theta(\d+)(?:_(\d+))?", case)
    Re, Ca = float(m.group(1)), float(f"{m.group(2)}.{m.group(3)}")
    cotb = 1 / math.tan(math.radians(float(m.group(4) + ("." + m.group(5) if m.group(5) else ""))))
    lo, hi = 0.02, 3.0
    while hi - lo > 1e-4:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if osv.temporal(mid, Re, Ca, cotb).imag > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def periodic_table():
    kc = {r["case"]: float(r["os_k_c"]) for r in csv.DictReader(open(STORE / "analysis/orr_sommerfeld/case_table.csv"))}
    rows = []
    for l in open(DATA / "BasC/DNS/periodic/periodic_os_table.txt"):
        m = re.match(r"(\S+)_k0p(\d+)_n(\d)\s+(\S)\s+t_end\s+\S+\s+growth\s+(\S+),\s+c\s+(\S+)", l)
        if not m: continue
        base, k, n = m.group(1), float("0." + m.group(2)), int(m.group(3))
        if n != 1: continue           # two-wave boxes (n2) are in the limitations (Figure 18)
        if base not in kc: kc[base] = os_kc(base)
        rows.append(dict(case=base, kk=k / kc[base], set=m.group(4), g=float(m.group(5)), c=float(m.group(6))))
    return rows


def main():
    apply()
    fig, ax = plt.subplots(2, 2, figsize=(W1, 4.0), constrained_layout=True)
    for case, Re, col in CASES:
        R = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(STORE / f"analysis/orr_sommerfeld/comb_dns/comb_modes_{case}.csv"))]
        w = np.array([r["omega"] for r in R]); rel = np.array([r["reliable"] for r in R]) > 0
        o = np.argsort(w)
        ax[0, 0].plot(w[o], np.array([r["os_mki"] for r in R])[o], color=col, label=rf"$\mathrm{{Re}}={Re}$")
        ax[0, 0].plot(w[rel], np.array([r["dns_mki"] for r in R])[rel], "o", mfc="none", mec=col, ms=3.5, mew=0.8)
        ax[0, 1].plot(w[o], np.array([r["os_cph"] for r in R])[o], color=col)
        ax[0, 1].plot(w[rel], np.array([r["dns_cph"] for r in R])[rel], "o", mfc="none", mec=col, ms=3.5, mew=0.8)
    ax[0, 0].set_xlabel(r"$\omega$"); ax[0, 0].set_ylabel(r"$-k_i$"); ax[0, 0].set_ylim(bottom=0)
    ax[0, 1].set_xlabel(r"$\omega$"); ax[0, 1].set_ylabel(r"$c=\omega/k_r$")
    hs, ls_ = ax[0, 0].get_legend_handles_labels()
    hs += [Line2D([], [], color="k"), Line2D([], [], ls="", marker="o", mfc="none", mec="k", ms=3.5)]
    ls_ += ["Orr--Sommerfeld", "DNS (comb inlet)"]
    ax[0, 0].legend(hs, ls_, loc="upper right", fontsize=7)
    P = periodic_table()
    for s, mk, lab in (("V", "o", "Validation boxes"), ("T", "s", "Test boxes")):
        p = [r for r in P if r["set"] == s]
        ax[1, 0].plot([r["kk"] for r in p], [r["g"] for r in p], mk, color="k", mfc="none" if s == "T" else "k", ms=3.5, label=lab)
        ax[1, 1].plot([r["kk"] for r in p], [r["c"] for r in p], mk, color="k", mfc="none" if s == "T" else "k", ms=3.5)
    for a, lab in ((ax[1, 0], r"$\omega_i^{\mathrm{DNS}}/\omega_i^{\mathrm{OS}}$"), (ax[1, 1], r"$c^{\mathrm{DNS}}/c^{\mathrm{OS}}$")):
        a.axhline(1, color="0.6", lw=0.6); a.set_xlabel(r"$k/k_c$"); a.set_ylabel(lab); a.set_xlim(0, 1)
    ax[1, 0].set_ylim(0.75, 1.1); ax[1, 1].set_ylim(0.98, 1.02)
    ax[1, 0].legend(loc="lower left")
    g = np.array([r["g"] for r in P]); c = np.array([r["c"] for r in P])
    print(f"{len(P)} boxes: growth/OS {g.min():.3f}-{g.max():.3f} (mean {g.mean():.3f}); c/OS {c.min():.3f}-{c.max():.3f}")
    for a, s in zip(ax.flat, "abcd"):
        panel(a, s)
    save(fig, "fig05_os_dns")


if __name__ == "__main__":
    main()

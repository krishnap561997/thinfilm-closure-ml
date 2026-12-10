#!/usr/bin/env python3
"""Linear waves in the ROM (comb inlet) for chosen closures against Orr-Sommerfeld and the comb DNS, Re 20/120/200.

Spatial growth rate -k_i against frequency: OS (line), comb DNS (reliable modes), ROM runs from
rom_tests.py (comb_<case>/ directories; modes from analysis/orr_sommerfeld/b6_rom/analyse.run_modes).

    python scripts/structured-closure/comb_growth_fig.py --run "MLP + OS constraint=mlp_s0.5_L10_seed0" \
        --run "MLP, no constraint=mlp_s0.25_L0_seed0" --out fig.png
    --layout both          growth (top) and phase speed c = omega / k_r (bottom) against frequency
    --layout c_vs_growth   growth against phase speed, one point per mode (OS: a curve parametrised by omega)
"""
import argparse, csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
STORE = os.environ["THINFILM_STORE"]
SC = os.path.join(STORE, "codes/ml-models/structured_closure")
sys.path.insert(0, os.path.join(ROOT, "analysis/orr_sommerfeld/b6_rom")); sys.path.insert(0, os.path.join(ROOT, "analysis/orr_sommerfeld"))
from analyse import run_modes  # noqa: E402

NAVY, TEAL, CORAL, GOLD, GRAY = "#0B3C5D", "#1D7874", "#E4572E", "#F2A541", "#7A8B94"
STYLE = [(TEAL, "o"), (GOLD, "^"), ("#6A4C93", "D"), ("#8D99AE", "v")]
CASES = [("Re020_Ca0_010_theta45", "Re 20"), ("Re120_Ca0_010_theta45", "Re 120"), ("Re200_Ca0_010_theta45", "Re 200")]


def modes(d):
    M, _ = run_modes(d)
    if M is None:
        return None
    L = float([l for l in open(os.path.join(d, "input.txt")) if l.startswith("L ")][0].split("=")[1])
    rel = (M[:, 3] > 0.95) & (2 * np.pi / np.abs(M[:, 2]) < 0.35 * L)
    return M[rel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], help="LABEL=structured_closure run name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", choices=["growth", "both", "c_vs_growth"], default="growth")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "savefig.dpi": 220, "savefig.bbox": "tight"})
    nr = 2 if a.layout == "both" else 1
    fig, axs = plt.subplots(nr, 3, figsize=(14, 4.3 * nr), squeeze=False, sharex="col" if nr == 2 else False)
    for j, (case, title) in enumerate(CASES):
        R = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(STORE, f"analysis/orr_sommerfeld/comb_dns/comb_modes_{case}.csv")))]
        w = np.array([r["omega"] for r in R]); rel = np.array([r["reliable"] for r in R]) > 0
        os_g, os_c = np.array([r["os_mki"] for r in R]), np.array([r["os_cph"] for r in R])
        d_g, d_c = np.array([r["dns_mki"] for r in R]), np.array([r["dns_cph"] for r in R])
        series = [("Orr–Sommerfeld (exact)", None, None)]
        M = modes(os.path.join(STORE, "analysis/orr_sommerfeld/b6_rom", case, "lavalle"))
        roms = [("ROM: Lavalle", M, (GRAY, "s"))]
        for (spec, st) in zip(a.run, STYLE):
            lab, run = spec.split("=", 1)
            roms.append((f"ROM: {lab}", modes(os.path.join(SC, "rom", run, f"comb_{case}")), st))
        wmax = (w[rel].max() if rel.any() else w.max()) * 1.1
        panels = [("growth", axs[0, j])] if a.layout == "growth" else \
                 [("growth", axs[0, j]), ("c", axs[1, j])] if a.layout == "both" else [("cg", axs[0, j])]
        for kind, ax in panels:
            def xy(om, g, c):
                return (om, g) if kind == "growth" else (om, c) if kind == "c" else (c, g)
            ax.plot(*xy(w, os_g, os_c), color=NAVY, lw=2.6, label="Orr–Sommerfeld (exact)", zorder=1)
            ax.plot(*xy(w[rel], d_g[rel], d_c[rel]), "o", mfc="none", mec=CORAL, mew=1.6, ms=9, label="DNS (comb forcing)", zorder=2)
            for lab, M, (c, mk) in roms:
                if M is None: continue
                M = M[M[:, 0] <= wmax]
                ax.plot(*xy(M[:, 0], M[:, 1], M[:, 0] / M[:, 2]), mk, color=c, ms=7 if lab != "ROM: Lavalle" else 6.5,
                        mec="white", mew=0.6, label=lab, zorder=3 if lab == "ROM: Lavalle" else 4)
            if kind in ("growth", "c"): ax.set_xlim(0, wmax)
            if kind == "growth": ax.set_ylim(0, None)
            if kind == "cg":
                cs = d_c[rel] if rel.any() else os_c
                ax.set_xlim(cs.min() - 0.15 * np.ptp(cs) - 0.02, os_c[w <= wmax].max() + 0.1 * np.ptp(cs) + 0.02); ax.set_ylim(0, None)
                ax.set_xlabel("phase speed c = ω / k$_r$")
            elif kind == "c" or nr == 1: ax.set_xlabel("frequency ω")
        axs[0, j].set_title(title, loc="left", fontweight="bold")
    axs[0, 0].set_ylabel("spatial growth rate −k$_i$")
    if a.layout == "both": axs[1, 0].set_ylabel("phase speed c = ω / k$_r$")
    h, l = axs[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 4), bbox_to_anchor=(0.5, -0.1 if nr == 1 else -0.05), fontsize=12)
    fig.tight_layout(); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

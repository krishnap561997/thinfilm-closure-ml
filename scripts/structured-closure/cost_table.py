"""Cost table for the paper (figure: cost_fig.py): DNS vs ROM (Lavalle, learned closure) wall time for the held-out broadband cases.

DNS: last '# Multigrid, N steps, CPU, real' line of each param_space/<case>/run_*.out (t = 0-2000).
ROM: '# N steps, T s real, ...' line of rom/broadband/<closure>/<case>/run.log (t = 0-2000), job cores from run_broadband.sh.
Usage: python cost_table.py [closure ...]   (default: lavalle mlp_lumped_s0.5_L10_seed0_sg2)
"""
import glob, os, re, sys
import numpy as np

STORE = os.environ.get("THINFILM_STORE", "/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml")
P = f"{STORE}/datasets/BasC/DNS/param_space"; B = f"{STORE}/codes/ml-models/structured_closure/rom/broadband"
CASES = ["Re020_Ca0_010_theta45", "Re040_Ca0_040_theta45", "Re080_Ca0_005_theta6_4", "Re080_Ca0_010_theta90",
         "Re120_Ca0_010_theta45", "Re120_Ca0_020_theta90", "Re200_Ca0_010_theta6_4"]
ROM_CORES = 4


def dns(case):
    best = None
    for f in glob.glob(f"{P}/{case}/run_*.out"):
        txt = open(f, errors="ignore").read()
        m = re.findall(r"# Multigrid, (\d+) steps, ([\d.e+]+) CPU, ([\d.e+]+) real", txt)
        if m: best = tuple(map(float, m[-1]))
    return best  # (steps, cpu s, real s) or None


def rom(closure, case):
    f = f"{B}/{closure}/{case}/run.log"
    if not os.path.exists(f): return None
    m = re.findall(r"# (\d+) steps, ([\d.e+]+) s real", open(f, errors="ignore").read())
    return tuple(map(float, m[-1])) if m else None


def main():
    closures = sys.argv[1:] or ["lavalle", "mlp_lumped_s0.5_L10_seed0_sg2"]
    print(f"{'case':24s} {'DNS real h':>10s} {'DNS CPU h':>10s} " + " ".join(f"{c[:22]+' h':>24s}" for c in closures)
          + "  " + " ".join(f"{'CPU ratio '+c[:10]:>20s}" for c in closures))
    ratios = {c: [] for c in closures}
    for case in CASES:
        d = dns(case); r = [rom(c, case) for c in closures]
        row = f"{case:24s} " + (f"{d[2]/3600:10.1f} {d[1]/3600:10.0f} " if d else f"{'-':>10s} {'-':>10s} ")
        row += " ".join(f"{x[1]/3600:24.2f}" if x else f"{'-':>24s}" for x in r)
        for c, x in zip(closures, r):
            if d and x: ratios[c].append(d[1] / (x[1] * ROM_CORES))
        row += "  " + " ".join(f"{d[1]/(x[1]*ROM_CORES):20.0f}" if d and x else f"{'-':>20s}" for x in r)
        print(row)
    for c in closures:
        if ratios[c]: print(f"{c}: DNS/ROM CPU-time ratio median {np.median(ratios[c]):.0f} (range {min(ratios[c]):.0f}-{max(ratios[c]):.0f}), ROM on {ROM_CORES} cores")


if __name__ == "__main__":
    main()

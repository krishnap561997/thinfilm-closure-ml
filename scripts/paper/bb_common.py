"""Shared bits for the broadband figures (14-16, 18): case labels, stats pickle, run directories."""
import os, pickle, sys
from style import SC, ROOT, FINAL, MXTW, LINQ, CAND
sys.path.insert(0, str(ROOT / "ml/structured_closure"))
import broadband as BB  # noqa: E402

PKL = SC / "paper/broadband_stats.pkl"
ENS = "mlp_lumped_s0.5_L10_ext22_osfull_ens5_sg2"
LAB = {"Re020_Ca0_010_theta45": (20, 0.01, 45), "Re040_Ca0_040_theta45": (40, 0.04, 45),
       "Re080_Ca0_005_theta6_4": (80, 0.005, 6.4), "Re080_Ca0_010_theta90": (80, 0.01, 90),
       "Re120_Ca0_010_theta45": (120, 0.01, 45), "Re120_Ca0_020_theta90": (120, 0.02, 90),
       "Re200_Ca0_010_theta6_4": (200, 0.01, 6.4)}


def tick(case, ca=False):
    re, c, b = LAB[case]
    s = rf"$\mathit{{Re}}={re}$" + "\n" + rf"$\beta={b:g}^\circ$"
    return s + (rf"\\$\mathit{{Ca}}={c:g}$" if ca else "")


def short(case):
    re, c, b = LAB[case]
    return rf"$\mathit{{Re}}={re}$, $\mathit{{Ca}}={c:g}$, $\beta={b:g}^\circ$"


def stats():
    return pickle.load(open(PKL, "rb"))


def rundir(name, case):
    d = {"lavalle": "lavalle", "learned": FINAL.format(0) + "_sg2", "ensemble": ENS, "mxtw": MXTW.format(0) + "_sg2",
         "linqxx": LINQ.format(CAND["shown"]) + "_sg2"}.get(name, name)
    return os.path.join(BB.OUT, d, case)

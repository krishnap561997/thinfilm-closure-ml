"""Time-marched ROM solitary waves for C2 (09-model-evaluation): one hump in a periodic box with a damping band
that moves with the crest (rom/lavalle-cpp SOLITARY options), crest tracked in crest.csv.

  python solitary_march.py make <list name> --models lavalle abl22_tgt_mxtw_osfull_seed0 ... --sg none sg2 \
      --cases "20 0.01 45" "80 0.01 90" [--Lfac 60 --t_end 1500]
      writes run directories under rom/solitary/<model>[_<sg>]/<case>/ and rom/solitary/<list name>.txt
      (run with scripts/periodic/run_rom_periodic.sh: CHUNK=1 LIST=../solitary/<list name>.txt)
  python solitary_march.py summary <list name> [--window 100]
      per run: c and h_m averaged over the last window (time units), their drift against the window before, and
      the far-field height a quarter box behind the crest; c/3 is compared with Chakraborty's c_inf.
"""
import argparse
import math
import os
import shutil
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "ml", "structured_closure"))
import solitary as S  # noqa: E402

BASE = "/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/rom"
SOL = os.path.join(BASE, "solitary")
RHO, MU = 1111.0375, 0.0044543213   # as in the periodic runs (only the dimensional scales use them)


def case_name(Re, Ca, beta):
    return f"Re{Re:.4g}_Ca{Ca:.4g}_b{beta:.4g}"


def cases(a):
    """[(set, Re, Ca, beta, ref_c, ref_c_unc, ref_hm)]: C2 against Table 2 c_inf, C5 against the digitised
    delta = 10 DNS (c, h_m), or explicit --cases against Table 2."""
    out = []
    for st in a.set or []:
        if st == "c2":
            for Re, Ca, beta in S.C2:
                c, u = S.c2_ref(S.Params(Re, Ca, beta).Fr2)
                out.append(("c2", Re, Ca, beta, c, u, float("nan")))
        elif st == "c5":
            ref = S.c5_refs()
            for g, fr in S.C5:
                Re, Ca, beta = S.match(g, fr)
                out.append(("c5", Re, Ca, beta, ref[(g, fr)][0], 0.0, ref[(g, fr)][1]))
    for cs in a.cases or []:
        Re, Ca, beta = map(float, cs.split())
        c, u = S.c2_ref(S.Params(Re, Ca, beta).Fr2)
        out.append(("point", Re, Ca, beta, c, u, float("nan")))
    return out


def make(a):
    os.makedirs(SOL, exist_ok=True)
    dirs = []
    for m in a.models:
        for sg in (["none"] if m == "lavalle" else a.sg):
            tag = m if m == "lavalle" else f"{m}_{sg}"
            for st, Re, Ca, beta, rc, ru, rh in cases(a):
                d = os.path.join(SOL, a.root, tag, case_name(Re, Ca, beta))
                os.makedirs(d, exist_ok=True)
                N = int(round(a.Lfac * Re / a.dx)); N += N % 2
                L = N * a.dx
                # explicit capillary limit: blow-up seen at dt > ~0.0125 We (settest, 18 Dec); dt = min(dt, dt_we We)
                dt = min(a.dt, a.dt_we * Re * Ca) if a.dt_sq is None else min(a.dt, a.dt_sq * math.sqrt(Re * Ca))
                dt = 10.0 ** math.floor(math.log10(dt)) * math.floor(dt / 10.0 ** math.floor(math.log10(dt)) * 4) / 4  # round down
                nsteps_crest = max(1, int(round(a.crest_dt / dt)))
                W = a.hump_width if a.hump_width_re is None else a.hump_width_re * Re
                t_end = a.t_end if a.t_end_re is None else min(a.t_end, max(a.t_end_min, a.t_end_re * Re))
                with open(os.path.join(d, "input.txt"), "w") as f:
                    f.write(f"""# solitary-wave time-march, {tag} {case_name(Re, Ca, beta)} (scripts/paper/solitary_march.py)
fcut_dim  = 28.0
MNOISE    = 1000
F0_noise  = 0.0

periodic        = 1
init_amp        = 0.0
init_nwaves     = 1
init_hump_amp   = {a.hump_amp}
init_hump_width = {W:g}
damp_width      = {a.damp_frac * L:.6f}
damp_rate       = {a.damp_rate}
crest_every     = {nsteps_crest}
step_log_every  = {int(round(10.0 / dt))}

t_end  = {t_end:g}
dt     = {dt:.6g}
t_save = {t_end:g}

L = {L:.6f}
N = {N}

Re_input  = {Re:g}
theta_deg = {beta:g}
rho       = {RHO}
mu        = {MU}
Ca_input  = {Ca:g}
""")
                with open(os.path.join(d, "case.txt"), "w") as f:
                    f.write(f"set {st}\nRe {Re!r}\nCa {Ca!r}\nbeta {beta!r}\nref_c {rc!r}\nref_c_unc {ru!r}\nref_hm {rh!r}\n")
                if m != "lavalle":
                    src = os.path.join(S.RUNS, m, "rom", "sc_flatmlp_sg2.txt" if sg == "sg2" else "sc_flatmlp.txt")
                    shutil.copy(src, os.path.join(d, "closure.txt"))
                dirs.append(d)
    lst = os.path.join(SOL, a.name + ".txt")
    with open(lst, "a" if a.append else "w") as f:
        f.write("\n".join(dirs) + "\n")
    print(f"{len(dirs)} runs -> {lst}")


def summary(a):
    lst = os.path.join(SOL, a.name + ".txt")
    print(f"{'run':60s} {'t_end':>7s} {'c':>8s} {'c/3':>7s} {'ref':>6s} {'err':>7s} {'dc/c':>8s} {'h_m':>6s} "
          f"{'dh_m':>7s} {'h_back':>6s} {'dev_ahd':>8s} {'mean_h':>6s}")
    for d in open(lst).read().split():
        name = os.path.relpath(d, SOL)
        fn = os.path.join(d, "crest.csv")
        if not os.path.exists(fn):
            print(f"{name:60s} no crest.csv"); continue
        try:
            A = np.loadtxt(fn, delimiter=",", skiprows=1, unpack=True)
            t, x, hm, hb = A[:4]
            dev, hmean = (A[4], A[5]) if len(A) >= 6 else (np.full_like(t, np.nan), np.full_like(t, np.nan))
        except ValueError:
            print(f"{name:60s} crest.csv unreadable"); continue
        if t.size < 10 or t[-1] < 2 * a.window:
            print(f"{name:60s} t = {t[-1] if t.size else 0:.0f}: too short"); continue
        w1 = t > t[-1] - a.window
        w0 = (t > t[-1] - 2 * a.window) & ~w1
        c1 = np.polyfit(t[w1], x[w1], 1)[0]; c0 = np.polyfit(t[w0], x[w0], 1)[0]
        h1, h0 = hm[w1].mean(), hm[w0].mean()
        cs = dict(l.split(None, 1) for l in open(os.path.join(d, "case.txt")).read().splitlines())
        ref, ref_hm = float(cs["ref_c"]), float(cs["ref_hm"])
        log = os.path.join(d, "run.log")
        ex = (open(log).read().split("exit")[-1].split() or ["?"])[0] if os.path.exists(log) else "?"
        print(f"{name:60s} {t[-1]:7.0f} {c1:8.4f} {c1 / 3:7.4f} {ref:6.3f} {c1 / 3 / ref - 1:+7.3f} "
              f"{(c1 - c0) / c1:+8.1e} {h1:6.3f} {(h1 - h0) / h1:+7.1e} {hb[w1].mean():6.3f} {dev[w1].max():8.1e} {hmean[-1]:6.3f}  "
              f"{cs['set']}{'' if math.isnan(ref_hm) else f'  ref_hm {ref_hm:.3f} err {h1 / ref_hm - 1:+.3f}'}  exit {ex}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("name")
    m.add_argument("--models", nargs="+", default=["lavalle"])
    m.add_argument("--sg", nargs="+", default=["none", "sg2"])
    m.add_argument("--set", nargs="+", choices=["c2", "c5"], default=None)
    m.add_argument("--cases", nargs="+", default=None)
    m.add_argument("--Lfac", type=float, default=100.0, help="L = Lfac * Re")
    m.add_argument("--dx", type=float, default=0.2)
    m.add_argument("--dt", type=float, default=0.01, help="largest dt")
    m.add_argument("--dt_we", type=float, default=0.01, help="dt <= dt_we * We (capillary limit)")
    m.add_argument("--dt_sq", type=float, default=None, help="if given: dt <= dt_sq * sqrt(We) in place of dt_we * We")
    m.add_argument("--t_end", type=float, default=3000.0)
    m.add_argument("--t_end_re", type=float, default=150.0, help="t_end = min(t_end, max(t_end_min, this * Re))")
    m.add_argument("--t_end_min", type=float, default=1500.0)
    m.add_argument("--hump_amp", type=float, default=2.0)
    m.add_argument("--hump_width_re", type=float, default=5.0, help="hump width = this * Re (None: --hump_width)")
    m.add_argument("--hump_width", type=float, default=10.0)
    m.add_argument("--damp_frac", type=float, default=0.25, help="damping band width / L")
    m.add_argument("--damp_rate", type=float, default=1.0)
    m.add_argument("--crest_dt", type=float, default=0.5)
    m.add_argument("--root", default="", help="subfolder of rom/solitary for the run directories (tests)")
    m.add_argument("--append", action="store_true", help="append to the list file instead of replacing it")
    s = sub.add_parser("summary")
    s.add_argument("name")
    s.add_argument("--window", type=float, default=100.0)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else summary(a)


if __name__ == "__main__":
    main()

"""ROM runs on the periodic DNS set (01-plan.md A7).

make: one run directory per (closure, case) under
    $THINFILM_STORE/codes/ml-models/structured_closure/rom/periodic/<closure>/<case>/  (input.txt [, closure.txt])
and the run list rom/periodic/<list>. The ROM box is the DNS box (L = LX, same K and NWAVES), initial state
h = 1 + AMP cos(k x), q = h^3 (the DNS initial state), t_end = T_END, output every T_PROF (DNS profile interval).
dx ~ 0.2 h_N as in the broadband a posteriori runs. Closures as in broadband.py (lavalle, any structured_closure run
name, _sg/_sg2 suffixes).

    python scripts/periodic/rom_periodic.py make --closure lavalle mlp_lumped_s0.5_L10_ext22_seed0_sg2 [--cases ...]
        [--list runs.txt] [--dx 0.2]
Run with scripts/periodic/run_rom_periodic.sh (CHUNK runs per array task).
"""
import argparse, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ml", "structured_closure"))
import broadband as BB  # noqa: E402

DNS = os.path.join(os.environ["THINFILM_DATA"], "BasC/DNS/periodic")
OUT = os.path.join(BB.D.BASE, "rom", "periodic")


def params(case):
    kv = {}
    for line in open(os.path.join(DNS, case, "params.in")):
        line = line.split("#")[0]
        if "=" in line:
            k, v = line.split("=", 1); kv[k.strip()] = v.strip()
    return kv


SUB_AMP = 1e-5  # NWAVES > 1: seed of the box's longest mode (ROM key init_sub_amp), the level grid noise gives it
                # in the n2 DNS over t 5-20 (1-3e-5); without it the ROM n2 boxes cannot coarsen (14 Dec 2026)


def box_length(case):
    """LX as the DNS used it: 2 pi NWAVES / K."""
    import math
    p = params(case)
    return 2 * math.pi * int(p["NWAVES"]) / float(p["K"])


def input_txt(case, dx=0.2, sub_amp=SUB_AMP):  # RHO_L, MU_L default to the DNS driver values (1072, 0.00673)
    p = params(case); LX = box_length(case); N = max(16, int(round(LX / dx)))
    sub = f"init_sub_amp = {sub_amp:g}\n" if int(p["NWAVES"]) > 1 and sub_amp else ""
    return (f"# periodic ROM run of DNS case {case} (scripts/periodic/rom_periodic.py)\n"
            f"fcut_dim  = 28.0\nMNOISE    = 1000\nF0_noise  = 0.0\n\n"
            f"periodic    = 1\ninit_amp    = {float(p['AMP']):g}\ninit_nwaves = {int(p['NWAVES'])}\n{sub}\n"
            f"t_end  = {float(p['T_END']):g}\ndt     = 0.005\nt_save = {float(p.get('T_PROF', '0.1')):g}\n\n"
            f"L = {LX:.6f}\nN = {N}\n\n"
            f"Re_input  = {float(p['RE']):g}\ntheta_deg = {float(p['ANGLE_DEG']):g}\nrho       = {p.get('RHO_L', '1072')}\n"
            f"mu        = {p.get('MU_L', '0.00673')}\nCa_input  = {float(p['CA']):g}\n")


def make(closures, cases, listname, dx, sub_amp=SUB_AMP):
    dirs = []
    for name in closures:
        cf = BB.closure_file(name, None)   # flat MLP / safeguard configs do not depend on the case
        for case in cases:
            d = os.path.join(OUT, name, case); os.makedirs(d, exist_ok=True)
            open(os.path.join(d, "input.txt"), "w").write(input_txt(case, dx, sub_amp))
            if cf: shutil.copy(cf, os.path.join(d, "closure.txt"))
            elif os.path.exists(os.path.join(d, "closure.txt")): os.remove(os.path.join(d, "closure.txt"))
            dirs.append(d)
    with open(os.path.join(OUT, listname), "w") as f:
        f.write("\n".join(dirs) + "\n")
    print(f"{len(dirs)} run directories -> {OUT}/{listname}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make"])
    ap.add_argument("--closure", nargs="+", default=["lavalle"])
    ap.add_argument("--cases", nargs="+", default=None, help="default: lists/all.txt")
    ap.add_argument("--list", default="runs.txt")
    ap.add_argument("--dx", type=float, default=0.2)
    ap.add_argument("--sub_amp", type=float, default=SUB_AMP, help="NWAVES > 1 boxes: init_sub_amp (0: none)")
    a = ap.parse_args()
    cases = a.cases or [l.strip() for l in open(os.path.join(DNS, "lists", "all.txt")) if l.strip()]
    make(a.closure, cases, a.list, a.dx, a.sub_amp)

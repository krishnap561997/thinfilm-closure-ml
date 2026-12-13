"""Periodic validation set (Paper 1, docs/paper-writing/00-argument_v2.md section 5, plan 01-plan.md task A4).

For every point: temporal Orr-Sommerfeld scan (analysis/orr_sommerfeld/os_solver.py) -> k_max, cut-off k_c, growth
and phase speed at the chosen K; box size and resolution; an end time from the growth rate; then params.in for
dns/periodic/filmflow_periodic.c in $DATA/<name>/ and a run list. Nothing is submitted.

    python scripts/periodic/make_cases.py            # table only
    python scripts/periodic/make_cases.py --write    # also case directories, periodic_cases.csv, lists/*.txt

Choices (documented in the plan):
  - box height ~ HBOX = 6.25 h_N, 128 cells per block (LEVEL_BLOCK 7) as level 14 in production; LEVEL_BLOCK 8 when
    one block would give dx > DX_MAX (short boxes near k_c);
  - AMP 0.01; T_END = ln(0.5 / AMP) / growth (time to reach peak-to-peak ~1) + 150, rounded up to 50, at most 2000;
    two-wavelength boxes get + 300 for the subharmonic stage;
  - fluid properties from the matching parameter-space DNS case where one exists (the gas/liquid ratios are what
    matter), Denner fluid C for the beta = 20 points, oracle defaults otherwise.
"""
import argparse, csv, math, os, sys
import numpy as np
from scipy.optimize import brentq, minimize_scalar

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis", "orr_sommerfeld"))
import os_solver as O  # noqa: E402

DATA = os.path.join(os.environ.get("THINFILM_DATA", "/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/datasets"),
                    "BasC", "DNS", "periodic")
PSPACE = os.path.join(os.path.dirname(DATA), "param_space")
HBOX, DX_MAX, AMP = 6.25, 0.06, 0.01
DEFAULT_FLUID = (1072.0, 0.00673)
DENNER_C = (1113.0, 0.00642)

# (group, Re, Ca, beta, list of (k mode, value, nwaves), role)
P1_KR = (0.15, 0.3, 0.5, 0.75)
POINTS = []
for Re, Ca, b, role in ((20, 0.01, 45, "test"), (120, 0.01, 45, "validation"), (200, 0.01, 6.4, "test")):
    POINTS += [("P1", Re, Ca, b, ("kc", kr, 1), role) for kr in P1_KR]
for Re, Ca, b in ((40, 0.04, 45), (80, 0.005, 6.4), (80, 0.01, 90), (120, 0.02, 90),
                  (80, 0.005, 45), (80, 0.02, 45), (80, 0.04, 45)):
    POINTS.append(("P2", Re, Ca, b, ("kmax", 1.0, 1), "validation"))
POINTS += [("P3", 45.1, 0.02536, 20, ("kmax", 1.0, 1), "test"), ("P3", 77.0, 0.03623, 20, ("kmax", 1.0, 1), "test")]
POINTS += [("P4", 250, 0.01, 45, ("kmax", 1.0, 1), "test"), ("P4", 40, 0.002, 45, ("kmax", 1.0, 1), "test")]
POINTS += [("P5", Re, Ca, b, ("kc", 0.5, 2), "test") for Re, Ca, b in ((20, 0.01, 45), (120, 0.01, 45), (200, 0.01, 6.4))]


def case_name_ps(Re, Ca, b):
    """Parameter-space DNS name (docs/data-layout.md)."""
    f = lambda v: f"{v:g}".replace(".", "_")  # noqa: E731
    return f"Re{int(round(Re)):03d}_Ca{Ca:.3f}".replace(".", "_") + f"_theta{f(b)}"


def fluid(Re, Ca, b):
    if abs(b - 20) < 1e-9:
        return DENNER_C, "Denner fluid C"
    fn = os.path.join(PSPACE, case_name_ps(Re, Ca, b), "params.in")
    if os.path.exists(fn):
        kv = dict(l.split("=", 1) for l in open(fn) if "=" in l)
        kv = {k.strip(): v.strip() for k, v in kv.items()}
        if "RHO_L" in kv and "MU_L" in kv:
            return (float(kv["RHO_L"]), float(kv["MU_L"])), case_name_ps(Re, Ca, b)
        return DEFAULT_FLUID, case_name_ps(Re, Ca, b) + " (defaults)"
    return DEFAULT_FLUID, "oracle defaults"


_cache = {}


def os_scan(Re, Ca, b):
    """k_max, max growth, k_c of the temporal OS problem (continuation in k from small k)."""
    key = (Re, Ca, b)
    if key in _cache:
        return _cache[key]
    cot = 1 / math.tan(math.radians(b))
    ks, cs, c = [], [], None
    k = 0.005
    while k < 3.0:
        c = O.temporal(k, Re, Ca, cot, c_guess=c)
        ks.append(k); cs.append(c)
        if (k * c).imag < 0 and len(ks) > 3:
            break
        k *= 1.08
    ks, cs = np.array(ks), np.array(cs); g = (ks * cs).imag
    if g[-1] >= 0:
        raise RuntimeError(f"no cut-off below k = 3 for {key}")
    j = int(np.argmax(g))
    cguess = {}

    def growth(kk):
        i = int(np.argmin(abs(ks - kk)))
        return (kk * O.temporal(kk, Re, Ca, cot, c_guess=cs[i])).imag
    kc = brentq(growth, ks[-2], ks[-1], xtol=1e-6)
    lo, hi = ks[max(j - 1, 0)], ks[min(j + 1, len(ks) - 1)]
    r = minimize_scalar(lambda kk: -growth(kk), bounds=(lo, hi), method="bounded", options={"xatol": 1e-5})
    out = dict(kmax=float(r.x), gmax=float(-r.fun), kc=float(kc), ks=ks, cs=cs)
    _cache[key] = out
    return out


def at(Re, Ca, b, K, S):
    cot = 1 / math.tan(math.radians(b))
    i = int(np.argmin(abs(S["ks"] - K)))
    c = O.temporal(K, Re, Ca, cot, c_guess=S["cs"][i])
    return float((K * c).imag), float(c.real)


def fmt(v):
    return f"{v:.3f}".replace(".", "p")


def build():
    rows = []
    for grp, Re, Ca, b, (mode, val, nw), role in POINTS:
        S = os_scan(Re, Ca, b)
        K = S["kmax"] if mode == "kmax" else val * S["kc"]
        g, c = at(Re, Ca, b, K, S)
        LX = nw * 2 * math.pi / K
        AR = max(1, int(round(LX / HBOX)))
        lvl = 7 if LX / (AR * 128) <= DX_MAX else 8
        dx = LX / (AR * 2 ** lvl)
        tsat = math.log(0.5 / AMP) / g
        tend = min(2000, 50 * math.ceil((tsat + 150 + (300 if nw > 1 else 0)) / 50))
        (rho, mu), src = fluid(Re, Ca, b)
        name = case_name_ps(Re, Ca, b) + f"_k{fmt(K)}_n{nw}"
        cells = AR * 2 ** lvl * 2 ** lvl
        rows.append(dict(name=name, group=grp, role=role, Re=Re, Ca=Ca, beta=b, k=round(K, 6), k_over_kc=round(K / S["kc"], 3),
                         kmax=round(S["kmax"], 5), kc=round(S["kc"], 5), growth_os=round(g, 6), c_os=round(c, 5),
                         nwaves=nw, LX=round(LX, 6), AR=AR, height=round(LX / AR, 4), level_block=lvl, dx=round(dx, 5),
                         cells=cells, t_end=tend, cell_time=cells * tend, rho_l=rho, mu_l=mu, fluid=src))
    return rows


def params_in(r):
    return (f"RE = {r['Re']:g}\nCA = {r['Ca']:g}\nANGLE_DEG = {r['beta']:g}\nRHO_L = {r['rho_l']:.10g}\nMU_L = {r['mu_l']:.10g}\n"
            f"K = {r['k']:.6f}\nNWAVES = {r['nwaves']}\nHBOX = {HBOX:g}\nLEVEL_BLOCK = {r['level_block']}\nAMP = {AMP:g}\n"
            f"CFL = 0.1\nT_END = {r['t_end']}\nT_OUT = 50\nT_DUMP = 50\nT_PROF = 0.1\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows = build()
    ref = next(r for r in rows if r["name"].startswith("Re120_Ca0_010_theta45") and r["group"] == "P1" and abs(r["k_over_kc"] - 0.3) < 0.02)
    print(f"{'name':42s} {'grp':3s} {'role':10s} {'k/kc':>5s} {'k':>7s} {'kmax':>7s} {'kc':>6s} {'growth':>8s} {'c':>6s} "
          f"{'LX':>7s} {'AR':>3s} {'h':>5s} {'lvl':>3s} {'dx':>6s} {'T_END':>5s} {'cost/ref':>8s}")
    for r in rows:
        print(f"{r['name']:42s} {r['group']:3s} {r['role']:10s} {r['k_over_kc']:5.2f} {r['k']:7.4f} {r['kmax']:7.4f} {r['kc']:6.3f} "
              f"{r['growth_os']:8.5f} {r['c_os']:6.3f} {r['LX']:7.2f} {r['AR']:3d} {r['height']:5.2f} {r['level_block']:3d} "
              f"{r['dx']:6.4f} {r['t_end']:5d} {r['cell_time']/ref['cell_time']:8.2f}")
    print(f"total cost = {sum(r['cell_time'] for r in rows)/ref['cell_time']:.1f} x the reference case "
          f"({ref['name']}; cell count x T_END, ignores dt changes)")
    if a.write:
        os.makedirs(os.path.join(DATA, "lists"), exist_ok=True)
        with open(os.path.join(DATA, "periodic_cases.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        for r in rows:
            d = os.path.join(DATA, r["name"]); os.makedirs(d, exist_ok=True)
            fn = os.path.join(d, "params.in")
            if os.path.exists(os.path.join(d, "profiles")):
                print(f"skip {r['name']}: already has output"); continue
            open(fn, "w").write(params_in(r))
        names = [r["name"] for r in rows]
        open(os.path.join(DATA, "lists", "all.txt"), "w").write("\n".join(names) + "\n")
        for role in ("validation", "test"):
            open(os.path.join(DATA, "lists", f"{role}.txt"), "w").write("\n".join(r["name"] for r in rows if r["role"] == role) + "\n")
        print(f"wrote {len(rows)} case directories, periodic_cases.csv and lists/ under {DATA}")


if __name__ == "__main__":
    main()

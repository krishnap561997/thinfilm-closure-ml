#!/usr/bin/env python3
"""Stage 0/1 check of the dpx-fix solver variants (docs/plans/dpx-dns-fix-plan.md) against a base run
from the same dump: profiles at matching times.

Per variant and time: rel. L2 difference to the base of h, q (x > 20), and of G_0.5(I_p) on the waves
(x > X_NL); band-passed (G_0.5 - G_2) I_p rms in the near-flat film (20 < x < X_LIN) relative to the base,
and its near-face / mid-cell ratio (spike_diag.py). Also the solver step count, wall time and NaN check
from the run log.

    python compare_dpx_fix.py CASE_DIR [--base smoke_base] [--runs smoke_reduced smoke_vof smoke_tol]
           [--xlin 48] [--xnl 100]
"""
import argparse, glob, os, re
from pathlib import Path
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter1d


def G(a, s, dx):
    return gaussian_filter1d(a, s / dx, mode="nearest")


def load(run):
    out = {}
    for fn in sorted(glob.glob(os.path.join(run, "profiles", "profile_*.h5"))):
        with h5py.File(fn) as g:
            t = round(float(np.asarray(g["parameters/time"][()]).squeeze()), 5)
            x = g["x"][:]; h = g["h"][:]; dx = x[1] - x[0]
            ip = np.gradient(g["int_pl_dy"][:], dx) - g["p_liq_interface"][:] * np.gradient(h, dx)
            out[t] = dict(x=x, h=h, q=g["q"][:], ip=ip)
    return out


def log_info(run):
    s = {}
    outs = sorted(glob.glob(os.path.join(run, "run_*.out")))
    txt = open(outs[-1]).read() if outs else ""
    m = re.search(r"# Multigrid, (\d+) steps, ([\d.e+]+) CPU, ([\d.e+]+) real", txt)
    if m:
        s["steps"], s["real"] = int(m.group(1)), float(m.group(3))
    err = os.path.join(run, "log.err")
    s["nan"] = bool(re.search(r"\bnan\b", open(err).read(), re.I)) if os.path.isfile(err) else None
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir"); ap.add_argument("--base", default="smoke_base")
    ap.add_argument("--runs", nargs="+", default=["smoke_reduced", "smoke_vof", "smoke_tol"])
    ap.add_argument("--xlin", type=float, default=48.0); ap.add_argument("--xnl", type=float, default=100.0)
    a = ap.parse_args()
    base = load(os.path.join(a.case_dir, a.base))
    if not base:
        raise SystemExit("no base profiles")
    t0 = sorted(base)[0]; x = base[t0]["x"]; dx = x[1] - x[0]
    mw = x > 20; ml = (x > 20) & (x < a.xlin); mn = (x > a.xnl) & (x < 0.95 * x[-1])

    def rel(u, v, m):
        return np.linalg.norm((u - v)[m]) / np.linalg.norm(v[m])

    def spike(p):
        B = G(p["ip"], 0.5, dx) - G(p["ip"], 2.0, dx)
        ph = np.mod(p["h"] / dx, 1.0)[ml]; Bl = B[ml]
        near = (ph < 0.1) | (ph > 0.9); mid = (ph > 0.4) & (ph < 0.6)
        return np.sqrt(np.mean(Bl ** 2)), np.sqrt(np.mean(Bl[near] ** 2)) / np.sqrt(np.mean(Bl[mid] ** 2))

    for name in [a.base] + a.runs:
        run = os.path.join(a.case_dir, name)
        P = base if name == a.base else load(run)
        li = log_info(run)
        print(f"\n{name}: {len(P)} profiles; steps {li.get('steps', '?')}, real {li.get('real', '?')} s, nan in log.err {li['nan']}")
        print(f"{'t':>10} {'h diff':>8} {'q diff':>8} {'Ip_nl diff':>10} {'spike rms/base':>14} {'ratio':>6} {'base ratio':>10}")
        for t in sorted(P):
            if t not in base:
                continue
            p, b = P[t], base[t]
            rs, ra = spike(p); rb, rab = spike(b)
            print(f"{t:10.3f} {rel(p['h'], b['h'], mw):8.2e} {rel(p['q'], b['q'], mw):8.2e} "
                  f"{rel(G(p['ip'], 0.5, dx), G(b['ip'], 0.5, dx), mn):10.3f} {rs / rb:14.3f} {ra:6.2f} {rab:10.2f}")


if __name__ == "__main__":
    main()

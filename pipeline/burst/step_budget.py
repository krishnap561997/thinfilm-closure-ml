#!/usr/bin/env python3
"""Momentum-budget residual of ∂ₜq estimators from step bursts (docs/plans/step-burst-plan.md, task 4).

Each step-burst run (setup_burst_runs.py --root stepburst --n-step N) writes blocks of N consecutive solver-step
profiles (profiles/step_<t>.h5). Per block, with c the centre step and R = the exact depth-integrated RHS of
profile_budget.py (method b, liquid-pressure Leibniz form of I_p):

  one-step  ∂ₜq = (q_c - q_{c-1}) / dt_c                   against ½ (R_c + R_{c-1})
  e2e       ∂ₜq = (q_last - q_first) / (t_last - t_first)  against the trapezoid mean of R over the block
  ls        ∂ₜq = least-squares slope of q(t_k), all k     against the mean of R over the block

Residual = ||∂ₜq - R|| / ||∂ₜq|| over x0 < x < 0.95 L, raw and after a Gaussian of width σ (h_N). Mass analogue
with ∂ₜh and -q_x. Prints per case the median over blocks, and the block dt statistics.

    python pipeline/burst/step_budget.py [--cases a,b] [--times 1000] [--every 1] [--csv out.csv]
"""
import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline/extract_closures"))
from extract_closure_terms import gauss_deriv  # noqa: E402
from profile_budget import rhs_parts, scalar  # noqa: E402

STEP = Path(os.environ["THINFILM_DATA"]) / "BasC/DNS/stepburst"
trapezoid = getattr(np, "trapezoid", None) or np.trapz


def blocks(run):
    """Lists of step files, one per block (consecutive steps: time_minus of each = time of the previous)."""
    fs = sorted(glob.glob(str(run / "profiles/step_*.h5")))
    out, cur, tprev = [], [], None
    for fn in fs:
        with h5py.File(fn, "r") as g:
            t, tm = scalar(g["parameters/time"]), scalar(g["parameters/time_minus"])
        if cur and abs(tm - tprev) > 1e-9:
            out.append(cur); cur = []
        cur.append(fn); tprev = t
    if cur:
        out.append(cur)
    return out


def block_residuals(files, sigma, x0, Lam):
    with h5py.File(files[0], "r") as g:
        x = g["x"][:]; Re = scalar(g["parameters/Re"])
    dx = x[1] - x[0]; L = x[-1] + 0.5 * dx
    mask = (x > x0) & (x < 0.95 * L)
    G = lambda v: gauss_deriv(v, sigma, dx)  # noqa: E731
    nrm = lambda v: np.linalg.norm(v[mask])  # noqa: E731
    n = len(files); c = n // 2
    T = np.empty(n); H = np.empty((n, x.size)); Q = np.empty_like(H); QX = np.empty_like(H); R = np.empty_like(H)
    for k, fn in enumerate(files):
        with h5py.File(fn, "r") as g:
            T[k] = scalar(g["parameters/time"])
            H[k], Q[k], QX[k], _, R[k] = rhs_parts(x, g, "", Re, Lam)
    span = T[-1] - T[0]; tc = T - T.mean()
    est = {
        "one": ((Q[c] - Q[c - 1]) / (T[c] - T[c - 1]), 0.5 * (R[c] + R[c - 1]),
                (H[c] - H[c - 1]) / (T[c] - T[c - 1]), -0.5 * (QX[c] + QX[c - 1])),
        "e2e": ((Q[-1] - Q[0]) / span, trapezoid(R, T, axis=0) / span,
                (H[-1] - H[0]) / span, -trapezoid(QX, T, axis=0) / span),
        "ls": (tc @ Q / (tc @ tc), R.mean(0), tc @ H / (tc @ tc), -QX.mean(0)),
    }
    out = {}
    for k, (dq, r, dh, rh) in est.items():
        out[f"{k}_raw"] = nrm(dq - r) / nrm(dq)
        out[f"{k}_s"] = nrm(G(dq - r)) / nrm(G(dq))
        out[f"{k}_mass_s"] = nrm(G(dh - rh)) / nrm(G(dh))
    out["dt"] = np.diff(T); out["n"] = n
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--times", default=None, help="comma-separated T0 (default all runs)")
    ap.add_argument("--every", type=int, default=1, help="use every n-th block")
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--x0", type=float, default=100.0)
    ap.add_argument("--lambda", dest="Lam", type=float, default=3.0)
    ap.add_argument("--nmin", type=int, default=11, help="skip blocks with fewer steps (incomplete, still running)")
    ap.add_argument("--jobs", type=int, default=1, help="cases in parallel")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    cases = a.cases.split(",") if a.cases else sorted(p.name for p in STEP.iterdir()
                                                      if p.is_dir() and p.name not in ("lists", "logs", "build", "gate"))
    times = {int(t) for t in a.times.split(",")} if a.times else None
    keys = [f"{e}_{m}" for m in ("raw", "s", "mass_s") for e in ("one", "e2e", "ls")]
    hdr = ["case", "We", "runs", "blocks", "N", "dt_med", "dt_cv"] + keys
    print("".join(f"{h:>11}" for h in hdr[1:]), " case", flush=True)
    from functools import partial
    from multiprocessing import Pool
    with Pool(a.jobs) as pool:
        rows = [r for r in pool.imap(partial(case_row, a=a, times=times, keys=keys), cases) if r]
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)


def case_row(case, a, times, keys):
    if True:
        runs = [Path(r) for r in sorted(glob.glob(str(STEP / case / "run_t*")))
                if times is None or int(r.rsplit("run_t", 1)[1]) in times]
        acc = {k: [] for k in keys}; dts = []; nb = 0; nrun = 0; We = np.nan; ns = set()
        for run in runs:
            bl = [b for b in blocks(run) if len(b) >= a.nmin][::a.every]
            if not bl:
                continue
            nrun += 1
            with h5py.File(bl[0][0], "r") as g:
                We = scalar(g["parameters/Re"]) * scalar(g["parameters/Ca"])
            for b in bl:
                o = block_residuals(b, a.sigma, a.x0, a.Lam)
                for k in keys:
                    acc[k].append(o[k])
                dts.append(o["dt"]); nb += 1; ns.add(o["n"])
        if not nb:
            print(f"{case}: no blocks", flush=True); return None
        d = np.concatenate(dts)
        cv = float(np.median([np.std(x) / np.mean(x) for x in dts]))
        row = [case, We, nrun, nb, "/".join(map(str, sorted(ns))), float(np.median(d)), cv] + \
              [float(np.median(acc[k])) for k in keys]
        print(f"{We:11.3g}{nrun:11d}{nb:11d}{row[4]:>11}{row[5]:11.3g}{cv:11.3g}"
              + "".join(f"{v:11.3g}" for v in row[7:]), f" {case}", flush=True)
        return row


if __name__ == "__main__":
    main()

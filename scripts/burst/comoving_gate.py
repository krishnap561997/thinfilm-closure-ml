#!/usr/bin/env python3
"""Gate A2 of docs/plans/comoving-target-neighbourhood-plan.md: does a window that moves with the waves keep the
lumped closure and remove its noise?

Per case (10 bursts per training case, evenly spread; the four dense runs), on the training points of
build_window_targets (x > 50, stride 8, G_w with w = 0.5), for half-widths Δ and two window speeds, c = 0 (the
fixed-x window of 7 Dec) and c = the case's wave speed (closure_xt fields):

  line average      Ā F(x₀, t₀) = (1/2Δ) ∫ F(x₀ + c s, t₀ + s) ds        (trapezoid over the profiles, F linearly
                                                                          interpolated in x; windows leaving the
                                                                          domain are dropped)
  co-moving target  Y^c = Ā[RHS_ROM + c ∂ₓq] − (q(x₀ + cΔ, t₀ + Δ) − q(x₀ − cΔ, t₀ − Δ)) / 2Δ
                    (= Ā S along the line; RHS_ROM and q are build_window_targets' G_w-filtered Rs, Qs)
  S₁                one-step lumped target (bursts); dense runs: centred difference over neighbouring profiles
  S_θ               mlp_lumped_s0.5_L10_seed0 as the ROM evaluates it (delta_qoi.model_S)

Columns: var_S = var(Ā S₁)/var(S₁); var_e = var(Ā(S₁ − S_θ))/var(S₁ − S_θ); corr(Y^c, Ā S₁);
nrmse_Y = rms(Ā S_θ − Y^c)/rms(Y^c); nrmse_1 = rms(S_θ − S₁)/rms(S₁) (Δ = 0, same runs).
Gate (plan §A2): co-moving var_S ≥ 0.9 at Δ = 0.49, var_e well below it, corr ≈ 1, and on the held-out dense runs
nrmse_Y < nrmse_1.

    sbatch ... --wrap "... scripts/burst/comoving_gate.py --procs 16"   -> $BASE/closure_xt/comoving_gate.csv
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/burst"))
import closure_xt as XT  # noqa: E402
import delta_qoi as DQ  # noqa: E402

BW, D = XT.BW, XT.D
NB = int(os.environ.get("GATE_NB", 10))
N_B, N_D = [10, 25, 49], [10, 25, 49, 100]          # Δ = n × 0.01
STEP_B, STEP_D = 5, 10                                # centre spacing (profiles)


def case_speed(kind, case):
    fs = sorted((XT.OUT / "fields" / kind / case).glob("run_t*.npz"))
    return float(np.median([float(np.load(f)["c"]) for f in fs]))


def line_avg(F, tau, c, dx, c0, n):
    """(1/2Δ) ∫ F(x + c s, t₀ + s) ds over profiles c0 - n .. c0 + n of one run; F (nk, nx)."""
    ks = np.arange(c0 - n, c0 + n + 1); tt = tau[ks]; s = tt - tau[c0]
    rows = np.stack([XT.shift(F[k], c * sk / dx) for k, sk in zip(ks, s)])
    return np.trapz(rows, tt, axis=0) / (tt[-1] - tt[0])


def do_case(job):
    kind, case = job
    runs = XT.run_list(kind, case)
    if kind == "burst":
        runs = [runs[i] for i in np.unique(np.linspace(0, len(runs) - 1, NB).round().astype(int))]
    o = BW.build_runs(runs, D.LUMPED_W, 50.0, 8, rhs=True)
    P = dict(Re=float(o["Re"]), Ca=float(o["Ca"]), angle=np.radians(float(o["beta"])))
    from mlp_np import MLP
    net = MLP(str(XT.RUNS / XT.LUMPED / "rom/flat_mlp.txt"))
    Sth = DQ.model_S(o, {"m": (net, 0.5)}, P)["m"]
    Rs, Qs, tau = o["Rs"].astype(np.float64), o["Qs"].astype(np.float64), o["tau"]
    x = o["x"].astype(np.float64); dx = float(np.median(np.diff(x)))
    S1 = o["S1"].astype(np.float64)
    if kind == "dense":                               # no (t, t - dt) pairs: centred difference
        S1 = np.full_like(Rs, np.nan)
        for b in range(len(runs)):
            S1[b, 1:-1] = Rs[b, 1:-1] - (Qs[b, 2:] - Qs[b, :-2]) / (tau[b, 2:] - tau[b, :-2])[:, None]
    Qx = np.gradient(Qs, dx, axis=-1)
    cw = case_speed(kind, case)
    ns, step = (N_B, STEP_B) if kind == "burst" else (N_D, STEP_D)
    ok1 = np.isfinite(S1)
    base = dict(S1=S1[ok1], E=(S1 - Sth)[ok1], Sth=Sth[ok1])
    rows = []
    rms = lambda v: float(np.sqrt(np.mean(v ** 2)))  # noqa: E731
    nrmse_1 = rms(base["Sth"] - base["S1"]) / rms(base["S1"])
    for c in (0.0, cw):
        for n in ns:
            Y, AS, AT = [], [], []
            for b in range(len(runs)):
                nk = Rs.shape[1]
                lo = n + (1 if kind == "dense" else 0); hi = nk - n - (1 if kind == "dense" else 0)
                for c0 in range(lo, hi, step):
                    span = tau[b, c0 + n] - tau[b, c0 - n]
                    qe = XT.shift(Qs[b, c0 + n], c * (tau[b, c0 + n] - tau[b, c0]) / dx)
                    qs = XT.shift(Qs[b, c0 - n], c * (tau[b, c0 - n] - tau[b, c0]) / dx)
                    Y.append(line_avg(Rs[b] + c * Qx[b], tau[b], c, dx, c0, n) - (qe - qs) / span)
                    AS.append(line_avg(S1[b], tau[b], c, dx, c0, n))
                    AT.append(line_avg(Sth[b], tau[b], c, dx, c0, n))
            if not Y:
                continue
            Y, AS, AT = np.array(Y), np.array(AS), np.array(AT)
            m = np.isfinite(Y) & np.isfinite(AS) & np.isfinite(AT)
            Y, AS, AT = Y[m], AS[m], AT[m]
            rows.append(dict(kind=kind, case=case, c=round(c, 3), delta=round(n * 0.01, 3), nwin=int(m.sum()),
                             var_S=float(np.var(AS) / np.var(base["S1"])),
                             var_e=float(np.var(AS - AT) / np.var(base["E"])),
                             corr=float(np.corrcoef(Y, AS)[0, 1]),
                             nrmse_Y=rms(AT - Y) / rms(Y), nrmse_1=nrmse_1))
    print(f"{kind} {case}: c {cw:.2f}, {len(runs)} runs, {len(rows)} rows", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--cases", help="comma-separated; default all")
    a = ap.parse_args()
    jobs = XT.all_cases()
    if a.cases:
        jobs = [j for j in jobs if j[1] in a.cases.split(",")]
    with Pool(a.procs) as pool:
        rows = [r for rr in pool.imap_unordered(do_case, jobs) for r in rr]
    rows.sort(key=lambda r: (r["kind"], r["case"], r["c"] > 0, r["delta"]))
    out = XT.OUT / "comoving_gate.csv"
    XT.write_csv(out, rows)
    held = set(json.load(open(XT.RUNS / XT.LUMPED / "config.json"))["eval_cases"])
    print(f"\nwrote {out}\nmedian over burst cases (c = 0 | c = wave speed):")
    for d in sorted({r["delta"] for r in rows if r["kind"] == "burst"}):
        f = lambda key, mov: np.median([r[key] for r in rows if r["kind"] == "burst" and r["delta"] == d  # noqa: E731
                                        and (r["c"] > 0) == mov])
        print(f"  Δ {d:4.2f}  var_S {f('var_S', 0):.2f} | {f('var_S', 1):.2f}   var_e {f('var_e', 0):.2f} | "
              f"{f('var_e', 1):.2f}   corr {f('corr', 0):.3f} | {f('corr', 1):.3f}   nrmse_Y {f('nrmse_Y', 0):.3f} | "
              f"{f('nrmse_Y', 1):.3f}   nrmse_1 {f('nrmse_1', 1):.3f}")
    print("dense runs (c = 0 | c = wave speed):")
    for r0 in [r for r in rows if r["kind"] == "dense" and r["c"] == 0]:
        r1 = next(r for r in rows if r["kind"] == "dense" and r["case"] == r0["case"] and r["c"] > 0
                  and r["delta"] == r0["delta"])
        tag = "held-out" if r0["case"] in held else "train"
        print(f"  {r0['case']:<24} {tag:8s} Δ {r0['delta']:4.2f}  var_S {r0['var_S']:.2f} | {r1['var_S']:.2f}  "
              f"var_e {r0['var_e']:.2f} | {r1['var_e']:.2f}  corr {r0['corr']:.3f} | {r1['corr']:.3f}  "
              f"nrmse_Y {r0['nrmse_Y']:.3f} | {r1['nrmse_Y']:.3f}  nrmse_1 {r0['nrmse_1']:.3f}")


if __name__ == "__main__":
    main()

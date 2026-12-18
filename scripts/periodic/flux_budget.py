"""Mean-flux budget of a periodic ROM run: d<q>/dt = <Lavalle RHS> - <S> (S = S_code, which the ROM subtracts), with S the run's own closure (network plus
safeguard, numpy replica of FlatMLPClosure from flatmlp_check.py, periodic padding) evaluated on the saved states.
<Lavalle RHS> is the remainder d<q>/dt + <S> (the printed <Lav> column uses the opposite sign; read it as d<q>/dt - <S>). Also prints the safeguard weight and where the closure acts.

    python scripts/periodic/flux_budget.py CASE CLOSURE [CLOSURE ...] [--t 50 100 ...]
Run from the repo root (source env.sh).
"""
import argparse, math, os, sys
import numpy as np, h5py
sys.path.insert(0, "scripts/structured-closure"); sys.path.insert(0, "ml/structured_closure"); sys.path.insert(0, "scripts/periodic")
from crash_diag import kv  # noqa: E402
import flatmlp_check as FC  # noqa: E402
import periodic_compare as PC  # noqa: E402


def weight(h, q, cl):
    w = np.ones_like(h)
    a, b = (float(v) for v in cl["taper_h"].split()); w = w * FC.ss((h - a) / (b - a))
    a, b = (float(v) for v in cl["fade_h"].split()); w = w * FC.ss((b - h) / (b - a))
    eh, elo, ehi = (np.array(cl[k].split(), float) for k in ("env_h", "env_qlo", "env_qhi"))
    lo, hi = np.interp(h, eh, elo), np.interp(h, eh, ehi)
    d = np.maximum.reduce([np.zeros_like(h), lo - q, q - hi]); return w * FC.ss(1 - d / float(cl.get("env_dq", 0.5)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("case"); ap.add_argument("closures", nargs="+")
    ap.add_argument("--t", type=float, nargs="+", default=[25, 50, 75, 100, 150, 200, 225, 250, 300, 350]); a = ap.parse_args()
    for name in a.closures:
        d = os.path.join(PC.OUT, name, a.case); cl = kv(os.path.join(d, "closure.txt")); inp = kv(os.path.join(d, "input.txt"))
        par = dict(Re=float(inp["Re_input"]), Ca=float(inp["Ca_input"]), angle=math.radians(float(inp["theta_deg"])))
        with h5py.File(os.path.join(d, "thinfilm_training_data.h5")) as f:
            t = f["time"][:]; x = f["x"][:].ravel(); dx = float(x[1] - x[0]); H, Q = f["h"], f["q"]
            qm = np.array([Q[i].mean() for i in range(len(t))])
            print(f"\n{name}  ({a.case}; <q> from {qm[0]:.2f} to {qm[-1]:.2f})")
            print("    t    <q>  d<q>/dt    <S>  <Lav>   h_min  q@h_min  w@h_min  frac(w<0.5)  max|S|")
            for tt in a.t:
                i = int(np.argmin(abs(t - tt))); h0, q0 = H[i].astype(float), Q[i].astype(float); n = len(h0)
                h = np.concatenate([h0, h0, h0]); q = np.concatenate([q0, q0, q0])
                S = FC.replica(h, q, cl, par, dx, n, False)[n:2 * n]
                w = weight(h0, q0, cl)
                j0, j1 = max(i - 5, 0), min(i + 5, len(t) - 1); dqdt = (qm[j1] - qm[j0]) / (t[j1] - t[j0])
                k = int(np.argmin(h0))
                print(f"{t[i]:6.0f} {qm[i]:6.2f} {dqdt:8.4f} {S.mean():7.4f} {dqdt - S.mean():6.3f}  {h0[k]:6.3f}  {q0[k]:7.3f}  "
                      f"{w[k]:7.2f}  {np.mean(w < 0.5):10.1%}  {np.abs(S).max():6.3f}")


if __name__ == "__main__":
    main()

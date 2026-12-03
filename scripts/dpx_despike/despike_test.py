#!/usr/bin/env python3
"""Despiking ΔP_x, step 2: face-crossing despike (extract_closure_terms.despike_face_crossings) on the
mesh study (Re120 Ca0.01 β45 10 Hz, L800, levels 14/15, 11 snapshots t 550-650; fields from dpx_diagnostics).

Per level and variant (v2 = method b as stored; v3 = v2 with the face-crossing despike of I_p, w = W h_N),
ΔP_x = -G_0.5(I_p) - P_Lav,0.5 and, over all snapshots:
  - rms in the linear region (20 < x < 130) and on the waves (200 < x < 700);
  - rms(ΔP_x) / rms(ΔM_x + ΔT_w) in the linear region (OS: median 0.04, range 0.01-0.15);
  - mesh agreement: rms(L15 - L14) / rms(L14), L15 interpolated onto the L14 grid;
  - fraction of columns replaced.
Figure: ΔP_x v2 and v3 at both levels at one time, linear region and waves.

    python scripts/dpx_despike/despike_test.py --W 1.0 --out docs/results/figures/dpx-despike/despike_mesh.png
"""
import argparse, os, sys
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../pipeline/extract_closures"))
from extract_closure_terms import despike_face_crossings, gauss_deriv, lavalle_px_smooth  # noqa: E402

CD = os.path.join(os.environ["THINFILM_DATA"], "BasC/DNS/param_space/ClosureData")
SIG = 0.5
LIN, NL = (20.0, 130.0), (200.0, 700.0)


def load(level, W):
    fc = os.path.join(CD, "mesh_study", "closure_L800.h5" if level == 14 else "closure_L800_Level15.h5")
    with h5py.File(os.path.join(CD, "dpx_diagnostics", f"mono_L{level}_fields.h5")) as f, h5py.File(fc) as c:
        x, h, q, ip = f["x"][:], f["h"][:], f["q"][:], f["Ip_b"][:]
        A = dict(f.attrs)
        dx = x[1] - x[0]; G = lambda a: gaussian_filter1d(a, SIG / dx, axis=0, mode="nearest")
        S = G(c["delta_Mx_ML"][:]) + G(c["delta_Tw_ML"][:])
    out = dict(x=x, S=S, v2=np.empty_like(h), v3=np.empty_like(h), frac=[])
    for i in range(h.shape[1]):
        P, _, _ = lavalle_px_smooth(h[:, i], q[:, i], A["Re"], A["We"] / A["Re"], A["beta"], A["Lambda"], SIG, dx)
        ipc, m = despike_face_crossings(x, h[:, i], ip[:, i], dx, w=W)
        out["v2"][:, i] = -gauss_deriv(ip[:, i], SIG, dx) - P
        out["v3"][:, i] = -gauss_deriv(ipc, SIG, dx) - P
        out["frac"].append(m[(x > LIN[0]) & (x < LIN[1])].mean())
    return out


def rms(a):
    return float(np.sqrt(np.mean(a ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--W", type=float, default=1.0)
    ap.add_argument("--it", type=int, default=5)
    ap.add_argument("--out", default="docs/results/figures/dpx-despike/despike_mesh.png")
    a = ap.parse_args()
    D = {lev: load(lev, a.W) for lev in (14, 15)}
    x14, x15 = D[14]["x"], D[15]["x"]
    reg = lambda x, r: (x > r[0]) & (x < r[1])
    print(f"face-crossing despike, w = {a.W} h_N")
    print(f"{'':10s} {'lev':>3s} {'lin rms':>9s} {'wave rms':>9s} {'lin dPx/S':>9s} {'repl.':>6s}")
    for v in ("v2", "v3"):
        for lev in (14, 15):
            d = D[lev]; ml, mn = reg(d["x"], LIN), reg(d["x"], NL)
            print(f"{v:10s} {lev:3d} {rms(d[v][ml]):9.2e} {rms(d[v][mn]):9.2e} {rms(d[v][ml]) / rms(d['S'][ml]):9.3f} "
                  f"{np.mean(d['frac']) if v == 'v3' else 0:6.3f}")
    print("mesh agreement rms(L15 - L14)/rms(L14):")
    for v in ("v2", "v3"):
        i15 = np.stack([np.interp(x14, x15, D[15][v][:, i]) for i in range(D[14][v].shape[1])], 1)
        for name, r in (("lin", LIN), ("wave", NL)):
            m = reg(x14, r)
            print(f"  {v} {name:5s} {rms(i15[m] - D[14][v][m]) / rms(D[14][v][m]):6.2f}   L15/L14 rms {rms(i15[m]) / rms(D[14][v][m]):5.2f}")

    fig, ax = plt.subplots(2, 2, figsize=(12, 6), sharex="col")
    for r, lev in enumerate((14, 15)):
        d = D[lev]
        for c, rg in enumerate((LIN, (300.0, 400.0))):
            m = reg(d["x"], rg); A = ax[r, c]
            A.plot(d["x"][m], d["v2"][m, a.it], color="0.6", lw=0.8, label="v2")
            A.plot(d["x"][m], d["v3"][m, a.it], color="#E4572E", lw=0.9, label="v3 (despiked)")
            A.plot(d["x"][m], d["S"][m, a.it], color="#0B3C5D", lw=0.8, label="ΔM$_x$+ΔT$_w$")
            A.set_title(f"level {lev}, {'linear region' if c == 0 else 'waves'}", fontsize=9)
    ax[0, 0].legend(fontsize=7); ax[1, 0].set_xlabel("x"); ax[1, 1].set_xlabel("x")
    fig.tight_layout(); os.makedirs(os.path.dirname(a.out), exist_ok=True); fig.savefig(a.out, dpi=130)
    print("figure:", a.out)


if __name__ == "__main__":
    main()

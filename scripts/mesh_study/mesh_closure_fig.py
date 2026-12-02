#!/usr/bin/env python3
"""Closure corrections at MAXLEVEL 14 and 15 (Re120 Ca0.01 β45, 10 Hz, L800, t = 550-650).

Figure: at one time, h, ΔM_x+ΔT_w and ΔP_x v2 (method b, σ 0.5; dpx_diagnostics) against x for
both levels; left column the linear region (x < X_LIN), right column the nonlinear waves. ΔM_x, ΔT_w and ΔD_x
are filtered with the same σ 0.5 Gaussian as ΔP_x v2.
Table: over all 11 times, rms of each term in the linear region (20 < x < X_LIN) per level, the rms of the
pointwise difference L15 - L14 (L15 interpolated onto the L14 grid) relative to the L14 rms, and the
power-weighted mean wavenumber of each term in the linear region.

    python scripts/mesh_study/mesh_closure_fig.py --t 600 --out fig.png
"""
import argparse, os
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CD = os.path.join(os.environ["THINFILM_DATA"], "BasC/DNS/param_space/ClosureData")
FILES = {14: ("mesh_study/closure_L800.h5", "dpx_diagnostics/mono_L14_fields.h5"),
         15: ("mesh_study/closure_L800_Level15.h5", "dpx_diagnostics/mono_L15_fields.h5")}
SIG, X_IN, X_LIN = 0.5, 20.0, 130.0
TERMS = [("h", "h"), ("S", "ΔM$_x$ + ΔT$_w$"), ("dPx", "ΔP$_x$ (v2)")]
COL = {14: "#0B3C5D", 15: "#E4572E"}


def load(level):
    fc, fp = (os.path.join(CD, f) for f in FILES[level])
    with h5py.File(fc) as f, h5py.File(fp) as g:
        x, t = f["x"][:], f["t"][:]
        assert np.allclose(t, g["t"][:]) and np.allclose(x, g["x"][:])
        dx = x[1] - x[0]; G = lambda a: gaussian_filter1d(a, SIG / dx, axis=0, mode="nearest")
        d = dict(h=f["h"][:], dMx=G(f["delta_Mx_ML"][:]), dTw=G(f["delta_Tw_ML"][:]), dDx=G(f["delta_Dx_ML"][:]),
                 dPx=g["dPx_b_s0.5"][:], dPx_v1raw=f["delta_Px_ML"][:])
    d["S"] = d["dMx"] + d["dTw"]
    return x, t, d


def kmean(x, a, m):
    a = a[m] - a[m].mean(0); F = abs(np.fft.rfft(a * np.hanning(m.sum())[:, None], axis=0)) ** 2
    k = 2 * np.pi * np.fft.rfftfreq(m.sum(), x[1] - x[0])
    return float((k[:, None] * F).sum() / F.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t", type=float, default=600.0); ap.add_argument("--out", required=True)
    ap.add_argument("--x_max", type=float, default=450.0)
    a = ap.parse_args()
    L = {lv: load(lv) for lv in (14, 15)}
    x4, t, d4 = L[14]; x5, _, d5 = L[15]
    m4 = (x4 > X_IN) & (x4 < X_LIN); m5 = (x5 > X_IN) & (x5 < X_LIN)
    print(f"linear region {X_IN:g} < x < {X_LIN:g}, all {len(t)} times")
    print(f"{'term':10s} {'rms L14':>10s} {'rms L15':>10s} {'|L15-L14|/L14':>14s} {'k_mean L14':>11s} {'k_mean L15':>11s}")
    for n in ["h", "dMx", "dTw", "S", "dPx", "dPx_v1raw", "dDx"]:
        A4 = d4[n] - (1 if n == "h" else 0); A5 = d5[n] - (1 if n == "h" else 0)
        A5i = np.array([np.interp(x4, x5, A5[:, j]) for j in range(len(t))]).T
        r4 = np.sqrt((A4[m4] ** 2).mean()); r5 = np.sqrt((A5[m5] ** 2).mean())
        rd = np.sqrt(((A5i - A4)[m4] ** 2).mean()) / r4
        print(f"{n:10s} {r4:10.2e} {r5:10.2e} {rd:14.2f} {kmean(x4, A4, m4):11.2f} {kmean(x5, A5, m5):11.2f}")

    it = int(np.argmin(abs(t - a.t)))
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, axs = plt.subplots(len(TERMS), 2, figsize=(15, 7.5), sharex="col", gridspec_kw=dict(width_ratios=[1, 2.2]))
    for r, (n, lab) in enumerate(TERMS):
        for c, (lo, hi) in enumerate([(0, X_LIN), (X_LIN, a.x_max)]):
            ax = axs[r, c]
            for lv, (x, _, d) in L.items():
                m = (x >= lo) & (x <= hi)
                ax.plot(x[m], d[n][m, it], color=COL[lv], lw=1.3 if lv == 14 else 1.0, label=f"level {lv}")
            if n != "h":
                ax.axhline(0, color="k", lw=0.4)
            if c == 0:
                ax.set_ylabel(lab)
            if r == 0:
                ax.set_title(["linear region", "nonlinear waves"][c], loc="left", fontsize=12)
    axs[0, 1].legend(loc="upper right", ncol=2)
    for ax in axs[-1]:
        ax.set_xlabel("x")
    fig.suptitle(f"DNS Re 120, Ca 0.01, β 45°, 10 Hz, t = {t[it]:g}: level 14 (Δ = h$_N$/20.5) vs level 15 (Δ = h$_N$/41); "
                 f"ΔM$_x$ + ΔT$_w$ filtered σ {SIG} like ΔP$_x$ v2", fontsize=12, y=1.0)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); fig.savefig(a.out, dpi=180, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()

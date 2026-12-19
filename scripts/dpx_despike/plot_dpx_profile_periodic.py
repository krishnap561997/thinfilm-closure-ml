#!/usr/bin/env python3
"""Figure: x-profile of the pressure correction ΔP_x in a periodic box, CLS-VOF (production solver) against
VOF + tension.h (dpx-fix), at a linear-stage time and a saturated time. With --mesh: VOF level 7 against VOF level 8
(the <case>_L8 twin, half the cell size) instead.

    ΔP_x = -I_p - P_x,Lav,  I_p = ∂_x ∫_0^h p_l dy - p_l(h) h_x  (liquid-pressure Leibniz form, column profiles),
    P_x,Lav = h h_xxx/We - cosβ/Fr² h h_x + q_xx/Re,  Fr² = Re sinβ/Λ, Λ = 3.

I_p is raw (where the spike lives); P_x,Lav uses spectral derivatives of h, q after a Gaussian filter of width
0.5 h_N (periodic), so that the Lavalle term adds no grid noise. The thick line is ΔP_x after the same filter.
The VOF profile is shifted onto the CLS one by the h cross-correlation peak (shift printed).

    python plot_dpx_profile_periodic.py [--case Re020_Ca0_010_theta45_k0p285_n1] [--times 40 250] [--xlim 11 18] [--out PNG]
(--xlim zooms in; the y-range then fits the data in the window.)
"""
import argparse, os, sys
from pathlib import Path
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import periodic_dpx_fix as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAM = 3.0


def dspec(a, lx, n):
    k = 2 * np.pi * np.fft.rfftfreq(a.size, lx / a.size)
    return np.fft.irfft((1j * k) ** n * np.fft.rfft(a), a.size)


def profile(run, t):
    import glob
    fs = sorted(glob.glob(os.path.join(run, "profiles", "profile_*.h5")))
    ts = []
    for fn in fs:
        with h5py.File(fn) as g:
            ts.append(P.scalar(g["parameters/time"]))
    k = int(np.argmin(np.abs(np.array(ts) - t)))
    with h5py.File(fs[k]) as g:
        x = g["x"][:]; h = g["h"][:]; q = g["q"][:]
        Re = P.scalar(g["parameters/Re"]); Ca = P.scalar(g["parameters/Ca"]); beta = P.scalar(g["parameters/angle"])
        lx = P.scalar(g["parameters/lx"]); ipl = g["int_pl_dy"][:]; plh = g["p_liq_interface"][:]
    dx = x[1] - x[0]
    ip = dspec(ipl, lx, 1) - plh * dspec(h, lx, 1)
    hs, qs = P.Gp(h, 0.5, dx), P.Gp(q, 0.5, dx)
    We, Fr2 = Re * Ca, Re * np.sin(beta) / LAM
    plav = hs * dspec(hs, lx, 3) / We - np.cos(beta) / Fr2 * hs * dspec(hs, lx, 1) + dspec(qs, lx, 2) / Re
    dpx = -ip - plav
    return dict(t=ts[k], x=x, h=h, dpx=dpx, dpxs=P.Gp(dpx, 0.5, dx), lx=lx, Re=Re, We=We)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="Re020_Ca0_010_theta45_k0p285_n1")
    ap.add_argument("--times", nargs="+", type=float, default=[40.0, 250.0])
    ap.add_argument("--xlim", nargs=2, type=float)
    ap.add_argument("--mesh", action="store_true", help="VOF L7 vs VOF L8 instead of CLS vs VOF")
    ap.add_argument("--out", default=str(ROOT / "docs/results/figures/dpx_fix/dpx_profile_periodic_Re020_Ca0_010.png"))
    a = ap.parse_args()
    nt = len(a.times)
    fig, axs = plt.subplots(2, nt, figsize=(6.2 * nt, 6.0), sharex="col", gridspec_kw=dict(height_ratios=[1, 2.2]))
    axs = np.atleast_2d(axs).reshape(2, nt)
    for j, t in enumerate(a.times):
        if a.mesh:
            C = profile(os.path.join(P.VOF, a.case), t); V = profile(os.path.join(P.VOF, a.case + "_L8"), t)
            la, lb = f"VOF L7 (Δ {C['x'][1]-C['x'][0]:.3f})", f"VOF L8 (Δ {V['x'][1]-V['x'][0]:.3f})"
        else:
            C = profile(os.path.join(P.CLS, a.case), t); V = profile(os.path.join(P.VOF, a.case), t)
            la, lb = "CLS-VOF", "VOF + tension.h"
        sh = P.xcorr_shift(C["x"], C["h"], V["x"], V["h"], C["lx"])
        shift = lambda f: np.interp(C["x"] + sh, V["x"], f, period=C["lx"])
        Vh, Vd, Vds = shift(V["h"]), shift(V["dpx"]), shift(V["dpxs"])
        xo = np.mod(V["x"] - sh - C["x"][0], C["lx"]) + C["x"][0]; o = np.argsort(xo)   # B on its own grid
        print(f"t {C['t']:g} (VOF {V['t']:g}): shift {sh:+.3f}; rms ΔP_x raw CLS {C['dpx'].std():.4f} VOF {Vd.std():.4f}; "
              f"smoothed CLS {C['dpxs'].std():.4f} VOF {Vds.std():.4f}; rel L2 smoothed "
              f"{np.linalg.norm(Vds - C['dpxs']) / np.linalg.norm(C['dpxs']):.3f}")
        ax = axs[0, j]
        ax.plot(C["x"], C["h"], color="0.35", lw=1.6, label=la)
        ax.plot(C["x"], Vh, color="C0", lw=1.0, ls="--", label=lb)
        ax.set_ylabel("h"); ax.set_title(f"{a.case.split('_k')[0]}  (We {C['We']:g}),  t = {C['t']:g}")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax = axs[1, j]
        ax.plot(C["x"], C["dpx"], color="C3", lw=0.6, alpha=0.6, label=la + ", raw")
        ax.plot(xo[o], V["dpx"][o], color="C0", lw=0.6, alpha=0.8, label=lb + ", raw")
        ax.plot(C["x"], C["dpxs"], color="C3", lw=2.0, label=la + ", $G_{0.5}$")
        ax.plot(C["x"], Vds, color="C0", lw=2.0, ls="--", label=lb + ", $G_{0.5}$")
        ax.axhline(0, color="0.7", lw=0.5)
        if a.xlim:
            w = (C["x"] >= a.xlim[0]) & (C["x"] <= a.xlim[1])
            lo = min(C["dpx"][w].min(), Vd[w].min()); hi = max(C["dpx"][w].max(), Vd[w].max()); pad = 0.08 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad); ax.set_xlim(*a.xlim)
            hw = np.r_[C["h"][w], Vh[w]]; axs[0, j].set_ylim(hw.min() - 0.03, hw.max() + 0.03)
            print(f"  window {a.xlim}: rms raw CLS {C['dpx'][w].std():.4f} VOF {Vd[w].std():.4f}; rel L2 raw "
                  f"{np.linalg.norm(Vd[w] - C['dpx'][w]) / np.linalg.norm(C['dpx'][w]):.3f}, smoothed "
                  f"{np.linalg.norm(Vds[w] - C['dpxs'][w]) / np.linalg.norm(C['dpxs'][w]):.3f}")
        else:
            lim = 4 * max(np.abs(C["dpxs"]).max(), np.abs(Vds).max(), np.percentile(np.abs(Vd), 99))
            ax.set_ylim(-lim, lim); ax.set_xlim(C["x"][0], C["x"][-1])
        ax.set_xlabel("x"); ax.set_ylabel(r"$\Delta P_x$")
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

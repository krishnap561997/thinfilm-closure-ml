"""Unfiltered version of sum_vs_lumped_dns.png (same states and windows): no Gaussian on any term or on d_t q.
Left: x-derivatives as in the extraction pipeline (Savitzky-Golay for h, q, M; 4th-order differences for I_p).
Right: 4th-order central differences for everything (no smoothing at all).
    python scripts/burst/sum_vs_lumped_raw.py OUT.png
"""
import glob, sys
from pathlib import Path
import h5py
import numpy as np
from scipy.signal import savgol_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sum_vs_lumped_dns import STEP, blocks, scalar, trapezoid, first_derivative_x as d1, sg_dx  # noqa: E402
from extract_closure_terms import sg_derivatives  # noqa: E402

CASES = ("Re120_Ca0_010_theta90", "Re040_Ca0_010_theta90", "Re010_Ca0_010_theta45", "Re020_Ca0_005_theta6_4")


def terms(g, mode):
    """(RHS_Lav, S_sum) at one state."""
    x = g["x"][:]; dx = x[1] - x[0]; Re, Ca, b = (scalar(g[f"parameters/{k}"]) for k in ("Re", "Ca", "angle")); Lam = 3.0
    h, q, M, tw, Ipl, pl, ui = (g[k][:] for k in ("h", "q", "int_u2_dy", "dudy_wall", "int_pl_dy", "p_liq_interface", "u_interface_raw"))
    ML = q**2 / h + Lam**2 * h**5 / 45
    if mode == "sg":
        hx, hxx, hxxx = sg_derivatives(x, h, 3, min_poly=3); qxx = sg_derivatives(x, q, 2)[1]
        m, p, Mx = sg_dx(x, M); MLx = savgol_filter(ML, m, p, deriv=1, delta=dx); uix = sg_dx(x, ui)[2]
    else:
        hx = d1(x, h); hxx = d1(x, hx); hxxx = d1(x, hxx); qxx = d1(x, d1(x, q)); Mx, MLx, uix = d1(x, M), d1(x, ML), d1(x, ui)
    s = 1 + hx**2; kx = hxxx / s**1.5 - 3 * hx * hxx**2 / s**2.5
    PL = h * kx / (Re * Ca) - np.cos(b) * Lam / (Re * np.sin(b)) * h * hx + qxx / Re
    TL = 3 * q / (Re * h**2) - Lam**2 * h**4 * hx / 15
    Ip = d1(x, Ipl) - pl * d1(x, h); dD = -(2 * hx * uix + hxx * ui) / Re
    return -MLx + PL - TL + qxx / Re + Lam * h / Re, (Mx - MLx) + (tw / Re - TL) - (-Ip - PL) - dD


fig, ax = plt.subplots(4, 2, figsize=(15, 11), constrained_layout=True)
for i, c in enumerate(CASES):
    runs = sorted(glob.glob(str(STEP / c / "run_t*"))); bl = [b for b in blocks(Path(runs[len(runs) // 2])) if len(b) >= 11][0]
    G = [h5py.File(f) for f in bl]; x = G[0]["x"][:]; T = np.array([scalar(g["parameters/time"]) for g in G]); Q = np.array([g["q"][:] for g in G]); k = len(bl) // 2
    m = (x > 50) & (x < 0.95 * (x[-1] + (x[1] - x[0]) / 2)); h = G[k]["h"][:]
    x0 = x[np.argmax(np.where((x > 300) & (x < 700), h, 0))]; s = abs(x - x0) < 40
    dq1 = (Q[k] - Q[k - 1]) / (T[k] - T[k - 1]); dqe = (Q[-1] - Q[0]) / (T[-1] - T[0])
    for j, mode in enumerate(("sg", "fd")):
        W = np.array([terms(g, mode) for g in G]); one = 0.5 * (W[k] + W[k - 1]); e = trapezoid(W, T, axis=0) / (T[-1] - T[0])
        L1, L, S = one[0] - dq1, e[0] - dqe, e[1]; r = lambda v: np.sqrt(np.mean(v[m]**2))  # noqa: E731
        print(f"{c} {mode}: rms lump1 {r(L1):.4f} lump11 {r(L):.4f} sum {r(S):.4f} | diff/lump one {r(L1 - one[1]) / r(L1):.3f} e2e {r(L - S) / r(L):.3f} | diff rms one {r(L1 - one[1]):.4f} e2e {r(L - S):.4f}")
        a = ax[i, j]; a.plot(x[s], L1[s], color="0.7", lw=1, label=r"lumped, one-step $\partial_t q$"); a.plot(x[s], L[s], "k", lw=1.2, label=r"lumped, 11-step $\partial_t q$")
        a.plot(x[s], S[s], "C3--", lw=1, label="sum of the four terms")
        v = np.r_[L[s], S[s]]; pad = 0.1 * np.ptp(v); a.set_ylim(v.min() - pad, v.max() + pad)
        a.set_title(c + ("  (Savitzky-Golay derivatives, as extracted)" if mode == "sg" else "  (plain finite differences)"), fontsize=9); a.set_ylabel("$S$")
ax[0, 0].legend(fontsize=8, frameon=False); [a.set_xlabel("$x/h_N$") for a in ax[-1]]
fig.savefig(sys.argv[1], dpi=150)

#!/usr/bin/env python3
"""Despiking ΔP_x, step 1: what are the short spikes in the DNS liquid-pressure integral?

I_p = ∂x ∫_0^h p_l dz - p_l(h) h_x (method b, the pressure part of ΔP_x v2). The spikes sit at
λ ≈ 4-7 h_N in the near-flat (linear) film, so the test signal is the band-pass
B = G_0.5(I_p) - G_2(I_p) (Gaussian widths in h_N). Two hypotheses:

(H1) extraction: the number of fully liquid cells used for p_l (centres <= h - 1.5Δ) changes from column
     to column where floor(h/Δ) jumps, and I_p jumps with it. Tested by
       - rms(B) in columns within W cells of a jump in floor(h/Δ) against rms(B) elsewhere,
       - the fraction of spike points (|B| > 5 robust σ) near a jump against the fraction of all points,
       - rms(B) in bins of the interface phase frac(h/Δ).
(H2) flicker: spikes that decorrelate within one output interval (0.01) are numerical; physical short
     waves advect (c ≈ 3) and stay correlated over ~1 time unit. Tested on the dense-profile runs by the
     lagged correlation of B (best spatial shift within advection range), with band-passed h as reference.

Data: mesh study (Re120 Ca0.01 β45 10 Hz, L800, levels 14/15, 11 snapshots t 550-650, linear x 20-130),
dense profiles (4 broadband cases, 1000 profiles, Δt 0.01; linear region 20 < x < x_lin, A_LIN 0.05).

    python scripts/dpx_despike/spike_diag.py --out docs/results/figures/dpx-despike
"""
import argparse, glob, os
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = os.environ["THINFILM_DATA"]
CD = os.path.join(DATA, "BasC/DNS/param_space/ClosureData/dpx_diagnostics")
DENSE = os.path.join(DATA, "BasC/DNS/dense")
RUNS = ["Re010_Ca0_010_theta45/run_t1500_budget", "Re020_Ca0_010_theta45/run_t1500_budget",
        "Re040_Ca0_002_theta45/run_t1050_budget", "Re120_Ca0_010_theta45/run_t1500_budget"]
X_IN, A_LIN, NSIG = 20.0, 0.05, 5.0
LAGS = [1, 2, 5, 10, 20, 50, 100]


def G(a, s, dx):
    return gaussian_filter1d(a, s / dx, axis=-1, mode="nearest")


def bandpass(a, dx):
    return G(a, 0.5, dx) - G(a, 2.0, dx)


def rsig(v):
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def jump_dist(h, D):
    """Distance (cells) of every column to the nearest change of floor(h/Δ); h: (nt, nx)."""
    n = np.floor(h / D)
    out = np.empty_like(h)
    idx = np.arange(h.shape[1])
    for i in range(h.shape[0]):
        j = np.concatenate([[-1e9], np.where(np.diff(n[i]) != 0)[0] + 0.5, [1e9]])
        k = np.searchsorted(j, idx)
        out[i] = np.minimum(idx - j[k - 1], j[k] - idx)
    return out


def h1_stats(h, B, D, m, W):
    """Extraction test in the linear columns m. Returns dict."""
    Bm, dist = B[:, m], jump_dist(h, D)[:, m]
    near = dist <= W
    s = rsig(Bm.ravel()); spk = np.abs(Bm) > NSIG * s
    ph = np.mod(h[:, m] / D, 1.0)
    bins = np.minimum((ph * 10).astype(int), 9)
    rms_ph = [np.sqrt(np.mean(Bm[bins == b] ** 2)) if (bins == b).any() else np.nan for b in range(10)]
    return dict(rms_near=np.sqrt(np.mean(Bm[near] ** 2)), rms_far=np.sqrt(np.mean(Bm[~near] ** 2)),
                f_near_all=near.mean(), f_near_spk=near[spk].mean() if spk.any() else np.nan,
                f_spk=spk.mean(), rms_phase=np.array(rms_ph), rsig=s)


def lag_corr(A, m, dx, dt, c=3.0):
    """Mean over start frames of max over shifts of corr(A[n, m], A[n+L, m+s])."""
    out = []
    i0, i1 = np.where(m)[0][[0, -1]]
    for L in LAGS:
        smax = int(np.ceil((c * L * dt + 0.5) / dx))
        best = []
        for n in range(0, A.shape[0] - L, max(1, (A.shape[0] - L) // 40)):
            a = A[n, i0:i1]; a = (a - a.mean()) / (a.std() + 1e-30)
            cs = []
            for s in range(-smax // 2, smax + 1, max(1, smax // 20)):   # waves move downstream: favour s > 0
                lo, hi = i0 + s, i1 + s
                if lo < 0 or hi > A.shape[1]: continue
                b = A[n + L, lo:hi]; b = (b - b.mean()) / (b.std() + 1e-30)
                cs.append(np.mean(a * b))
            best.append(max(cs))
        out.append(np.mean(best))
    return np.array(out)


def x_lin_of(x, h, dx):
    a = uniform_filter1d(np.sqrt(np.mean((h - h.mean(0)) ** 2, axis=0)), int(round(5 / dx)))
    over = (a > A_LIN) & (x > X_IN)
    return x[np.argmax(over)] if over.any() else 0.95 * x[-1]


def load_dense(run):
    fs = sorted(glob.glob(os.path.join(DENSE, run, "profiles", "profile_*.h5")))
    with h5py.File(fs[0]) as f:
        x = f["x"][:]
    H, IP = np.empty((len(fs), len(x))), np.empty((len(fs), len(x)))
    for i, fn in enumerate(fs):
        with h5py.File(fn) as f:
            h, pl, ph = f["h"][:], f["int_pl_dy"][:], f["p_liq_interface"][:]
        dx = x[1] - x[0]
        H[i] = h; IP[i] = np.gradient(pl, dx) - ph * np.gradient(h, dx)
    return x, H, IP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/figures/dpx-despike")
    ap.add_argument("--W", type=float, default=0.5, help="'near a jump' half-width in h_N")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, snaps, lagc = [], [], {}

    for lev in (14, 15):
        with h5py.File(os.path.join(CD, f"mono_L{lev}_fields.h5")) as f:
            x, h, ip = f["x"][:], f["h"][:].T, f["Ip_b"][:].T
        dx = x[1] - x[0]; m = (x > X_IN) & (x < 130.0)
        B = bandpass(ip, dx)
        r = h1_stats(h, B, dx, m, a.W / dx); r.update(name=f"mono L{lev}", We=1.2, x_lin=130.0, dx=dx)
        rows.append(r); snaps.append((r["name"], x, h[5], B[5], dx, m))

    for run in RUNS:
        x, h, ip = load_dense(run)
        dx = x[1] - x[0]; case = run.split("/")[0]
        Re, Ca = int(case[2:5]), float(case[8:13].replace("_", "."))
        xl = x_lin_of(x, h, dx); m = (x > X_IN) & (x < xl)
        B = bandpass(ip, dx)
        r = h1_stats(h, B, dx, m, a.W / dx); r.update(name=case, We=Re * Ca, x_lin=xl, dx=dx)
        rows.append(r); snaps.append((case, x, h[500], B[500], dx, m))
        lagc[case] = (lag_corr(B, m, dx, 0.01), lag_corr(bandpass(h, dx), m, dx, 0.01))
        mnl = (x > xl) & (x < 0.9 * x[-1])
        if mnl.sum() > 100:
            lagc[case + " (nonlin)"] = (lag_corr(B, mnl, dx, 0.01), lag_corr(bandpass(h, dx), mnl, dx, 0.01))

    print(f"H1 (extraction): near = within {a.W} h_N of a jump in floor(h/Δ); spikes |B| > {NSIG} robust σ")
    print(f"{'dataset':24s} {'We':>5s} {'x_lin':>6s} {'rms near/far':>12s} {'f_near all':>10s} {'f_near spk':>10s} {'f_spk':>7s}")
    for r in rows:
        print(f"{r['name']:24s} {r['We']:5.2f} {r['x_lin']:6.0f} {r['rms_near'] / r['rms_far']:12.2f} "
              f"{r['f_near_all']:10.3f} {r['f_near_spk']:10.3f} {r['f_spk']:7.4f}")
    print("rms(B) by interface phase frac(h/Δ), 10 bins, relative to the mean:")
    for r in rows:
        p = r["rms_phase"]; print(f"  {r['name']:24s} " + " ".join(f"{v:4.2f}" for v in p / np.nanmean(p)))
    print("H2 (flicker): lagged correlation of B (and of band-passed h), lags " + " ".join(f"{L * 0.01:g}" for L in LAGS))
    for k, (cb, chh) in lagc.items():
        print(f"  {k:34s} B: " + " ".join(f"{v:5.2f}" for v in cb) + "   h: " + " ".join(f"{v:5.2f}" for v in chh))

    fig, ax = plt.subplots(len(snaps), 1, figsize=(10, 2.0 * len(snaps)), squeeze=False)
    for i, (name, x, h, B, dx, m) in enumerate(snaps):
        A = ax[i, 0]; xm = x[m]
        A.plot(xm, B[m], lw=0.7, color="#E4572E")
        j = xm[np.where(np.diff(np.floor(h[m] / dx)) != 0)[0]]
        for xj in j: A.axvline(xj, color="0.6", lw=0.4, zorder=0)
        A2 = A.twinx(); A2.plot(xm, h[m], color="#0B3C5D", lw=0.8)
        A.set_title(f"{name}: band-passed I_p (red), h (navy), jumps of floor(h/Δ) (grey)", fontsize=8)
    ax[-1, 0].set_xlabel("x")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "spike_vs_jumps.png"), dpi=130)
    fig, A = plt.subplots(figsize=(6, 4))
    for k, (cb, chh) in lagc.items():
        l, = A.plot(np.array(LAGS) * 0.01, cb, "o-", label=k)
        A.plot(np.array(LAGS) * 0.01, chh, "--", color=l.get_color(), lw=0.8)
    A.set_xscale("log"); A.set_xlabel("lag"); A.set_ylabel("correlation (best shift)")
    A.set_title("B = band-passed I_p (solid), band-passed h (dashed)", fontsize=9); A.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "spike_persistence.png"), dpi=130)
    print("figures:", a.out)


if __name__ == "__main__":
    main()

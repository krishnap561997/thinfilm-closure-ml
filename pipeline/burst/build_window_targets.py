#!/usr/bin/env python3
"""Window and one-step lumped-residual targets from burst profiles (docs/plans/lumped-burst-plan.md, task 3).

For each burst (dns/production/setup_burst_runs.py) with all NPROF profiles, on the ROM grid (dx = L/N ≈ 0.2,
conservative restriction, check_momentum_budget.rom_rhs_q = the lavalle-cpp q-RHS, as data.lumped_target):

  window    Y   = G_w * [ (∫ RHS_ROM dτ - (q(τ_last) - q(τ_first))) / (τ_last - τ_first) ]
                  trapezoid over the profile times τ_k (T0+0.01 … T0+1.00, 2Δ = 0.99); the model side is
                  Σ_k wts_k S_θ(u(τ_k)) with the stored trapezoid weights wts (Σ wts = 1).
  one-step  S1_k = G_w * [ ½(RHS_ROM(τ_k) + RHS_ROM(τ_k - dt_k)) - (q - q_m)/dt_k ]
                  the 2D-record lumped target, from each profile's (t, t - dt) pair; the model side is
                  S_θ(u(τ_k)) (an O(dt) offset in time against the centred target, dt ≈ 0.001–0.003).

G_w: Gaussian of standard deviation w = 0.5 h_N on the ROM grid (data.LUMPED_W), then linear interpolation to the
training points (x0 < x < 0.95 L, every STRIDE-th DNS cell, as data._load_raw). The capillary variable uses the
closure-file h_x (Savitzky–Golay, sg_derivatives), as data.lumped_target.

Network inputs at every profile and training point: raw h, q and the D_G(σ) derivatives h_x, q_x, h_xx
(scipy gaussian_filter1d, mode nearest, truncate 4 = cache v2 / ROM operator, *without* the c0 correction:
the loader subtracts c0 h as data.load_case does) for each σ in SIGMAS.

Output: $THINFILM_STORE/codes/ml-models/structured_closure/data/burst/<tag>/<case>.npz with
  x (nx,), T0 (nb,), tau (nb, nk), wts (nb, nk), dt (nb, nk), Y (nb, nx), S1 (nb, nk, nx),
  h, q (nb, nk, nx), h_x_s<σ>, q_x_s<σ>, h_xx_s<σ> (nb, nk, nx), Re, Ca, beta (scalars); float32.

    python pipeline/burst/build_window_targets.py [--cases a,b] [--times 1000] [--check]
--check prints, per case, rms(Y), rms(S1), corr(Y, mean_k S1) and corr(S1 at T0+0.01, 2D-record lumped
target at T0) where the 2D record has t = T0.
"""
import argparse
import glob
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline/extract_closures"))
sys.path.insert(0, str(ROOT / "ml/structured_closure"))
from check_momentum_budget import restrict, rom_rhs_q, with_ghosts  # noqa: E402
from extract_closure_terms import sg_derivatives  # noqa: E402
import data as D  # noqa: E402

BURST = Path(os.environ["THINFILM_DATA"]) / "BasC/DNS/burst"
NPROF = 100
SIGMAS = (0.5, 0.25)
BURST_EXCLUDE = {"Re080_Ca0_010_theta45"}     # as dns/production/setup_burst_runs.py (decisions.md, 7 Dec)


def out_dir(w, x0, stride):
    return Path(D.BASE) / "data" / "burst" / (f"w{w:g}_x{x0:g}_st{stride}".replace(".", "p"))


def complete_runs(case, times=None):
    runs = []
    for r in sorted(glob.glob(str(BURST / case / "run_t*"))):
        T0 = int(r.rsplit("run_t", 1)[1])
        if times and T0 not in times:
            continue
        pr = sorted(glob.glob(r + "/profiles/profile_*.h5"))
        if len(pr) == NPROF and time.time() - os.path.getmtime(pr[-1]) > 120:
            runs.append((T0, pr))
    return runs


def build_case(case, times, w, x0, stride):
    runs = complete_runs(case, times)
    return build_runs(runs, w, x0, stride) if runs else None


def build_runs(runs, w, x0, stride, rhs=False):
    """Targets for runs = [(T0, [profile files])], all with the same number of profiles. rhs=True (delta_qoi.py)
    also returns Rs, Qs (nb, nk, nx): G_w * RHS_ROM and G_w * q on the ROM grid at the training points, from which
    the window target of any sub-window follows (Y is linear in them), and allows profiles with time_minus == time
    (pre-fix dense runs; S1 is NaN there)."""
    with h5py.File(runs[0][1][0]) as f:
        x = f["x"][:]
        p = f["parameters"]
        P = {"Re": float(p["Re"][()].squeeze()), "Ca": float(p["Ca"][()].squeeze()),
             "angle": float(p["angle"][()].squeeze()), "Lambda": 3.0}
    We = P["Re"] * P["Ca"]
    dxd = float(x[1] - x[0]); L = float(x[-1] + 0.5 * dxd); N = int(round(L / 0.2)); dxR = L / N
    XR = (np.arange(N) + 0.5) * dxR
    ix = np.where((x > x0) & (x < x[0] + 0.95 * (x[-1] - x[0])))[0][::stride]
    nb, nk, nx = len(runs), len(runs[0][1]), len(ix)
    f32 = lambda *s: np.empty(s, np.float32)
    out = dict(x=x[ix].astype(np.float32), T0=np.array([r[0] for r in runs], np.float32),
               tau=np.empty((nb, nk)), wts=f32(nb, nk), dt=f32(nb, nk), Y=f32(nb, nx), S1=f32(nb, nk, nx),
               h=f32(nb, nk, nx), q=f32(nb, nk, nx))
    for s in SIGMAS:
        for k in ("h_x", "q_x", "h_xx"):
            out[f"{k}_s{s:g}".replace(".", "p")] = f32(nb, nk, nx)
    if rhs:
        out["Rs"], out["Qs"] = f32(nb, nk, nx), f32(nb, nk, nx)
    smooth = lambda v: np.interp(x[ix], XR, gaussian_filter1d(v, w / dxR, mode="nearest"))

    def rhs_rom(h, q):
        hR, qR = restrict(x, h, N, L), restrict(x, q, N, L)
        hxR = restrict(x, sg_derivatives(x, h, 1, min_poly=3)[0], N, L)
        return rom_rhs_q(with_ghosts(hR), with_ghosts(qR), with_ghosts(np.sqrt(hR / We) * hxR), dxR, P)["total"], qR

    for b, (T0, profs) in enumerate(runs):
        R = np.empty((nk, N)); QR = np.empty((nk, N))
        for k, fn in enumerate(profs):
            with h5py.File(fn) as f:
                t, tm = (float(f["parameters"][n][()].squeeze()) for n in ("time", "time_minus"))
                h, q, hm, qm = (f[n][:].astype(np.float64) for n in ("h", "q", "h_m", "q_m"))
            dt = t - tm
            assert dt > 0 or rhs, f"{fn}: time_minus == time (pre-fix profile run?)"
            R[k], QR[k] = rhs_rom(h, q)
            out["tau"][b, k], out["dt"][b, k] = t, dt
            if dt > 0:
                Rm, QRm = rhs_rom(hm, qm)
                out["S1"][b, k] = smooth(0.5 * (R[k] + Rm) - (QR[k] - QRm) / dt)
            else:
                out["S1"][b, k] = np.nan
            if rhs:
                out["Rs"][b, k], out["Qs"][b, k] = smooth(R[k]), smooth(QR[k])
            out["h"][b, k], out["q"][b, k] = h[ix], q[ix]
            for s in SIGMAS:
                g = lambda v, m: gaussian_filter1d(v, s / dxd, order=m, mode="nearest")[ix] / dxd ** m
                sfx = f"_s{s:g}".replace(".", "p")
                out["h_x" + sfx][b, k], out["q_x" + sfx][b, k], out["h_xx" + sfx][b, k] = g(h, 1), g(q, 1), g(h, 2)
        tau = out["tau"][b]
        span = tau[-1] - tau[0]
        wk = np.zeros(nk); d = np.diff(tau); wk[:-1] += d / 2; wk[1:] += d / 2
        out["wts"][b] = wk / span
        out["Y"][b] = smooth((np.trapz(R, tau, axis=0) - (QR[-1] - QR[0])) / span)
    out["tau"] = out["tau"].astype(np.float64)
    out.update(Re=np.float32(P["Re"]), Ca=np.float32(P["Ca"]), beta=np.float32(P["angle"]))
    return out


def check(case, o, x0, stride):
    Y, S1 = o["Y"], o["S1"]
    c = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    s1w = np.einsum("bk,bkx->bx", o["wts"], S1)
    line = (f"{case:<24} nb={len(o['T0']):3d}  rms Y {np.sqrt(np.mean(Y**2)):.4f}  rms S1 {np.sqrt(np.mean(S1**2)):.4f}"
            f"  corr(Y, ΣwS1) {c(Y, s1w):.3f}  rms(Y-ΣwS1)/rms Y {np.sqrt(np.mean((Y - s1w)**2) / np.mean(Y**2)):.3f}")
    try:
        L = D.load_case(case, sigma=0.5, x0=x0, stride=stride, target="lumped")
        j = [int(np.argmin(np.abs(L["t"] - T))) for T in o["T0"]]
        m = [n for n, jj in enumerate(j) if abs(L["t"][jj] - o["T0"][n]) < 1e-3]
        if m:
            line += f"  corr(S1[T0+0.01], 2D lumped[T0]) {c(o['S1'][m, 0], L['S'][[j[n] for n in m]]):.3f}"
    except Exception as e:  # noqa: BLE001
        line += f"  (2D lumped n/a: {type(e).__name__})"
    print(line, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=None, help="comma-separated; default: every case with burst runs")
    ap.add_argument("--times", default=None, help="comma-separated T0 to use (default: all complete bursts)")
    ap.add_argument("--w", type=float, default=D.LUMPED_W)
    ap.add_argument("--x0", type=float, default=50.0)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    cases = a.cases.split(",") if a.cases else sorted(p.name for p in BURST.iterdir()
                                                      if p.is_dir() and p.name not in ("lists", "logs"))
    cases = [c for c in cases if c not in BURST_EXCLUDE]
    times = {int(t) for t in a.times.split(",")} if a.times else None
    od = out_dir(a.w, a.x0, a.stride); od.mkdir(parents=True, exist_ok=True)
    for case in cases:
        t0 = time.time()
        o = build_case(case, times, a.w, a.x0, a.stride)
        if o is None:
            print(f"{case}: no complete bursts"); continue
        np.savez(od / f"{case}.npz", **o)
        print(f"{case}: {len(o['T0'])} bursts -> {od / (case + '.npz')} ({time.time() - t0:.0f} s)", flush=True)
        if a.check:
            check(case, o, a.x0, a.stride)


if __name__ == "__main__":
    main()

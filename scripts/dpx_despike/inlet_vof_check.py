#!/usr/bin/env python
"""Compare a from-scratch inlet-outlet VOF + tension.h run (dns/tests/dpx_fix/filmflow0_vof.c) with
the CLS-VOF production run of the same case (docs/plans/dpx-dns-fix-plan.md, inlet-outlet check).

Per snapshot time present in both runs: h(x) = sum_y f dy, then
  hmax, hmin, rms(h - <h>) on the wavy part (x_lin < x < L - 20), x_lin (rms over a 20-unit window > 0.05),
  humps   = peaks with prominence > 0.2 (solitary-like humps),
  ripples = minima of prominence > 0.01 within 15 units downstream of each hump crest, per hump
            (the capillary ripples ahead of the front),
  VOF vs CLS rel L2 of h - 1 (pointwise, only meaningful before the noise-driven waves decorrelate).
Also checks that the inlet forcing signals agree.

  python inlet_vof_check.py --cls DIR --vof DIR [--times 0:500:10] [--every 1]
"""
import argparse, os, sys
from pathlib import Path
import numpy as np
import h5py
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline/extract_closures"))
from extract_closure_terms import build_cartesian_cell_grid, compute_cell_centers, get_param, scalar_to_matrix  # noqa: E402


def grid(path):
    with h5py.File(path) as F:
        xm, ym, idx = build_cartesian_cell_grid(compute_cell_centers(F["Geometry/Points"][...], F["Topology"][...]))
    return xm, ym, idx


def height(path, idx, shape, dy):
    with h5py.File(path) as F:
        f = scalar_to_matrix(F["Cells/f"][...], idx, shape)
        t = get_param(F, "time")
    return np.clip(f, 0, 1).sum(0) * dy, float(t)


def waves(x, h, L):
    dx = x[1] - x[0]
    rms = np.sqrt(uniform_filter1d((h - 1.0) ** 2, max(1, int(20 / dx))))
    above = np.nonzero(rms > 0.05)[0]
    xl = x[above[0]] if above.size else np.nan
    m = (x > (xl if np.isfinite(xl) else L)) & (x < L - 20)
    if m.sum() < 10:
        return dict(xlin=xl, hmax=np.nan, hmin=np.nan, rms=np.nan, humps=0, rip=np.nan)
    hw, xw = h[m], x[m]
    pk, _ = find_peaks(hw, prominence=0.2)
    mn, _ = find_peaks(-hw, prominence=0.01)
    rip = [np.sum((xw[mn] > xw[p]) & (xw[mn] < xw[p] + 15)) for p in pk]
    return dict(xlin=xl, hmax=hw.max(), hmin=hw.min(), rms=np.std(hw), humps=len(pk),
                rip=np.mean(rip) if rip else np.nan)


def inlet(path):
    a = np.loadtxt(path, usecols=(0, 1))
    _, k = np.unique(a[:, 0], return_index=True)
    return a[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True); ap.add_argument("--vof", required=True)
    ap.add_argument("--times", default="0:2000:10"); ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    C, V = Path(a.cls), Path(a.vof)

    if (C / "inlet_signal.dat").is_file() and (V / "inlet_signal.dat").is_file():
        ic, iv = inlet(C / "inlet_signal.dat"), inlet(V / "inlet_signal.dat")
        tm = min(ic[-1, 0], iv[-1, 0]); s = ic[:, 0] <= tm
        d = np.abs(np.interp(ic[s, 0], iv[:, 0], iv[:, 1]) - ic[s, 1])
        print(f"inlet F: common t <= {tm:.3f}, max|dF| {d.max():.2e} (rms F {ic[s, 1].std():.3e})")

    t0, t1, dt = (float(v) for v in a.times.split(":"))
    T = [t for t in np.arange(t0, t1 + 0.5 * dt, dt)
         if (C / f"output/snapshot_{int(round(t)):06d}.h5").is_file()
         and (V / f"output/snapshot_{int(round(t)):06d}.h5").is_file()][::a.every]
    if not T:
        raise SystemExit("no common snapshots")
    xm, ym, idx = grid(V / f"output/snapshot_{int(round(T[0])):06d}.h5")
    shape = xm.shape; x = xm[0]; dy = ym[1, 0] - ym[0, 0]; L = x[-1] + 0.5 * (x[1] - x[0])
    xc, yc, idc = grid(C / f"output/snapshot_{int(round(T[0])):06d}.h5")
    if xc.shape != shape:
        raise SystemExit(f"grid mismatch {xc.shape} vs {shape}")
    print(f"nx={x.size} ny={shape[0]} dx={x[1]-x[0]:.4g} L={L:g}; {len(T)} common times {T[0]:g}..{T[-1]:g}")
    print(f"{'t':>6} | {'xlin':>6} {'hmax':>6} {'hmin':>6} {'rms':>6} {'hump':>4} {'rip':>4} | CLS"
          f" | {'xlin':>6} {'hmax':>6} {'hmin':>6} {'rms':>6} {'hump':>4} {'rip':>4} | VOF | relL2")
    for t in T:
        n = f"output/snapshot_{int(round(t)):06d}.h5"
        hc, _ = height(C / n, idc, shape, dy); hv, tv = height(V / n, idx, shape, dy)
        wc, wv = waves(x, hc, L), waves(x, hv, L)
        rl = np.linalg.norm(hv - hc) / max(np.linalg.norm(hc - 1.0), 1e-12)
        fmt = lambda w: (f"{w['xlin']:6.1f} {w['hmax']:6.3f} {w['hmin']:6.3f} {w['rms']:6.3f} "
                         f"{w['humps']:4d} {w['rip']:4.1f}")
        print(f"{t:6.0f} | {fmt(wc)} |     | {fmt(wv)} |     | {rl:.3f}", flush=True)


if __name__ == "__main__":
    main()

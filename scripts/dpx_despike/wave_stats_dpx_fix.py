#!/usr/bin/env python3
"""Stage 1 physics check of a dpx-fix variant run against the base run from the same dump: wave statistics
(ml/structured_closure/broadband.py stats: mean, std, skewness, main-crest mean/p90, wavelength) over
t0 <= t <= t1 (profiles every --every), Wasserstein-1 PDF distance / std h, and the pointwise h difference
relative to std(h) at a few times (both runs start from the same state, so this measures drift).

    python wave_stats_dpx_fix.py BASE_RUN VARIANT_RUN [--t0 1502] [--t1 1510] [--every 0.1]
"""
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import h5py

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/structured_closure"))
import broadband as BB  # noqa: E402


def load(run, t0, t1, every):
    T, H = [], []
    for fn in sorted(glob.glob(os.path.join(run, "profiles", "profile_*.h5"))):
        t = float(os.path.basename(fn)[8:-3])
        k = (t - t0) / every
        if t0 - 1e-6 <= t <= t1 + 1e-6 and abs(k - round(k)) < 1e-3:
            with h5py.File(fn) as g:
                x = g["x"][:]; H.append(g["h"][:]); T.append(t)
    return x, np.array(T), np.array(H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("variant")
    ap.add_argument("--t0", type=float, default=1502.0); ap.add_argument("--t1", type=float, default=1510.0)
    ap.add_argument("--every", type=float, default=0.1)
    a = ap.parse_args()
    x, Tb, Hb = load(a.base, a.t0, a.t1, a.every)
    _, Tv, Hv = load(a.variant, a.t0, a.t1, a.every)
    common = np.intersect1d(np.round(Tb, 4), np.round(Tv, 4))
    Hb = Hb[np.isin(np.round(Tb, 4), common)]; Hv = Hv[np.isin(np.round(Tv, 4), common)]
    print(f"{len(common)} common profiles, t {common[0]:g}-{common[-1]:g}; x {BB.X0:g}-{BB.X1:g}")
    sb, sv = BB.stats(x, Hb), BB.stats(x, Hv)
    keys = ["mean", "std", "skew", "ncrest", "crest_mean", "crest_p90", "wavelength"]
    print(f"{'':12s} {'base':>10s} {'variant':>10s} {'rel diff':>9s}")
    for k in keys:
        print(f"{k:12s} {sb[k]:10.4f} {sv[k]:10.4f} {(sv[k] - sb[k]) / abs(sb[k]):9.4f}")
    print(f"PDF distance (W1 / std h): {BB.wasserstein(sv['values'], sb['values']) / sb['std']:.4f}")
    env = np.sqrt(np.mean((sv["env"] - sb["env"]) ** 2)) / sb["env"].mean()
    print(f"envelope error: {env:.4f}")
    m = (x > BB.X0) & (x < BB.X1)
    for t in common[:: max(1, len(common) // 5)].tolist() + [common[-1]]:
        i = int(np.where(common == t)[0][0])
        d = Hv[i, m] - Hb[i, m]
        print(f"  t {t:8.2f}: rms(h_var - h_base)/std(h) {np.sqrt(np.mean(d ** 2)) / Hb[i, m].std():.4f}, "
              f"max|dh| {np.abs(d).max():.4f}")


if __name__ == "__main__":
    main()

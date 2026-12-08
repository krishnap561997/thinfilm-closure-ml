#!/usr/bin/env python3
"""Do the waves overgrow before a broadband ROM run crashes?  Wave amplitude in time windows from t = 0 up to the
crash, for the crashed run against the DNS of the same case and against reference ROM runs of the same case
(default: the run's _sg twin, plain Lavalle). The inlet realisations differ, so only statistics are compared.

Per window (width --dt) and source, over 20 < x < 760:
  max     99.9th percentile of h          min   0.1st percentile of h
  std     std of h                         crest 90th percentile of the main-crest heights (prominence >= std h)
A run that is still being written is read without HDF5 file locking (the last window may be incomplete).

    LD_LIBRARY_PATH=$THINFILM_ENV/lib python scripts/structured-closure/crash_amplitude.py <broadband run dir> [...]
        [--ref lavalle _sg mlp_lumped_s0.5_L10_seed0] [--dt 100]
--ref entries: a closure name (rom/broadband/<name>/<case>), or "_sg" for the run's own safeguarded twin.
"""
import argparse
import os
import sys

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(ROOT, "ml/structured_closure"))
import broadband as BB  # noqa: E402

X0, X1 = BB.X0, BB.X1


def window_stats(H):
    v = H.ravel()
    if v.size == 0 or not np.all(np.isfinite(v)):
        v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    s = v.std()
    crests = np.concatenate([r[find_peaks(r, prominence=max(s, 1e-6))[0]] for r in H])
    return dict(max=np.percentile(v, 99.9), min=np.percentile(v, 0.1), std=s,
                crest=np.percentile(crests, 90) if len(crests) else np.nan)


def load(d):
    fn = os.path.join(d, "thinfilm_training_data.h5")
    if not os.path.exists(fn):
        return None
    try:
        with h5py.File(fn, "r") as f:
            t, x, h = f["time"][:].ravel(), f["x"][:].ravel(), f["h"][:]
    except (OSError, KeyError):
        return None
    n = min(len(t), h.shape[0])
    m = (x > X0) & (x < X1)
    return t[:n], h[:n][:, m]


def load_dns(case):
    with h5py.File(os.path.join(BB.CLOSURE_DATA, f"thinfilm_closure_data_{case}.h5")) as f:
        t, x, h = f["t"][:].ravel(), f["x"][:].ravel(), f["h"][:]
    m = (x > X0) & (x < X1)
    return t, h[m].T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref", nargs="*", default=["_sg", "lavalle"])
    ap.add_argument("--dt", type=float, default=100.0)
    a = ap.parse_args()
    for run in a.runs:
        run = run.rstrip("/")
        case, clos = os.path.basename(run), os.path.basename(os.path.dirname(run))
        src = {"DNS": load_dns(case), "crashed": load(run)}
        for r in a.ref:
            name = clos + "_sg" if r == "_sg" else r
            src[r] = load(os.path.join(BB.OUT, name, case))
        src = {k: v for k, v in src.items() if v is not None}
        tc = src["crashed"][0][-1]
        print(f"\n== {clos}/{case}: last output t = {tc:g}   (max / min / std / crest p90; DNS min over t >= 300: "
              f"{np.percentile(src['DNS'][1][src['DNS'][0] >= 300], 0.1):.3f})")
        print(f"{'window':>11} | " + " | ".join(f"{k:^27}" for k in src))
        edges = np.arange(0, tc + a.dt, a.dt)
        for t0, t1 in zip(edges[:-1], edges[1:]):
            cells = []
            for k, (t, H) in src.items():
                w = window_stats(H[(t > t0) & (t <= t1)])
                cells.append("            -              " if w is None else
                             f"{w['max']:5.2f} {w['min']:5.3f} {w['std']:5.3f} {w['crest']:5.2f}")
            print(f"{t0:5.0f}-{t1:<5.0f} | " + " | ".join(f"{c:^27}" for c in cells))


if __name__ == "__main__":
    main()

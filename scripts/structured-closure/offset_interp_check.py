"""Offset-input interpolation mismatch test for neighbourhood ("both"/"off") models.

Training builds h, q at x + a (a = +-1, 2, 3 h_N) by linear interpolation between training points, which are 8 DNS
cells (0.39 h_N) apart: a / dxs = 2.56, 5.12, 7.68 points. On the ROM grid (dx 0.2) the same offsets fall on cells.
This script evaluates a trained model on the training points twice: offsets as in training ("interp"), and offsets
from the full-resolution DNS ("exact", linear interpolation on the 0.049 grid, what the ROM sees up to its own
state). It prints per case the rms offset-input difference (/ std h) and the NRMSE of S both ways.

    python scripts/structured-closure/offset_interp_check.py RUN [RUN ...] [--cases C ...]
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ml", "structured_closure"))
import numpy as np, h5py, torch
import data as D, train as TR
from model import load_run

_orig = D.nbr_columns


def fine_shift(case, d, a, x0, t0, stride, key):
    """F(x + a) from the full DNS grid at the training points (linear on the fine grid); NaN outside."""
    with h5py.File(os.path.join(D.CACHE, f"{case}.h5")) as f:
        x, t = f["x"][:], f["t"][:]
        ix = np.where((x > x0) & (x < x[0] + 0.95 * (x[-1] - x[0])))[0][::stride]
        it = np.where(t >= t0 - 1e-9)[0]
        F = f[key][it[0]:it[-1] + 1][it - it[0]].astype(np.float64)
    s = a / float(x[1] - x[0]); i0 = int(np.floor(s)); w = s - i0
    j = ix + i0; ok = (j >= 0) & (j + 1 < F.shape[1])
    out = np.full((F.shape[0], len(ix)), np.nan, np.float32)
    out[:, ok] = ((1 - w) * F[:, j[ok]] + w * F[:, j[ok] + 1]).astype(np.float32)
    return out


def exact_columns(case, d, nbr, x0=50.0, t0=300.0, stride=8, sigma=0.5):
    cols = _orig(case, d, nbr, x0, t0, stride, sigma)
    if not D.nbr_has(nbr, "off"):
        return cols
    # offsets are the last 2 * len(NBR_OFFSETS) columns, order h_a, q_a per offset (as in nbr_columns)
    n_off = 2 * len(D.NBR_OFFSETS); base = len(cols) - n_off
    for j, a in enumerate(D.NBR_OFFSETS):
        for m, key in enumerate(("h", "q")):
            c_old = cols[base + 2 * j + m]; c_new = fine_shift(case, d, a, x0, t0, stride, key)
            c_new[~np.isfinite(c_old)] = np.nan          # same point set as training
            c_old[~np.isfinite(c_new)] = np.nan
            cols[base + 2 * j + m] = c_new
    return cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cases", nargs="*", default=None)
    a = ap.parse_args()
    dev, held = D.split()
    cases = a.cases or dev + held
    torch.set_num_threads(8)
    res = {}
    for rn in a.runs:
        m, cfg = load_run(os.path.join(D.BASE, "runs", rn), torch.float32)
        ns = argparse.Namespace(sigma=cfg.get("sigma", 0.5), x0=cfg.get("x0", 50.0), t0=cfg.get("t0", 300.0),
                                stride=cfg.get("stride", 8), target=cfg.get("target", "lumped"), nbr=cfg["nbr"])
        for c in cases:
            D.nbr_columns = _orig
            T1, C1, M1 = TR.build([c], ns, "cpu")
            D.nbr_columns = exact_columns
            T2, C2, M2 = TR.build([c], ns, "cpu")
            D.nbr_columns = _orig
            n1, n2 = len(T1["h"]), len(T2["h"])
            e1 = TR.evaluate(m, T1, C1, M1)[c]["nrmse"]; e2 = TR.evaluate(m, T2, C2, M2)[c]["nrmse"]
            dh = float("nan")
            if n1 == n2:
                n_off = 2 * len(D.NBR_OFFSETS); X1, X2 = T1["ex"][:, -n_off:], T2["ex"][:, -n_off:]
                dh = float((X1[:, 0::2] - X2[:, 0::2]).pow(2).mean().sqrt() / T1["h"].std())
            res.setdefault(c, []).append((e1, e2, dh, n1, n2))
            print(f"{rn:40s} {c:26s} {'held' if c in held else 'dev ':4s} NRMSE interp {e1:.3f} exact {e2:.3f} "
                  f"({e2 / e1 - 1:+.0%})  d_off/std_h {dh:.3f}  n {n1} {n2}", flush=True)
    print("\nseed mean:")
    for c, v in res.items():
        v = np.array(v)
        print(f"  {c:26s} {'held' if c in held else 'dev ':4s} interp {v[:, 0].mean():.3f} exact {v[:, 1].mean():.3f} "
              f"({v[:, 1].mean() / v[:, 0].mean() - 1:+.0%})  d_off/std_h {v[:, 2].mean():.3f}")


if __name__ == "__main__":
    main()

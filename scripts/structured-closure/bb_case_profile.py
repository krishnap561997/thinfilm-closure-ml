"""Downstream and time development of one broadband case, DNS against ROM closures (t >= t0).

Prints, per x-bin: mean h, std h, 99th-percentile h, min h; and, per time window over 300 < x < 760: mean, std,
99th-percentile and min h. Short summary only (no raw output).

  python scripts/structured-closure/bb_case_profile.py Re120_Ca0_020_theta90 lavalle mlp_..._seed3_sg2 ...
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ml", "structured_closure"))
import broadband as bb  # noqa: E402

T0 = 1000.0
XB = [20, 100, 200, 300, 400, 500, 600, 760]
TW = [1000, 1250, 1500, 1750, 2001]


def summ(t, x, H):
    H = np.asarray(H)
    xs = []
    for a, b in zip(XB[:-1], XB[1:]):
        v = H[:, (x >= a) & (x < b)].ravel()
        xs.append((v.mean(), v.std(), np.percentile(v, 99), v.min()))
    ts = []
    m = (x > 300) & (x < 760)
    for a, b in zip(TW[:-1], TW[1:]):
        k = (t >= a) & (t < b)
        v = H[k][:, m].ravel() if k.any() else np.array([np.nan])
        ts.append((v.mean(), v.std(), np.nanpercentile(v, 99), np.nanmin(v)))
    return xs, ts


def main():
    case, names = sys.argv[1], sys.argv[2:]
    res = {}
    x_ref = None
    for n in names:
        r = bb.load_rom(os.path.join(bb.OUT, n, case), T0)
        if r is None:
            print(n, "missing"); continue
        t, x, H = r
        res[n] = summ(t, x, H)
        if x_ref is None:
            x_ref = x
            td, HD = bb.load_dns(case, T0, x)
            res = {"DNS": summ(td, x, HD), **res}
    short = lambda n: n.replace("mlp_lumped_s0.5_L10_ext22_", "").replace("_sg2", "")
    print(f"{case}: per x-bin (mean / std / p99 / min of h, t >= {T0:g})")
    print(f"{'':16s}" + "".join(f"{f'x {a}-{b}':>24s}" for a, b in zip(XB[:-1], XB[1:])))
    for n, (xs, _) in res.items():
        print(f"{short(n):16s}" + "".join(f"  {m:.2f}/{s:.2f}/{p:.2f}/{mn:.2f}" for m, s, p, mn in xs))
    print(f"\nper time window, 300 < x < 760 (mean / std / p99 / min)")
    print(f"{'':16s}" + "".join(f"{f't {a}-{b}':>24s}" for a, b in zip(TW[:-1], TW[1:])))
    for n, (_, ts) in res.items():
        print(f"{short(n):16s}" + "".join(f"  {m:.2f}/{s:.2f}/{p:.2f}/{mn:.2f}" for m, s, p, mn in ts))


if __name__ == "__main__":
    main()

"""B.8 extended: do q_xx and h_xxx in the closure's linear part improve the OS fit?

Same fit as linear_targets.py (B.8), with two more terms:
    S_lin = a (xi - 3 eta) + b eta_x + c xi_x + d eta_xx [+ e xi_xx] [+ f eta_xxx]
In the augmented dispersion polynomial (k_aug) e adds -e*omega to the k^2 coefficient and f adds -i f to the k^4
coefficient (f acts like a correction of 1/We). Both vanish on a uniform film and are O(k^2) beyond d in the long-wave
expansion, so the D condition (c from a, b) is unchanged. A linear fit is the best any closure with these inputs can
do on the linear dispersion, so this bounds the linear gain of q_xx / h_xxx inputs.

Tags: {full, band} x {abcd, abcde, abcdf, abcdef}; errors as in B.8 (max |k_r rel. error|, max |k_i error| / max |k_i,OS|).
Writes $THINFILM_STORE/analysis/orr_sommerfeld/linear_targets_ext.csv; --summary prints medians per delta_lin bin.
Usage: python linear_targets_ext.py [--cases ...] [--ncpu N] | --summary
"""
import argparse, csv, math, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import os_solver as osv  # noqa: E402
from linear_targets import OUT, c_from_D  # noqa: E402

FORMS = {"abcd": (True, False, False), "abcde": (True, True, False), "abcdf": (True, False, True),
         "abcdef": (True, True, True)}


def k_aug_ext(omega, Re, Ca, cotb, a, b, c, d, e, f, k_ref):
    We, G = Re * Ca, -0.6 + 3 * cotb / Re
    r = np.roots([1j / We - 1j * f, -d, 2 * omega / Re + 1j * G + 1j * b - e * omega,
                  2j * omega + 1j * c * omega - 9 / Re - 3 * a, 3 * omega / Re + a * omega - 1j * omega ** 2])
    return r[np.argmin(np.abs(r - k_ref))]


def fit_case(row):
    case = row["case"]; Re, Ca, beta = float(row["Re"]), float(row["Ca"]), float(row["beta_deg"])
    cotb = 1 / math.tan(math.radians(beta)); t0 = time.time()
    out = dict(case=case, Re=Re, Ca=Ca, beta=beta, delta_lin=float(row["delta_lin"]))
    try:
        wc, wm = float(row["os_omega_c"]), float(row["os_omega_max"])
        bands = {"full": np.linspace(0.05, 0.95, 20) * wc, "band": np.linspace(0.05 * wc, min(2 * wm, 0.95 * wc), 20)}
        for bname, om in bands.items():
            K, _ = osv.spatial_curve(om, Re, Ca, cotb)
            kimax = np.max(np.abs(K.imag))

            def unpack(p, form):
                _, we, wf = FORMS[form]; p = list(p)
                a, b, d = p[0], p[1], p[2]; i = 3
                e = p[i] if we else 0.0; i += we
                f = p[i] if wf else 0.0
                return a, b, d, e, f

            def res(p, form):
                a, b, d, e, f = unpack(p, form); c = c_from_D(a, b, Re, cotb)
                ka = np.array([k_aug_ext(o, Re, Ca, cotb, a, b, c, d, e, f, kr) for o, kr in zip(om, K)])
                return np.r_[(ka.real - K.real) / K.real, (ka.imag - K.imag) / kimax]

            base = None
            for form, (_, we, wf) in FORMS.items():
                p0 = [0.0, 0.0, 0.0] if base is None else list(base)
                p0 += [0.0] * (we + wf)
                best = None
                for start in ([p0] if base is None else [p0, [0.0] * len(p0)]):   # from abcd and from zero
                    s = least_squares(res, start, args=(form,), x_scale="jac")
                    if best is None or s.cost < best.cost: best = s
                if form == "abcd": base = best.x[:3]
                a, b, d, e, f = unpack(best.x, form); r = res(best.x, form); t = f"{bname}_{form}"
                out.update({f"{t}_a": a, f"{t}_b": b, f"{t}_c": c_from_D(a, b, Re, cotb), f"{t}_d": d, f"{t}_e": e,
                            f"{t}_f": f, f"{t}_err_kr": np.max(np.abs(r[:20])), f"{t}_err_ki": np.max(np.abs(r[20:])),
                            f"{t}_rms": np.sqrt(np.mean(r ** 2))})
    except Exception as ex:
        out["error"] = f"{type(ex).__name__}: {ex}"[:200]
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def summary(fn):
    import pandas as pd
    d = pd.read_csv(fn)
    print(f"{len(d)} cases, errors {d['error'].notna().sum() if 'error' in d else 0}")
    bins = pd.cut(d.delta_lin, [0, 5, 15, 30, 70], labels=["<5", "5-15", "15-30", "30-70"])
    for bname in ("full", "band"):
        print(f"\n{bname} band: median growth error (max |dk_i| / max|k_i,OS|) per delta_lin bin; "
              f"cases < 0.10; median k_r error")
        print(f"{'form':8s} " + " ".join(f"{b:>7s}" for b in bins.cat.categories) + f" {'<0.10':>7s} {'k_r':>6s}")
        for form in FORMS:
            ki, kr = d[f"{bname}_{form}_err_ki"], d[f"{bname}_{form}_err_kr"]
            med = ki.groupby(bins, observed=False).median()
            print(f"{form:8s} " + " ".join(f"{v:7.3f}" for v in med) + f" {int((ki < 0.10).sum()):4d}/{len(d)} {kr.median():6.3f}")
        for form in ("abcdf", "abcdef"):
            f = d[f"{bname}_{form}_f"] * d.Re * d.Ca
            print(f"  {form}: f*We median {f.median():+.3f} (range {f.min():+.3f} to {f.max():+.3f}; f*We = 1 cancels capillarity)")
        e = d[f"{bname}_abcde_e"]
        print(f"  abcde: e median {e.median():+.3f} (range {e.min():+.3f} to {e.max():+.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--ncpu", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--summary", action="store_true")
    A = ap.parse_args()
    fn = os.path.join(OUT, "linear_targets_ext.csv" if not A.cases else "linear_targets_ext_subset.csv")
    if A.summary:
        summary(fn); sys.exit()
    rows = list(csv.DictReader(open(os.path.join(OUT, "case_table.csv"))))
    if A.cases:
        rows = [r for r in rows if r["case"] in A.cases]
    if A.ncpu > 1:
        with Pool(A.ncpu) as p:
            res = p.map(fit_case, rows, chunksize=1)
    else:
        res = [fit_case(r) for r in rows]
    keys = sorted({k for r in res for k in r}, key=lambda k: (k not in ("case", "Re", "Ca", "beta", "delta_lin"), k))
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in res:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{len(res)} cases, errors: {sum('error' in r for r in res)} -> {fn}")
    for r in res:
        if "error" in r:
            print("  ", r["case"], r["error"])

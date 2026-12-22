"""C3 (09-model-evaluation, Stage C): tail and capillary-ripple eigenvalues of a solitary wave, Chakraborty et al. (2014)
§3.3 criterion. Far from the hump a steady wave moving at speed c is a small perturbation of the Nusselt film,
h - 1 ~ exp(lambda xi), xi = x - c t. In the linear dispersion relation D(k, omega) = 0 that means k = -i lambda and
omega = k c: for each case the roots k of D(k, k c) = 0 at the DNS solitary speed c give
  lambda_1  real, > 0      back tail (xi -> -inf), length 1/lambda_1
  lambda_2,3 complex, Re<0 front capillary ripples (xi -> +inf), decay -Re lambda_2, wavenumber |Im lambda_2|.
Reference: Orr-Sommerfeld (os_solver.surface_det at complex k, real c). Models: Lavalle (cubic, closed form; also the
starting guesses) and each trained network's augmented dispersion relation (b3_neutral.Disp: losses.disp_F or
disp_general, the same linearisation as B3). c = 3 c_inf(Fr^-2) from Chakraborty's Table 2 (solitary.c2_ref).
Root following (decided 22 Dec): lambda_1 by Newton from the Lavalle root (OS) and by the homotopy
F_s = F_lav + s (F_model - F_lav), s: 0 -> 1 (models). The OS ripple root is followed in Ca from Ca/1e4 (where the
ripples are long and Lavalle is accurate) to the case's Ca. At our delta the OS ripples are mostly short
(|Im lambda_2| >> 1, e.g. lambda_2 ~ -9.6 + 45i at Re 120) and outside long-wave validity for every model, so the
ripple errors are scored only where |Im lambda_2^OS| <= RIPPLE_MAX (4); C3 ranks on the tail length 1/lambda_1.

    python scripts/paper/c3_tails.py [--extra RUN ...]
Writes $THINFILM_STORE/.../paper/scores/c3_tails.csv; prints per case the OS eigenvalues and per model the errors in
1/lambda_1, Re lambda_2, Im lambda_2, and the summary over the in-range cases.
"""
import argparse, math, os, sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.dirname(__file__))
from style import SC, ROOT
sys.path.insert(0, str(ROOT / "ml/structured_closure")); sys.path.insert(0, str(ROOT / "analysis/orr_sommerfeld"))
import os_solver as osv  # noqa: E402
import b3_neutral as B3  # noqa: E402
import data as D  # noqa: E402
from model import load_run  # noqa: E402
from solitary import c2_ref  # noqa: E402

OUT = SC / "paper/scores"
CASES = [(10, 0.01, 45), (20, 0.01, 45), (40, 0.002, 45), (40, 0.04, 45), (80, 0.005, 6.4), (80, 0.01, 90),
         (120, 0.01, 45), (120, 0.02, 90), (200, 0.01, 6.4), (250, 0.01, 45)]
MODELS = ([f"mlp_lumped_s0.5_L10_ext22_osfull_seed{k}" for k in range(5)] + [f"abl22_tgt_mxtw_osfull_seed{k}" for k in range(5)]
          + [f"abl22_tgt_mxtw_osfull_linqxx_seed{k}" for k in range(5)])


def lavalle_roots(Re, Ca, cotb, c):
    """Roots k of the Lavalle relation at omega = k c (k = 0 removed): cubic
    i/We k^3 + 2c/Re k^2 + i(G + 2c - c^2) k + (3c - 9)/Re = 0, G = -0.6 + 3 cotb / Re."""
    We, G = Re * Ca, -0.6 + 3.0 * cotb / Re
    return np.roots([1j / We, 2 * c / Re, 1j * (G + 2 * c - c * c), (3 * c - 9) / Re])


def newton(f, k0, tol=1e-11, maxit=60):
    k = complex(k0)
    for _ in range(maxit):
        h = 1e-6 * max(abs(k), 1e-3)
        fk = f(k); d = (f(k + h) - f(k - h)) / (2 * h)
        dk = -fk / d; k += dk
        if abs(dk) < tol * max(abs(k), 1e-3):
            return k
    return np.nan + 0j


RIPPLE_MAX = 4.0


def track(f, k0, s0, s1, ds0=0.05, rel=0.05, ds_min=1e-6):
    """Follow the root k(s) of f(k, s) from (k0, s0) to s1: linear predictor, Newton corrector, step halved when the
    corrected root is more than rel |k| from the prediction (branch jump), grown by 1.5 otherwise."""
    s, k, kp, sp = s0, complex(k0), None, None; ds = ds0 * np.sign(s1 - s0)
    while (s1 - s) * np.sign(ds) > 1e-12:
        st = s + ds if abs(ds) < abs(s1 - s) else s1
        pred = k if kp is None else k + (k - kp) * (st - s) / (s - sp)
        kn = newton(lambda kk: f(kk, st), pred)
        if np.isfinite(kn) and abs(kn - pred) < rel * max(abs(pred), 1e-3):
            kp, sp, k, s = k, s, kn, st; ds *= 1.5
        else:
            ds /= 2
            if abs(ds) < ds_min:
                return np.nan + 0j
    return k


def classify(ks):
    """lambda = i k: (lambda_1 real > 0, lambda_2 complex with Re < 0, Im > 0)."""
    lam = 1j * np.asarray(ks)
    real = [l for l in lam if np.isfinite(l) and abs(l.imag) < 1e-6 * max(abs(l), 1e-9) and l.real > 0]
    cplx = [l for l in lam if np.isfinite(l) and l.real < 0 and l.imag > 1e-8]
    l1 = min(real, key=lambda l: l.real).real if real else np.nan
    l2 = cplx[0] if cplx else np.nan + 0j
    return l1, l2


def model_F(name, Re, Ca, b):
    d = B3.Disp(name, Ca, b, Re)
    def F(k, c):
        kk = torch.tensor([k], dtype=torch.complex128)
        return complex(d.F(kk, kk * c)[0]) / k   # k = 0 removed
    return F


def case_rows(args):
    Re, Ca, b, models = args
    torch.set_num_threads(1)
    cotb = 0.0 if b == 90 else 1 / math.tan(math.radians(b)); fr2 = cotb / (3 * Re)
    c = 3 * c2_ref(fr2)[0]
    kl = lavalle_roots(Re, Ca, cotb, c)
    k1l = [k for k in kl if abs((1j * k).imag) < 1e-9 and (1j * k).real > 0][0]; k2l = max(kl, key=abs)
    ref = dict(Re=Re, Ca=Ca, beta=b, c=c, extrap=Re > 200 or Ca < 0.004)
    # OS: tail by Newton from Lavalle; ripple by continuation in ln Ca from Ca / 1e4
    k1o = newton(lambda k: osv.surface_det(c, k, Re, Ca, cotb), k1l)
    k0 = max(lavalle_roots(Re, Ca * 1e-4, cotb, c), key=abs)
    k2o = track(lambda k, s: osv.surface_det(c, k, Re, math.exp(s), cotb), k0, math.log(Ca * 1e-4), math.log(Ca))
    l2o = 1j * k2o
    if not (np.isfinite(l2o) and l2o.real < 0 and abs(l2o.imag) <= RIPPLE_MAX):
        l2o = np.nan + 0j
    rows = [dict(ref, model="OS", l1=(1j * k1o).real, l2r=l2o.real, l2i=abs(l2o.imag), ripple_scored=np.isfinite(l2o))]
    rows.append(dict(ref, model="lavalle", l1=(1j * k1l).real, l2r=(1j * k2l).real, l2i=abs((1j * k2l).imag)))
    Fl = model_F("lavalle", Re, Ca, b)
    for m in models:
        Fm = model_F(m, Re, Ca, b)
        H = lambda k, s: (1 - s) * Fl(k, c) + s * Fm(k, c)  # noqa: E731
        k1, k2 = track(H, k1l, 0.0, 1.0, ds0=0.1), track(H, k2l, 0.0, 1.0, ds0=0.1)
        rows.append(dict(ref, model=m, l1=(1j * k1).real, l2r=(1j * k2).real, l2i=abs((1j * k2).imag)))
    print(f"Re {Re} Ca {Ca} beta {b}: c {c:.3f}; OS lambda_1 {rows[0]['l1']:.4g}, lambda_2 {l2o:.4g}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--extra", nargs="*", default=[]); ap.add_argument("--ncpu", type=int, default=10)
    a = ap.parse_args()
    models = MODELS + a.extra
    for m in models:
        B3.MODEL_CACHE[m] = load_run(os.path.join(D.BASE, "runs", m)); B3.MODEL_CACHE[m][0].eval()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(a.ncpu, len(CASES))) as pool:
        rows = [r for rr in pool.map(case_rows, [(Re, Ca, b, models) for Re, Ca, b in CASES]) for r in rr]
    R = pd.DataFrame(rows)
    R["ripple_scored"] = R.groupby(["Re", "Ca", "beta"]).ripple_scored.transform(lambda v: bool(v.fillna(False).any()))
    O = R[R.model == "OS"].set_index(["Re", "Ca", "beta"])
    for col, f in (("e_tail", lambda r, o: (1 / r.l1) / (1 / o.l1) - 1), ("e_decay", lambda r, o: r.l2r / o.l2r - 1),
                   ("e_wave", lambda r, o: r.l2i / o.l2i - 1)):
        R[col] = [f(r, O.loc[(r.Re, r.Ca, r.beta)]) for _, r in R.iterrows()]
    OUT.mkdir(parents=True, exist_ok=True); R.to_csv(OUT / "c3_tails.csv", index=False)
    print("\nper case: OS values, then error (model / OS - 1) in tail length 1/l1, ripple decay -Re l2, ripple wavenumber Im l2")
    for (Re, Ca, b), g in R.groupby(["Re", "Ca", "beta"], sort=False):
        o = g[g.model == "OS"].iloc[0]
        print(f"\nRe {Re} Ca {Ca} beta {b} (c {o.c:.3f}{', extrapolation' if o.extrap else ''}): OS tail {1 / o.l1:.2f}, "
              f"decay {-o.l2r:.4f}, wavenumber {o.l2i:.4f}")
        for fam, pat in (("lavalle", "lavalle"), ("lumped", "lumped"), ("mxtw", "mxtw_osfull_seed"), ("linqxx", "linqxx")):
            G = g[g.model.str.contains(pat)]
            if len(G):
                print(f"   {fam:8s} tail {G.e_tail.min():+.3f}..{G.e_tail.max():+.3f}  decay {G.e_decay.min():+.3f}..{G.e_decay.max():+.3f}"
                      f"  wave {G.e_wave.min():+.3f}..{G.e_wave.max():+.3f}")
    I = R[~R.extrap & (R.model != "OS")]
    print(f"\nin-range summary: median (max) |tail-length error| over cases (ranks C3); ripple errors only at "
          f"{sorted(set(R[R.ripple_scored].Re))} (|Im lambda_2^OS| <= {RIPPLE_MAX}):")
    print(f"{'model':42s} {'tail med':>8s} {'tail max':>8s} {'decay':>7s} {'wave':>7s}")
    for m, g in I.groupby("model", sort=False):
        r = g[g.ripple_scored]
        print(f"{m:42s} {g.e_tail.abs().median():8.3f} {g.e_tail.abs().max():8.3f} "
              f"{r.e_decay.abs().median():7.3f} {r.e_wave.abs().median():7.3f}")


if __name__ == "__main__":
    main()

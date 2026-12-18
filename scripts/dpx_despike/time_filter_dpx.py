#!/usr/bin/env python3
"""ΔP_x despiking by time filtering (option 1), on the dense in-situ profiles (Δt 0.01, 1000 profiles).

The face-crossing spikes in I_p = ∂_x ∫_0^h p_l dz - p_l(h) h_x flicker in time (sign change between outputs
0.01 apart in the near-flat film, spike_diag.py), while near-flat waves have periods ~15 and nonlinear waves
stay correlated over ~1 time unit. So a short time filter should remove the spike and keep the waves.

Filter: top-hat of width T centred at t, either Eulerian (fixed x) or in a wave frame moving at c,
    I_T(x, t) = mean_{|τ| <= T/2} I_p(x + c τ, t + τ)      (linear interpolation in x),
with c measured per case from h (best-shift correlation over lag 1): c_lin in the near-flat film, c_nl on the
nonlinear waves. Each region is filtered with its own c.

Metrics at common centre times (every 0.25, at least 0.5 from the ends), per T and frame:
  ratio      near-face / mid-cell rms of band-passed (G_0.5 - G_2) I_T, linear film (spike_diag: 8-24 raw)
  red_lin    rms(B[I_T]) / rms(B[I_p]) in the linear film (spike removal)
  lin_nl     rms(B[I_T]) linear film / rms(B[I_T]) nonlinear waves
  chg_nl     ||G_0.5(I_T) - G_0.5(I_p)|| / ||G_0.5(I_p)|| on the nonlinear waves (wave signal kept if small)
  bud_lin, bud_nl   momentum budget along the frame over the window, with method-b I_p:
                 q(x + cT/2, t + T/2) - q(x - cT/2, t - T/2) = ∫ (RHS + c q_x) along x + cτ,
              residual / ||LHS||, after a σ 0.5 Gaussian (profile_budget.py is the Eulerian c = 0 case).
              The budget uses the unfiltered I_p inside the integral, so it tests that the DNS is
              consistent along the path, not that the spike is removed (it is the window form of T·I_T).

    python time_filter_dpx.py run RUN_DIR --label NAME --out OUT
    python time_filter_dpx.py summary OUT
"""
import argparse, csv, glob, os, sys
from pathlib import Path
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline/extract_closures"))
from profile_budget import rhs_parts, scalar  # noqa: E402
from extract_closure_terms import first_derivative_x  # noqa: E402

X_IN, A_LIN = 20.0, 0.05
TS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
trapezoid = getattr(np, "trapezoid", None) or np.trapz


def G(a, s, dx):
    return gaussian_filter1d(a, s / dx, axis=-1, mode="nearest")


def bandpass(a, dx):
    return G(a, 0.5, dx) - G(a, 2.0, dx)


def x_lin_of(x, h, dx):
    a = uniform_filter1d(np.sqrt(np.mean((h - h.mean(0)) ** 2, axis=0)), int(round(5 / dx)))
    over = (a > A_LIN) & (x > X_IN)
    return x[np.argmax(over)] if over.any() else 0.95 * x[-1]


def wave_speed(H, m, dx, lag):
    """Best-shift speed of h - <h>_t over `lag` frames in columns m (shifts 0..6 h_N per unit time)."""
    A = H - H.mean(0); i0, i1 = np.where(m)[0][[0, -1]]
    smax = int(6.0 * lag * 0.01 / dx) + 1
    best = np.zeros(smax)
    for n in range(0, A.shape[0] - lag, max(1, (A.shape[0] - lag) // 20)):
        a = A[n, i0:i1 - smax]
        for s in range(smax):
            best[s] += np.dot(a, A[n + lag, i0 + s:i1 - smax + s]) / (np.linalg.norm(a) * np.linalg.norm(A[n + lag, i0 + s:i1 - smax + s]) + 1e-30)
    return np.argmax(best) * dx / (lag * 0.01)


def shift(row, x, d):
    """row evaluated at x + d (linear interpolation, edge values held)."""
    return np.interp(x + d, x, row)


def frame_mean(F, x, c, t_idx, n, tp):
    if c == 0.0:
        return F[t_idx - n:t_idx + n + 1].mean(0)
    return np.mean([shift(F[t_idx + k], x, c * k * tp) for k in range(-n, n + 1)], axis=0)


def phase_ratio(B, ph):
    near = (ph < 0.1) | (ph > 0.9); mid = (ph > 0.4) & (ph < 0.6)
    return np.sqrt(np.mean(B[near] ** 2)) / np.sqrt(np.mean(B[mid] ** 2))


def run(a):
    files = sorted(Path(a.run_dir, "profiles").glob("profile_*.h5"))
    with h5py.File(files[0]) as g:
        x = g["x"][:]; Re = scalar(g["parameters/Re"]); Ca = scalar(g["parameters/Ca"])
    dx = x[1] - x[0]; nt, nx = len(files), x.size
    T = np.empty(nt); H = np.empty((nt, nx)); Q = np.empty((nt, nx)); QX = np.empty((nt, nx))
    RB = np.empty((nt, nx)); IP = np.empty((nt, nx))
    for i, pth in enumerate(files):
        with h5py.File(pth) as g:
            T[i] = scalar(g["parameters/time"])
            H[i], Q[i], QX[i], _, RB[i] = rhs_parts(x, g, "", Re, a.Lam)
            IP[i] = first_derivative_x(x, g["int_pl_dy"][:]) - g["p_liq_interface"][:] * first_derivative_x(x, H[i])
    o = np.argsort(T); T, H, Q, QX, RB, IP = T[o], H[o], Q[o], QX[o], RB[o], IP[o]
    tp = np.median(np.diff(T))
    xl = x_lin_of(x, H, dx)
    ml = (x > X_IN) & (x < xl); mn = (x > xl + 20) & (x < 0.9 * x[-1])
    c_lin = wave_speed(H, ml, dx, 100); c_nl = wave_speed(H, mn, dx, 100) if mn.sum() > 200 else np.nan
    print(f"{a.label}: Re={Re:g} Ca={Ca:g} We={Re * Ca:g}; {nt} profiles Δt {tp:.3g}; x_lin {xl:.0f}; "
          f"c_lin {c_lin:.2f} c_nl {c_nl:.2f}", flush=True)
    nmax = int(round(max(TS) / 2 / tp))
    centres = np.arange(max(nmax, int(0.5 / tp)), nt - max(nmax, int(0.5 / tp)), int(round(0.25 / tp)))
    ph = np.mod(H[centres] / dx, 1.0)   # Δy = Δx on these grids
    B0 = bandpass(IP[centres], dx); S0 = G(IP[centres], 0.5, dx)
    out = []
    for frame in ("euler", "wave"):
        for Tw in TS:
            if frame == "wave" and Tw == 0.0:
                continue
            n = int(round(Tw / 2 / tp))
            I_l, I_n, bl, bn = [], [], [], []
            for c_idx in centres:
                cl = 0.0 if frame == "euler" else c_lin
                cn = 0.0 if frame == "euler" else (c_nl if np.isfinite(c_nl) else c_lin)
                I_l.append(frame_mean(IP, x, cl, c_idx, n, tp))
                I_n.append(I_l[-1] if cn == cl else frame_mean(IP, x, cn, c_idx, n, tp))
                if n >= 1:
                    for c, lst, m in ((cl, bl, ml), (cn, bn, mn)):
                        k = np.arange(-n, n + 1)
                        path = [shift(RB[c_idx + j] + c * QX[c_idx + j], x, c * j * tp) for j in k]
                        rhs = trapezoid(np.array(path), T[c_idx + k] - T[c_idx], axis=0)
                        lhs = shift(Q[c_idx + n], x, c * n * tp) - shift(Q[c_idx - n], x, -c * n * tp)
                        res, l = G(lhs - rhs, 0.5, dx)[m], G(lhs, 0.5, dx)[m]
                        lst.append(np.linalg.norm(res) / np.linalg.norm(l))
            I_l, I_n = np.array(I_l), np.array(I_n)
            Bl, Bn = bandpass(I_l, dx), bandpass(I_n, dx)
            rec = dict(label=a.label, We=Re * Ca, x_lin=xl, c_lin=c_lin, c_nl=c_nl, frame=frame, T=Tw,
                       ratio=phase_ratio(Bl[:, ml].ravel(), ph[:, ml].ravel()),
                       red_lin=np.sqrt(np.mean(Bl[:, ml] ** 2)) / np.sqrt(np.mean(B0[:, ml] ** 2)),
                       lin_nl=np.sqrt(np.mean(Bl[:, ml] ** 2)) / np.sqrt(np.mean(Bn[:, mn] ** 2)) if mn.any() else np.nan,
                       chg_nl=(np.linalg.norm((G(I_n, 0.5, dx) - S0)[:, mn]) / np.linalg.norm(S0[:, mn])) if mn.any() else np.nan,
                       bud_lin=np.median(bl) if bl else np.nan, bud_nl=np.median(bn) if bn else np.nan)
            out.append(rec)
            print(f"  {frame:5s} T={Tw:<4g} ratio {rec['ratio']:6.2f} red_lin {rec['red_lin']:.3f} lin_nl {rec['lin_nl']:.3f} "
                  f"chg_nl {rec['chg_nl']:.3f} bud_lin {rec['bud_lin']:.3f} bud_nl {rec['bud_nl']:.3f}", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out) / f"{a.label}_tfilter.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


def summary(a):
    rows = []
    for fn in sorted(glob.glob(os.path.join(a.out, "*_tfilter.csv"))):
        rows += list(csv.DictReader(open(fn)))
    labs = list(dict.fromkeys(r["label"] for r in rows))
    for l in labs:
        r0 = [r for r in rows if r["label"] == l][0]
        print(f"{l}: We {float(r0['We']):g}, x_lin {float(r0['x_lin']):.0f}, c_lin {float(r0['c_lin']):.2f}, c_nl {float(r0['c_nl']):.2f}")
    for col in ("ratio", "red_lin", "lin_nl", "chg_nl", "bud_lin", "bud_nl"):
        print(f"\n{col}")
        print(f"{'frame':6s} {'T':>5s} " + " ".join(f"{l[:13]:>13s}" for l in labs))
        keys = list(dict.fromkeys((r["frame"], r["T"]) for r in rows))
        for fr, Tw in keys:
            v = []
            for l in labs:
                q = [r for r in rows if r["label"] == l and r["frame"] == fr and r["T"] == Tw]
                v.append(f"{float(q[0][col]):13.3f}" if q and q[0][col] not in ("", "nan") else f"{'-':>13s}")
            print(f"{fr:6s} {float(Tw):5g} " + " ".join(v))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("run_dir"); r.add_argument("--label", required=True)
    r.add_argument("--out", required=True); r.add_argument("--lambda", dest="Lam", type=float, default=3.0)
    s = sp.add_parser("summary"); s.add_argument("out")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summary(a)


if __name__ == "__main__":
    main()

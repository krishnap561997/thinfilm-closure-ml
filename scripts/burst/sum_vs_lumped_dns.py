"""Sum of the four extracted closure terms against the lumped residual, DNS data only (DNS grid; no ROM, no model).

    S_sum  = dMx + dTw - dPx - dDx                      (sign of data.py: the ROM adds -S)
    S_lump = RHS_Lav(h, q) - d_t q
The Lavalle parts are the same arrays on both sides, so S_lump - S_sum = (exact depth-integrated RHS) - d_t q, the
residual of the DNS momentum budget. Everything is Gaussian filtered with width --sigma (h_N).

  rec1, rec2   2D records t >= 300 (ClosureData): stored terms, dPx v1 / v2, one-step d_t q
  one, e2e     step bursts (22 training cases): dPx in the v2 form, d_t q over 1 step / 11 steps, terms averaged
               over the same steps (trapezoid)
Columns (rms pooled over x, 50 < x < 0.95 L, and time): rms of S_lump and S_sum, err = rms(S_lump - S_sum)/rms(S_lump),
med = median over snapshots of the same ratio, corr, slope of S_sum on S_lump, err/d_t q, and noPD = rms(S_lump - dMx - dTw)/rms(S_lump).

    python scripts/burst/sum_vs_lumped_dns.py --jobs 22 --csv out.csv [--fig out.png] [--cases a,b] [--every 1]
"""
import argparse, csv, glob, os, sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path
import h5py
import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pipeline/extract_closures"), str(ROOT / "pipeline/burst")]
from extract_closure_terms import first_derivative_x, gauss_deriv, lavalle_px_smooth  # noqa: E402
from step_budget import STEP, blocks, scalar, trapezoid  # noqa: E402
from check_momentum_budget import sg_dx  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402
CD = Path(os.environ["THINFILM_STORE"]) / "datasets/BasC/DNS/param_space/ClosureData"
TERMS = ("dMx", "dTw", "dPx", "dDx")


def summarise(L, M, Dq, T):
    """L, M, Dq: lists of masked S_lump, S_sum, d_t q; T: list of dicts of masked terms."""
    r = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    med = float(np.median([r(l - m) / r(l) for l, m in zip(L, M)]))
    n = len(L); L, M, Dq = map(np.concatenate, (L, M, Dq)); t = {k: np.concatenate([d[k] for d in T]) for k in TERMS}
    ok = np.isfinite(L) & np.isfinite(M); L, M, Dq = L[ok], M[ok], Dq[ok]; t = {k: v[ok] for k, v in t.items()}
    return dict(n=n, S_lump=r(L), S_sum=r(M), err=r(L - M) / r(L), med=med, corr=float(np.corrcoef(L, M)[0, 1]),
                slope=float(np.dot(L, M) / np.dot(L, L)), err_dtq=r(L - M) / r(Dq), noPD=r(L - t["dMx"] - t["dTw"]) / r(L),
                bad=float(1 - ok.mean()), **{k: r(v) for k, v in t.items()})


def record(case, sigma):
    out = {k: ([], [], [], []) for k in ("rec1", "rec2")}
    F = ("h", "q", "h_x", "q_xx", "h_xxx", "int_u2_dy", "delta_Mx_ML", "delta_Tw_ML", "delta_Px_ML", "delta_Px_ML_v2", "delta_Dx_ML")
    with h5py.File(CD / f"thinfilm_closure_data_{case}.h5") as f:
        x = f["x"][:]; dx = x[1] - x[0]; m = (x > 50) & (x < 0.95 * (x[-1] + dx / 2)); G = lambda v: gauss_deriv(v, sigma, dx)  # noqa: E731
        Re, Ca, b = (float(f["parameters"][k][()]) for k in ("Re", "Ca", "angle")); Lam = 3.0; Fr2 = Re * np.sin(b) / Lam
        t, dt = f["t"][:].ravel(), f["dt"][:].ravel(); cols = np.where(t >= 300 - 1e-9)[0]
        A = {k + s: f[k + s][:, cols[0]:cols[-1] + 1] for k in F for s in ("", "_m")}
        for j in range(len(cols)):
            acc = {"rec1": [], "rec2": []}
            for s in ("", "_m"):
                h, q, hx, qxx, hxxx, M, dM, dT, P1, P2, dD = (A[k + s][:, j] for k in F)
                mm, pp, _ = sg_dx(x, M)
                base = -savgol_filter(q**2 / h + Lam**2 * h**5 / 45, mm, pp, deriv=1, delta=dx) \
                    - (3 * q / (Re * h**2) - Lam**2 * h**4 * hx / 15) + qxx / Re + Lam * h / Re
                acc["rec1"].append((G(base + h * hxxx / (Re * Ca) - np.cos(b) / Fr2 * h * hx + qxx / Re), G(dM), G(dT), G(P1), G(dD)))
                acc["rec2"].append((G(base) + lavalle_px_smooth(h, q, Re, Ca, b, Lam, sigma, dx)[0], G(dM), G(dT), P2, G(dD)))
            dq = G((A["q"][:, j] - A["q_m"][:, j]) / dt[cols[j]])
            for k, v in acc.items():
                R, *T = (0.5 * (a + c) for a, c in zip(*v)); push(out[k], R, T, dq, m)
    return {k: summarise(*v) for k, v in out.items()}


def push(o, R, T, dq, m):
    o[0].append((R - dq)[m]); o[1].append((T[0] + T[1] - T[2] - T[3])[m]); o[2].append(dq[m]); o[3].append({k: v[m] for k, v in zip(TERMS, T)})


def burst(case, sigma, every, first=False):
    out = {k: ([], [], [], []) for k in ("one", "e2e")}
    runs = sorted(glob.glob(str(STEP / case / "run_t*")))
    for run in (runs[len(runs) // 2:][:1] if first else runs):
        for bl in [b for b in blocks(Path(run)) if len(b) >= 11][::every]:
            T, Q, W = [], [], []
            for fn in bl:
                with h5py.File(fn) as g:
                    x = g["x"][:]; dx = x[1] - x[0]; Re, Ca, b = (scalar(g[f"parameters/{k}"]) for k in ("Re", "Ca", "angle"))
                    h, q, M, tw, Ipl, pl, ui = (g[k][:] for k in ("h", "q", "int_u2_dy", "dudy_wall", "int_pl_dy", "p_liq_interface", "u_interface_raw"))
                    T.append(scalar(g["parameters/time"]))
                G = lambda v, o=0: gauss_deriv(v, sigma, dx, o)  # noqa: E731
                Lam = 3.0; hx, qxx = G(h, 1), G(q, 2); ML = q**2 / h + Lam**2 * h**5 / 45
                TL = 3 * q / (Re * h**2) - Lam**2 * h**4 * hx / 15; PL = lavalle_px_smooth(h, q, Re, Ca, b, Lam, sigma, dx)[0]
                Ip = first_derivative_x(x, Ipl) - pl * first_derivative_x(x, h); us = median_filter(ui, 9)
                R = -G(ML, 1) + PL - G(TL) + qxx / Re + G(Lam * h / Re)
                W.append((R, G(M - ML, 1), G(tw / Re - TL), -G(Ip) - PL, -(2 * hx * G(us, 1) + G(h, 2) * G(us)) / Re)); Q.append(q)
            T, W, Q = np.array(T), np.array(W), np.array(Q); m = (x > 50) & (x < 0.95 * (x[-1] + dx / 2)); c = len(bl) // 2
            w1 = 0.5 * (W[c] + W[c - 1]); we = trapezoid(W, T, axis=0) / (T[-1] - T[0])
            push(out["one"], w1[0], w1[1:], G((Q[c] - Q[c - 1]) / (T[c] - T[c - 1])), m)
            push(out["e2e"], we[0], we[1:], G((Q[-1] - Q[0]) / (T[-1] - T[0])), m)
            if first: return x[m], Q[c], h[m], out
    return {k: summarise(*v) for k, v in out.items()}


def work(case, a):
    rows = []
    with h5py.File(CD / f"thinfilm_closure_data_{case}.h5") as f: We = float(f["parameters/Re"][()] * f["parameters/Ca"][()])
    for src, fn in (("rec", lambda: record(case, a.sigma)), ("burst", lambda: burst(case, a.sigma, a.every))):
        if src not in a.src.split(",") or src == "burst" and not (STEP / case).is_dir(): continue
        rows += [dict(case=case, We=We, data=k, **v) for k, v in fn().items()]
    return rows


def figure(cases, sigma, fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(cases), 1, figsize=(9, 2.4 * len(cases)), constrained_layout=True)
    for a, c in zip(np.atleast_1d(ax), cases):
        x, _, h, o = burst(c, sigma, 1, first=True); i = x[np.argmax(np.where((x > 300) & (x < 700), h, 0))]; s = abs(x - i) < 40
        L1, S = o["one"][0][0], o["e2e"][1][0]
        a.plot(x[s], L1[s], color="0.7", lw=1.5, label=r"lumped, one-step $\partial_t q$"); a.plot(x[s], o["e2e"][0][0][s], "k", lw=1.5, label=r"lumped, 11-step $\partial_t q$")
        a.plot(x[s], S[s], "C3--", lw=1.2, label="sum of the four terms"); a.set_title(c, fontsize=9); a.set_ylabel("$S$"); a.set_ylim(1.3 * S[s].min() - 0.01, 1.3 * S[s].max() + 0.01)
    np.atleast_1d(ax)[0].legend(fontsize=8, frameon=False); np.atleast_1d(ax)[-1].set_xlabel("$x/h_N$"); fig.savefig(fn, dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases"); ap.add_argument("--jobs", type=int, default=1); ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--sigma", type=float, default=0.5); ap.add_argument("--src", default="rec,burst"); ap.add_argument("--csv"); ap.add_argument("--fig"); ap.add_argument("--fig-only", action="store_true")
    ap.add_argument("--fig-cases", default="Re120_Ca0_010_theta90,Re040_Ca0_010_theta90,Re010_Ca0_010_theta45,Re020_Ca0_005_theta6_4")
    a = ap.parse_args()
    if not a.fig_only:
        cases = a.cases.split(",") if a.cases else sorted(p.name for p in STEP.iterdir() if p.name.startswith("Re"))
        with Pool(a.jobs) as p: rows = [r for rr in p.imap(partial(work, a=a), cases, chunksize=1) for r in rr]
        if a.csv:
            with open(a.csv, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        import pandas as pd
        print(pd.DataFrame(rows).round(3).to_string(index=False))
    if a.fig: figure(a.fig_cases.split(","), a.sigma, a.fig)

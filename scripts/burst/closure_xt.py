#!/usr/bin/env python3
"""Space-time correlations of the four closure terms and of the lumped residual (plan: argument doc, 11 Dec).

Data: the 470 bursts (14 training cases, 1 time unit, profiles every 0.01, each with a t - dt state) and the four
dense profile runs (10 time units, profiles every 0.01, no t - dt state; Re20 and Re120 β45 are held-out cases).

extract  per run, on the ROM grid (dx = L/N = 0.2, 50 < x < 0.95 L), every profile:
           ΔM_x, ΔT_w, ΔP_x, ΔD_x   extract_closure_terms.closure_set from the in-situ depth integrals, with
                                    I_p = ∂x ∫p_l - p_l(h) h_x (method b, as profile_budget.py) and u_s from
                                    u_interface_raw (median-despiked, SG derivative as the pipeline)
           S                        lumped target RHS_ROM - ∂t q (bursts: one-step pair as build_window_targets;
                                    dense: centred difference over neighbouring profiles, i.e. Δ = 0.01)
           Sth                      prediction of the trained lumped MLP (σ 0.5, seed 0), as the ROM evaluates it
           h, q, h_x, q_x, h_xx     network inputs (D_G(0.5) on the DNS grid, c0-corrected h_xx)
         All five targets are restricted conservatively to the ROM grid and filtered with G_0.5, as the lumped
         target. Sign: S ≈ ΔM_x + ΔT_w - ΔP_x - ΔD_x. Also c, the wave speed from h (cross-correlation over 0.5).
         -> $BASE/closure_xt/fields/<kind>/<case>/run_t<T0>.npz      (prints the budget gate per case)
fit      (a) local regression C ≈ f(h, q, h_x, q_x, h_xx; Re, Ca, β) for C in (S, ΔM_x, ΔT_w, ΔP_x, ΔD_x): one
             multi-output MLP, two folds over the bursts (by run parity; bursts overlapping a dense run are left
             out), out-of-fold residuals e_C = C - f; the dense runs get the mean of the two fold models.
             -> fit/local/<kind>/<case>/run_t<T0>.npz, fit/local_r2.csv
         (b) memory test at lag τ: out-of-fold R² of three models on the same samples
               A  local state at (x, t)
               B  A + local state at (x ± cτ, t)                       (same-time neighbours: the control)
               D  B + local state at (x, t - τ) and (x - cτ, t - τ)    (history)
             For a frozen wave the history in D is a copy of A and B, so R²_D - R²_B measures what the history
             adds beyond the wave shape. Bursts τ ≤ 0.5 (folds by run); dense τ ≤ 2 (folds by time halves with a
             2-unit gap). -> fit/memory.csv
stats    per case and kind, on fields normalised per x (mean and std over runs and times, smoothed 4 h_N):
           R_ab(ξ, τ) = <a'(x, t) b'(x + ξ, t + τ)> for |ξ| ≤ 30, τ ≤ 0.9 (bursts) or 2 (dense), for the autos of
           h, q, h_x, the five targets, their residuals e_C and e_Sth = S - Sth, the crosses target × (h, h_x, q),
           the crosses between the four terms, and e_Mx × e_Tw
           summary: ridge speed, ridge correlation at τ = 0.1 ... 2, 1/e time along the ridge, Eulerian integral
           time, frozen-wave error, zero-lag and peak crosses, variance kept by a ±Δ window per field,
           crest-conditioned averages (terciles of crest height)
           -> stats/<kind>__<case>.npz, stats/summary.csv, stats/window.csv
figs     -> --figdir: xt_fig1_R_<case>.png (R(ξ, τ) maps), xt_fig2_ridge.png, xt_fig3_residual.png,
            xt_fig4_memory.png, xt_fig5_crest.png

    sbatch ... --wrap "bash -c 'source ./env.sh; LD_LIBRARY_PATH=\\$THINFILM_ENV/lib \\$THINFILM_ENV/bin/python -I \\
        scripts/burst/closure_xt.py extract --procs 16'"          (then fit, stats; figs on the login node)
    python scripts/burst/closure_xt.py extract --smoke             one burst, 10 profiles, to a scratch dir
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks, savgol_filter

ROOT = Path(__file__).resolve().parents[2]
for p in ("pipeline/burst", "pipeline/extract_closures", "ml/structured_closure", "scripts/structured-closure"):
    sys.path.insert(0, str(ROOT / p))
import build_window_targets as BW  # noqa: E402
import data as D  # noqa: E402
from check_momentum_budget import restrict, rom_rhs_q, with_ghosts  # noqa: E402
from extract_closure_terms import best_savgol_filter, closure_set, first_derivative_x, sg_derivatives  # noqa: E402

OUT = Path(D.BASE) / "closure_xt"
DENSE = Path(os.environ["THINFILM_DATA"]) / "BasC/DNS/dense"
RUNS = Path(D.BASE) / "runs"
LUMPED = "mlp_lumped_s0.5_L10_seed0"
W, SIG, X0, LAM = D.LUMPED_W, 0.5, 50.0, 3.0
TERMS = {"Mx": "delta_Mx_ML", "Tw": "delta_Tw_ML", "Px": "delta_Px_ML", "Dx": "delta_Dx_ML"}
TARGETS = ["S", "Mx", "Tw", "Px", "Dx"]
INPUTS = ["h", "q", "hx", "qx", "hxx"]
TAU_B, TAU_D = [0.02, 0.05, 0.1, 0.25, 0.5], [0.5, 1.0, 2.0]
XI_MAX = 30.0
NAMES = {"S": "S (lumped)", "Mx": "ΔM_x", "Tw": "ΔT_w", "Px": "ΔP_x", "Dx": "ΔD_x", "h": "h", "q": "q", "hx": "h_x"}


# ----------------------------------------------------------------------------------------------------- extract
_NET = {}


def lumped_net():
    if "net" not in _NET:
        from mlp_np import MLP
        _NET["net"] = MLP(str(RUNS / LUMPED / "rom/flat_mlp.txt"))
    return _NET["net"]


def run_list(kind, case):
    if kind == "burst":
        return BW.complete_runs(case)
    rd = sorted(glob.glob(str(DENSE / case / "run_t*_budget")))
    if not rd:
        return []
    return [(int(re.search(r"run_t(\d+)", rd[0]).group(1)), sorted(glob.glob(rd[0] + "/profiles/profile_*.h5")))]


def all_cases():
    bc = sorted(p.name for p in BW.BURST.iterdir() if p.is_dir() and p.name not in ("lists", "logs")
                and p.name not in BW.BURST_EXCLUDE and BW.complete_runs(p.name))
    dc = sorted(p.name for p in DENSE.iterdir() if p.is_dir() and glob.glob(str(p / "run_t*_budget")))
    return [("burst", c) for c in bc] + [("dense", c) for c in dc]


def wave_speed(h, tau, dx, span=0.5):
    """c from the cross-correlation of h between profiles `span` apart (median over start times)."""
    span = min(span, 0.5 * (tau[-1] - tau[0]))
    dt = float(np.median(np.diff(tau))); n = max(1, int(round(span / dt)))
    lags = np.arange(0, max(4, int(4.0 * span / dx) + 2)); cs = []
    for k in range(0, h.shape[0] - n, max(1, n // 2)):
        a, z = h[k] - h[k].mean(), h[k + n] - h[k + n].mean()
        cc = np.array([np.dot(a[:len(a) - L], z[L:]) / (len(a) - L) for L in lags])
        i = int(np.argmax(cc[1:-1])) + 1
        den = cc[i - 1] - 2 * cc[i] + cc[i + 1]
        d = 0.5 * (cc[i - 1] - cc[i + 1]) / den if den != 0 else 0.0
        cs.append((lags[i] + d) * dx / (tau[k + n] - tau[k]))
    return float(np.median(cs))


def extract_run(job):
    kind, case, T0, profs, out_root = job
    fn = Path(out_root) / kind / case / f"run_t{T0}.npz"
    if fn.exists():
        return kind, case, T0, "skip"
    with h5py.File(profs[0]) as f:
        x = f["x"][:]; p = f["parameters"]
        Re, Ca, beta = (float(p[n][()].squeeze()) for n in ("Re", "Ca", "angle"))
    P = {"Re": Re, "Ca": Ca, "angle": beta, "Lambda": LAM}
    We, br = Re * Ca, np.radians(beta)
    dxd = float(x[1] - x[0]); L = float(x[-1] + 0.5 * dxd); N = int(round(L / 0.2)); dxR = L / N
    XR = (np.arange(N) + 0.5) * dxR
    iR = (XR > X0) & (XR < x[0] + 0.95 * (x[-1] - x[0])); xR = XR[iR]
    G = lambda v: gaussian_filter1d(v, W / dxR, mode="nearest")  # noqa: E731
    c0 = D.c0_second(SIG, dxd)
    net = lumped_net()
    nk, nx = len(profs), int(iR.sum())
    o = {k: np.full((nk, nx), np.nan, np.float32) for k in TARGETS + ["Sth"] + INPUTS}
    tau = np.empty(nk); dts = np.empty(nk); Rk = np.empty((nk, N)); Qk = np.empty((nk, N))

    def rhs_rom(h, q):
        hR, qR = restrict(x, h, N, L), restrict(x, q, N, L)
        hxR = restrict(x, sg_derivatives(x, h, 1, min_poly=3)[0], N, L)
        return rom_rhs_q(with_ghosts(hR), with_ghosts(qR), with_ghosts(np.sqrt(hR / We) * hxR), dxR, P)["total"], qR

    for k, pf in enumerate(profs):
        with h5py.File(pf) as f:
            t, tm = (float(f["parameters"][n][()].squeeze()) for n in ("time", "time_minus"))
            g = {n: f[n][:].astype(np.float64) for n in ("h", "q", "h_m", "q_m", "int_u2_dy", "dudy_wall",
                                                          "int_pl_dy", "p_liq_interface", "u_interface_raw")}
        h, q = g["h"], g["q"]
        tau[k], dts[k] = t, t - tm
        hx, hxx, hxxx = sg_derivatives(x, h, 3, min_poly=3)
        _, qxx = sg_derivatives(x, q, 2, min_poly=2)
        Ip = first_derivative_x(x, g["int_pl_dy"]) - g["p_liq_interface"] * first_derivative_x(x, h)
        ui = median_filter(g["u_interface_raw"], size=9, mode="nearest")
        mu, pu = best_savgol_filter(x, ui, range(11, 42, 2), range(2, 4), metric="rmse", power=4)[:2]
        uix = savgol_filter(ui, mu, pu, deriv=1, delta=dxd)
        cs = closure_set(x, h, q, hx, hxx, hxxx, qxx, g["int_u2_dy"], ui, uix, g["dudy_wall"], Ip, Re, Ca, br, LAM)
        for name, key in TERMS.items():
            o[name][k] = G(restrict(x, cs[key], N, L))[iR]
        Rk[k], Qk[k] = rhs_rom(h, q)
        if dts[k] > 0:
            Rm, Qm = rhs_rom(g["h_m"], g["q_m"])
            o["S"][k] = G(0.5 * (Rk[k] + Rm) - (Qk[k] - Qm) / dts[k])[iR]
        gd = lambda v, m: np.interp(xR, x, gaussian_filter1d(v, SIG / dxd, order=m, mode="nearest") / dxd ** m)  # noqa: E731
        hi, qi = np.interp(xR, x, h), np.interp(xR, x, q)
        o["h"][k], o["q"][k], o["hx"][k], o["qx"][k] = hi, qi, gd(h, 1), gd(q, 1)
        o["hxx"][k] = gd(h, 2) - c0 * hi
        kw = dict(Re=Re, Ca=Ca, angle=br)
        o["Sth"][k] = (net(h=hi, q=qi, h_x=o["hx"][k], q_x=o["qx"][k], h_xx=o["hxx"][k], **kw)
                       - net(h=hi, q=hi ** 3, h_x=0 * hi, q_x=0 * hi, h_xx=0 * hi, **kw))
    if not np.all(dts > 0):                     # dense: centred difference over neighbouring profiles
        for k in range(1, nk - 1):
            o["S"][k] = G(Rk[k] - (Qk[k + 1] - Qk[k - 1]) / (tau[k + 1] - tau[k - 1]))[iR]
    c = wave_speed(o["h"], tau, dxR)
    fn.parent.mkdir(parents=True, exist_ok=True)
    np.savez(fn, x=xR.astype(np.float32), tau=tau, dt=dts, T0=T0, Re=Re, Ca=Ca, beta=beta, c=c, **o)
    return kind, case, T0, "ok"


def load_runs(kind, case, root=None, with_e=False):
    root = Path(root or OUT / "fields")
    out = []
    for fn in sorted((root / kind / case).glob("run_t*.npz")):
        z = dict(np.load(fn))
        if with_e:
            e = np.load(OUT / "fit/local" / kind / case / fn.name)
            z.update({k: e[k] for k in e.files})
        out.append(z)
    return out


def gate(kind, case, root=None):
    """Budget check: corr(ΔM_x + ΔT_w - ΔP_x - ΔD_x, S), with and without ΔD_x; rms of each term."""
    rs = load_runs(kind, case, root)
    cat = lambda k: np.concatenate([r[k].ravel() for r in rs])  # noqa: E731
    S, Mx, Tw, Px, Dx = (cat(k) for k in TARGETS)
    m = np.isfinite(S)
    cc = lambda a: float(np.corrcoef(a[m], S[m])[0, 1])  # noqa: E731
    rms = lambda a: float(np.sqrt(np.nanmean(a ** 2)))  # noqa: E731
    four, three = Mx + Tw - Px - Dx, Mx + Tw - Px
    print(f"gate {kind:5s} {case:<24} runs {len(rs):3d}  c {np.median([r['c'] for r in rs]):.2f}  "
          f"corr(sum4, S) {cc(four):.3f}  corr(sum3, S) {cc(three):.3f}  rms(S - sum4)/rms S "
          f"{rms((S - four)[m]) / rms(S[m]):.3f}  rms S/Mx/Tw/Px/Dx {rms(S):.3f}/{rms(Mx):.3f}/{rms(Tw):.3f}/"
          f"{rms(Px):.3f}/{rms(Dx):.3f}  corr(Sth, S) {cc(cat('Sth')):.3f}", flush=True)


def extract(a):
    if a.smoke:
        root = Path(os.environ.get("TMPDIR", "/tmp")) / "closure_xt_smoke"
        case = "Re120_Ca0_010_theta90"
        T0, pr = BW.complete_runs(case)[0]
        t = time.time()
        print(extract_run(("burst", case, T0, pr[:10], str(root))), f"{time.time() - t:.0f} s for 10 profiles")
        gate("burst", case, root)
        return
    root = OUT / "fields"
    cases = all_cases()
    if a.cases:
        keep = set(a.cases.split(",")); cases = [kc for kc in cases if kc[1] in keep]
    jobs = [(k, c, T0, pr, str(root)) for k, c in cases for T0, pr in run_list(k, c)]
    jobs.sort(key=lambda j: -len(j[3]))           # dense runs (1000 profiles) first
    print(f"{len(jobs)} runs in {len(cases)} (kind, case)", flush=True)
    with Pool(a.procs) as pool:
        for n, r in enumerate(pool.imap_unordered(extract_run, jobs)):
            if n % 50 == 0 or r[0] == "dense":
                print(n, *r, flush=True)
    for k, c in cases:
        gate(k, c)


# --------------------------------------------------------------------------------------------------------- fit
def shift(F, s_cells):
    """F(x + s) along the last axis by linear interpolation (s in cells, any sign); NaN outside."""
    i0 = int(np.floor(s_cells)); w = s_cells - i0
    out = np.full(F.shape, np.nan, F.dtype); n = F.shape[-1]
    lo, hi = max(0, -i0), min(n, n - i0 - 1)
    if hi > lo:
        out[..., lo:hi] = (1 - w) * F[..., lo + i0:hi + i0] + w * F[..., lo + i0 + 1:hi + i0 + 1]
    return out


def par_cols(r, shape):
    return [np.full(shape, v, np.float32) for v in (np.log(r["Re"]), np.log(r["Ca"]), np.radians(r["beta"]))]


def features(r, variant, tau=0.0):
    """(nk, nx, nf) features of one run for variant A/B/D at lag tau (rows k < m are NaN for D)."""
    base = lambda F: [F[k] for k in INPUTS]  # noqa: E731
    cols = base(r) + par_cols(r, r["h"].shape)
    if variant in ("B", "D"):
        s = r["c"] * tau / float(r["x"][1] - r["x"][0])
        cols += [shift(r[k], s) for k in INPUTS] + [shift(r[k], -s) for k in INPUTS]
    if variant == "D":
        m = int(round(tau / float(np.median(np.diff(r["tau"])))))
        lag = lambda F: np.concatenate([np.full((m,) + F.shape[1:], np.nan, F.dtype), F[:-m]])  # noqa: E731
        s = r["c"] * tau / float(r["x"][1] - r["x"][0])
        cols += [lag(r[k]) for k in INPUTS] + [lag(shift(r[k], -s)) for k in INPUTS]
    return np.stack(cols, -1)


def train_mlp(X, Y, procs, epochs=20, seed=0):
    import torch
    torch.set_num_threads(procs); torch.manual_seed(seed)
    xm, xs = X.mean(0), X.std(0) + 1e-12; ym, ys = Y.mean(0), Y.std(0) + 1e-12
    Xt = torch.tensor((X - xm) / xs, dtype=torch.float32); Yt = torch.tensor((Y - ym) / ys, dtype=torch.float32)
    nf, no = X.shape[1], Y.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(nf, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(),
                              torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, no))
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    nb = (len(Xt) + 4095) // 4096
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * nb)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(nb):
            j = perm[i * 4096:(i + 1) * 4096]
            loss = torch.mean((net(Xt[j]) - Yt[j]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()

    def predict(Xn):
        with torch.no_grad():
            out = np.empty((len(Xn), no), np.float32)
            for i in range(0, len(Xn), 200000):
                out[i:i + 200000] = net(torch.tensor((Xn[i:i + 200000] - xm) / xs, dtype=torch.float32)).numpy()
        return out * ys + ym
    return predict


def r2(Y, P):
    return 1.0 - np.mean((Y - P) ** 2, 0) / np.var(Y, 0)


def sample(rs, variant, tau, nper, rng, rows=None):
    """Random finite samples (X, Y) from runs rs, at most nper in total, from time rows `rows(r)` if given."""
    Xs, Ys = [], []
    per = max(1, nper // max(1, len(rs)))
    for r in rs:
        F = features(r, variant, tau); T = np.stack([r[k] for k in TARGETS], -1)
        if rows is not None:
            sel = rows(r); F, T = F[sel], T[sel]
        F, T = F.reshape(-1, F.shape[-1]), T.reshape(-1, T.shape[-1])
        ok = np.where(np.isfinite(F).all(1) & np.isfinite(T).all(1))[0]
        j = rng.choice(ok, min(per, len(ok)), replace=False)
        Xs.append(F[j]); Ys.append(T[j])
    return np.concatenate(Xs), np.concatenate(Ys)


def dense_overlap(case, T0):
    rl = run_list("dense", case)
    return bool(rl) and any(abs(T0 - Td) < 15 for Td, _ in rl)


def fit(a):
    rng = np.random.default_rng(0)
    bursts = [c for k, c in all_cases() if k == "burst"]
    dense = [c for k, c in all_cases() if k == "dense"]
    R = {c: load_runs("burst", c) for c in bursts}
    folds = {c: [[r for i, r in enumerate(R[c]) if i % 2 == f and not dense_overlap(c, int(r["T0"]))]
                 for f in (0, 1)] for c in bursts}
    # (a) local model and residuals
    preds = []
    for f in (0, 1):
        X, Y = zip(*[sample(folds[c][f], "A", 0.0, a.nper, rng) for c in bursts])
        preds.append(train_mlp(np.concatenate(X), np.concatenate(Y), a.procs))
        print(f"local fold {f}: trained on {sum(len(x) for x in X)} samples", flush=True)
    rows = []

    def residuals(kind, case, r, predict):
        F = features(r, "A"); T = np.stack([r[k] for k in TARGETS], -1)
        Pd = predict(np.nan_to_num(F.reshape(-1, F.shape[-1]))).reshape(T.shape)
        e = {f"e{k}": (T[..., i] - Pd[..., i]).astype(np.float32) for i, k in enumerate(TARGETS)}
        e["eSth"] = (r["S"] - r["Sth"]).astype(np.float32)
        fn = OUT / "fit/local" / kind / case / f"run_t{int(r['T0'])}.npz"
        fn.parent.mkdir(parents=True, exist_ok=True); np.savez(fn, **e)
        return T, Pd

    for c in bursts:
        Ts, Ps = [], []
        for i, r in enumerate(R[c]):
            T, Pd = residuals("burst", c, r, preds[i % 2]); Ts.append(T.reshape(-1, 5)); Ps.append(Pd.reshape(-1, 5))
        T, Pd = np.concatenate(Ts), np.concatenate(Ps); m = np.isfinite(T).all(1)
        rows.append(dict(kind="burst", case=c, **{k: float(v) for k, v in zip(TARGETS, r2(T[m], Pd[m]))}))
    D_runs = {c: load_runs("dense", c) for c in dense}
    for c in dense:
        for r in D_runs[c]:
            T, Pd = residuals("dense", c, r, lambda X: 0.5 * (preds[0](X) + preds[1](X)))
            T, Pd = T.reshape(-1, 5), Pd.reshape(-1, 5); m = np.isfinite(T).all(1)
            rows.append(dict(kind="dense", case=c, **{k: float(v) for k, v in zip(TARGETS, r2(T[m], Pd[m]))}))
    write_csv(OUT / "fit/local_r2.csv", rows)
    for r in rows:
        print("local R²", r["kind"], r["case"], " ".join(f"{k} {r[k]:.3f}" for k in TARGETS), flush=True)
    # (b) memory test
    mrows = []
    for tau in TAU_B:
        m = int(round(tau / 0.01))
        res = {}
        for v in ("A", "B", "D"):
            P_, Y_ = [], []
            for f in (0, 1):
                rr = np.random.default_rng(1 + f)       # same samples for A, B, D: rows k >= m, same RNG stream
                X, Y = zip(*[sample(folds[c][f], v, tau, a.nper, rr, rows=lambda r: slice(m, None)) for c in bursts])
                rr = np.random.default_rng(11 + f)
                Xe, Ye = zip(*[sample(folds[c][1 - f], v, tau, a.nper // 2, rr, rows=lambda r: slice(m, None))
                               for c in bursts])
                pr = train_mlp(np.concatenate(X), np.concatenate(Y), a.procs)
                P_.append(pr(np.concatenate(Xe))); Y_.append(np.concatenate(Ye))
            res[v] = r2(np.concatenate(Y_), np.concatenate(P_))
        for i, k in enumerate(TARGETS):
            mrows.append(dict(data="burst", tau=tau, target=k, A=res["A"][i], B=res["B"][i], D=res["D"][i],
                              gain_nbr=res["B"][i] - res["A"][i], gain_hist=res["D"][i] - res["B"][i]))
        print(f"memory burst τ {tau}: " + " ".join(f"{k} A {res['A'][i]:.3f} B {res['B'][i]:.3f} D {res['D'][i]:.3f}"
                                                  for i, k in enumerate(TARGETS)), flush=True)
    dr = [r for c in dense for r in D_runs[c]]
    for tau in TAU_D:
        m = int(round(tau / 0.01))
        halves = [lambda r, m=m: slice(m, int(0.4 * len(r["tau"]))), lambda r: slice(int(0.6 * len(r["tau"])), None)]
        res = {}
        for v in ("A", "B", "D"):
            P_, Y_ = [], []
            for f in (0, 1):
                X, Y = sample(dr, v, tau, a.nper, np.random.default_rng(21 + f), rows=halves[f])
                # test half: rows >= m inside the other half (the gap of 0.2 T ≥ 2 time units separates them)
                lo = (lambda r: slice(max(m, int(0.6 * len(r["tau"]))), None)) if f == 0 else halves[0]
                Xe, Ye = sample(dr, v, tau, a.nper // 2, np.random.default_rng(31 + f), rows=lo)
                pr = train_mlp(X, Y, a.procs); P_.append(pr(Xe)); Y_.append(Ye)
            res[v] = r2(np.concatenate(Y_), np.concatenate(P_))
        for i, k in enumerate(TARGETS):
            mrows.append(dict(data="dense", tau=tau, target=k, A=res["A"][i], B=res["B"][i], D=res["D"][i],
                              gain_nbr=res["B"][i] - res["A"][i], gain_hist=res["D"][i] - res["B"][i]))
        print(f"memory dense τ {tau}: " + " ".join(f"{k} A {res['A'][i]:.3f} B {res['B'][i]:.3f} D {res['D'][i]:.3f}"
                                                  for i, k in enumerate(TARGETS)), flush=True)
    write_csv(OUT / "fit/memory.csv", mrows)


# ------------------------------------------------------------------------------------------------------- stats
AUTOS = ["h", "q", "hx"] + TARGETS + [f"e{k}" for k in TARGETS] + ["eSth"]
CROSS = ([(k, s) for k in TARGETS for s in ("h", "hx", "q")]
         + [("Mx", "Tw"), ("Mx", "Px"), ("Mx", "Dx"), ("Tw", "Px"), ("Tw", "Dx"), ("Px", "Dx"), ("eMx", "eTw")])


def normalise(rs, keys):
    """a' = (a - mean(x)) / std(x), mean and std over runs and times, smoothed over 4 h_N in x."""
    dx = float(rs[0]["x"][1] - rs[0]["x"][0]); out = [dict() for _ in rs]
    for k in keys:
        A = np.concatenate([r[k] for r in rs])
        mu = gaussian_filter1d(np.nanmean(A, 0), 4.0 / dx, mode="nearest")
        sd = np.sqrt(gaussian_filter1d(np.nanmean((A - mu) ** 2, 0), 4.0 / dx, mode="nearest"))
        for i, r in enumerate(rs):
            out[i][k] = ((r[k] - mu) / sd).astype(np.float32)
    return out


def corr_maps(rs, lags, nxi):
    """Accumulate R_ab(ξ, τ) over runs with FFTs in x; rows with any NaN are dropped (dense S edges)."""
    nx = rs[0]["h"].shape[1]; nfft = 1 << int(np.ceil(np.log2(2 * nx)))
    pairs = [(k, k) for k in AUTOS] + CROSS
    num = {p: np.zeros((len(lags), 2 * nxi + 1)) for p in pairs}; cnt = np.zeros((len(lags), 2 * nxi + 1))
    xi_idx = np.r_[nfft - nxi:nfft, 0:nxi + 1]
    ov = (nx - np.abs(np.arange(-nxi, nxi + 1))).astype(float)
    for r in rs:
        ok = np.all([np.isfinite(r[k]).all(1) for k in AUTOS], 0)
        F = {k: np.fft.rfft(np.where(ok[:, None], r[k], 0.0), nfft, axis=1).astype(np.complex64) for k in AUTOS}
        for il, m in enumerate(lags):
            n = int(np.sum(ok[:len(ok) - m] & ok[m:]))
            if n == 0:
                continue
            cnt[il] += n * ov
            for a, b in pairs:
                cs = (np.conj(F[a][:len(ok) - m]) * F[b][m:]).sum(0)
                num[(a, b)][il] += np.fft.irfft(cs, nfft)[xi_idx]
    R = {p: num[p] / np.maximum(cnt, 1) for p in pairs}
    v0 = {k: R[(k, k)][0, nxi] for k in AUTOS}                # zero-lag variances: R becomes a correlation coefficient
    return {p: R[p] / np.sqrt(v0[p[0]] * v0[p[1]]) for p in pairs}, cnt


def ridge(R, xi, tau):
    """Peak position and value of R(ξ, τ) per τ, following the peak from ξ = 0 (parabolic refinement)."""
    pos, val = np.empty(len(tau)), np.empty(len(tau)); j0 = int(np.argmin(np.abs(xi)))
    for i in range(len(tau)):
        lo, hi = max(1, j0 - 15), min(len(xi) - 1, j0 + 16)
        j = lo + int(np.argmax(R[i, lo:hi]))
        j = min(max(j, 1), len(xi) - 2)
        den = R[i, j - 1] - 2 * R[i, j] + R[i, j + 1]
        d = 0.5 * (R[i, j - 1] - R[i, j + 1]) / den if den < 0 else 0.0
        pos[i] = xi[j] + d * (xi[1] - xi[0]); val[i] = R[i, j] - 0.25 * (R[i, j - 1] - R[i, j + 1]) * d; j0 = j
    return pos, val


def window_kept(rs, keys, deltas, dt):
    out = {}
    for k in keys:
        V = [r[k][np.isfinite(r[k]).all(1)] for r in rs]
        v1 = np.var(np.concatenate(V)); out[k] = {}
        for d in deltas:
            n = int(round(d / dt))
            parts = [np.cumsum(np.vstack([np.zeros((1, v.shape[1])), v]), 0) for v in V if len(v) > 2 * n]
            if not parts:
                continue
            avg = np.concatenate([(c[2 * n + 1:] - c[:-2 * n - 1]) / (2 * n + 1) for c in parts])
            out[k][d] = float(np.var(avg) / v1)
    return out


def crest_average(rs, keys, half=50, every=5):
    """Mean of each raw field in ±half cells around crests of h (prominence 0.3, ≥ 2 h_N apart), by crest tercile."""
    segs, amp = {k: [] for k in keys}, []
    for r in rs:
        for kk in range(0, r["h"].shape[0], every):
            hrow = r["h"][kk]
            pk, _ = find_peaks(hrow, prominence=0.3, distance=10)
            pk = pk[(pk >= half) & (pk < len(hrow) - half)]
            if not np.all([np.isfinite(r[k][kk]).all() for k in keys]):
                continue
            for j in pk:
                amp.append(hrow[j])
                for k in keys:
                    segs[k].append(r[k][kk, j - half:j + half + 1])
    if not amp:
        return {}
    amp = np.array(amp); edges = np.quantile(amp, [0, 1 / 3, 2 / 3, 1])
    b = np.clip(np.searchsorted(edges, amp, side="right") - 1, 0, 2)
    out = {"crest_edges": edges, "crest_n": np.bincount(b, minlength=3)}
    for k in keys:
        S = np.array(segs[k]); out[f"crest_{k}"] = np.stack([S[b == i].mean(0) for i in range(3)])
    return out


def stats(a):
    (OUT / "stats").mkdir(parents=True, exist_ok=True)
    rows, wrows = [], []
    for kind, case in all_cases():
        if a.cases and case not in a.cases.split(","):
            continue
        rs = load_runs(kind, case, with_e=True)
        if not rs:
            continue
        dt = float(np.median(np.diff(rs[0]["tau"]))); dx = float(rs[0]["x"][1] - rs[0]["x"][0])
        tmax = 0.9 if kind == "burst" else 2.0
        lags = sorted(set(np.r_[np.arange(0, 11), np.arange(12, 31, 2), np.arange(35, 201, 5)].tolist()))
        lags = [m for m in lags if m * dt <= tmax + 1e-9]
        nxi = int(round(XI_MAX / dx))
        Z = normalise(rs, AUTOS)
        R, cnt = corr_maps(Z, lags, nxi)
        tau = np.array(lags) * dt; xi = np.arange(-nxi, nxi + 1) * dx
        c_h = float(np.median([r["c"] for r in rs]))
        rec = {"tau": tau, "xi": xi, "cnt": cnt, "c_h": c_h}
        rec.update({f"R_{p[0]}__{p[1]}": v.astype(np.float32) for p, v in R.items()})
        rec.update(crest_average(rs, ["h"] + TARGETS + [f"e{k}" for k in TARGETS]))
        deltas = [0.05, 0.1, 0.25, 0.49] + ([1.0, 2.0] if kind == "dense" else [])
        wk = window_kept(Z, AUTOS, deltas, dt)
        for k, d in wk.items():
            for dd, v in d.items():
                wrows.append(dict(kind=kind, case=case, field=k, delta=dd, var_kept=v))
        np.savez(OUT / "stats" / f"{kind}__{case}.npz", **rec)
        We = float(rs[0]["Re"] * rs[0]["Ca"])
        for k in AUTOS:
            M = R[(k, k)]; pos, val = ridge(M, xi, tau)
            sel = tau <= min(0.5, tau[-1]) + 1e-9
            c_r = float(np.polyfit(tau[sel], pos[sel], 1)[0]) if sel.sum() > 2 else np.nan
            j0 = nxi; e0 = M[:, j0]
            z = np.where(e0 <= 0)[0]; iz = z[0] if len(z) else len(e0)
            TE = float(np.trapz(e0[:iz], tau[:iz])) if iz > 1 else np.nan
            below = np.where(val < np.exp(-1))[0]
            T1e = np.nan
            if len(below) and below[0] > 0:
                i1 = below[0]
                T1e = float(tau[i1 - 1] + (val[i1 - 1] - np.exp(-1)) / (val[i1 - 1] - val[i1]) * (tau[i1] - tau[i1 - 1]))
            row = dict(kind=kind, case=case, We=We, c_h=c_h, field=k, c_ridge=c_r, T_E=TE, T_1e=T1e)
            for tt in (0.1, 0.25, 0.5, 1.0, 2.0):
                row[f"ridge_{tt:g}"] = float(np.interp(tt, tau, val)) if tt <= tau[-1] + 1e-9 else np.nan
            it = int(np.argmin(np.abs(tau - min(0.5, tau[-1]))))
            frozen = np.interp(xi - c_h * tau[it], xi, M[0])
            w = np.abs(xi) <= 10
            row["frozen_err_0.5"] = float(np.sqrt(np.mean((M[it, w] - frozen[w]) ** 2)))
            rows.append(row)
        for p in CROSS:
            M = R[p]; j = int(np.argmax(np.abs(M[0])))
            rows.append(dict(kind=kind, case=case, We=We, c_h=c_h, field=f"{p[0]}x{p[1]}", R00=float(M[0, nxi]),
                             Rmax0=float(M[0, j]), xi_max0=float(xi[j])))
        print(f"stats {kind} {case}: {len(rs)} runs, τ ≤ {tau[-1]:.2f}, c_h {c_h:.2f}", flush=True)
    write_csv(OUT / "stats/summary.csv", rows)
    write_csv(OUT / "stats/window.csv", wrows)


def write_csv(fn, rows):
    Path(fn).parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(fn, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)


# -------------------------------------------------------------------------------------------------------- figs
def figs(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = Path(a.figdir); fd.mkdir(parents=True, exist_ok=True)
    files = sorted((OUT / "stats").glob("*.npz"))
    S = {f.stem: dict(np.load(f)) for f in files}
    short = lambda s: s.replace("__", " ").replace("_theta", " β").replace("_Ca0_", " Ca0.").replace("Re0", "Re")  # noqa: E731
    # fig 1: R(ξ, τ) maps for the chosen runs
    for key in a.cases.split(","):
        if key not in S:
            continue
        z = S[key]; fields = ["h", "S", "Mx", "Tw", "Px", "Dx"]
        fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True, constrained_layout=True)
        for ax, k in zip(axs.flat, fields):
            im = ax.pcolormesh(z["xi"], z["tau"], z[f"R_{k}__{k}"], cmap="RdBu_r", vmin=-1, vmax=1, shading="auto")
            ax.plot(z["c_h"] * z["tau"], z["tau"], "k--", lw=0.8)
            ax.set_title(NAMES[k], fontsize=9); ax.set_xlim(-10, 10)
        for ax in axs[-1]:
            ax.set_xlabel("ξ (h_N)")
        for ax in axs[:, 0]:
            ax.set_ylabel("τ")
        fig.colorbar(im, ax=axs, shrink=0.8, label="R(ξ, τ)")
        fig.suptitle(f"Space-time autocorrelation, {short(key)} (dashed: ξ = c_h τ)", fontsize=10)
        fig.savefig(fd / f"xt_fig1_R_{key}.png", dpi=150); plt.close(fig)
    # fig 2 and 3: ridge correlation vs τ (raw targets; residuals)
    for name, prefix, title in (("xt_fig2_ridge.png", "", "targets"), ("xt_fig3_residual.png", "e", "residuals e_C")):
        fig, axs = plt.subplots(1, 6, figsize=(16, 3.4), sharey=True, constrained_layout=True)
        for ax, k in zip(axs, ["h"] + TARGETS):
            f = k if k == "h" else prefix + k
            for key, z in S.items():
                pos, val = ridge(z[f"R_{f}__{f}"], z["xi"], z["tau"])
                ax.plot(z["tau"], val, "-" if key.startswith("burst") else "--",
                        color="#999999" if key.startswith("burst") else "#c03030", lw=0.8)
            ax.axhline(np.exp(-1), color="k", lw=0.5, ls=":")
            ax.set_title(("" if k == "h" else ("e " if prefix else "")) + NAMES[k], fontsize=9); ax.set_xlabel("τ")
        axs[0].set_ylabel("ridge max of R(ξ, τ)")
        axs[0].plot([], [], color="#999999", label="bursts (14 cases)"); axs[0].plot([], [], "--", color="#c03030",
                                                                                     label="dense runs (4)")
        axs[0].legend(fontsize=7)
        fig.suptitle(f"Correlation along the moving ridge, {title}", fontsize=10)
        fig.savefig(fd / name, dpi=150); plt.close(fig)
    # fig 4: memory gain
    mf = OUT / "fit/memory.csv"
    if mf.exists():
        rows = list(csv.DictReader(open(mf)))
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
        for k in TARGETS:
            rr = [r for r in rows if r["target"] == k]
            t = np.array([float(r["tau"]) for r in rr]); g = np.array([float(r["gain_hist"]) for r in rr])
            n = np.array([float(r["gain_nbr"]) for r in rr]); o = np.argsort(t)
            axs[0].plot(t[o], g[o], "o-", label=NAMES[k]); axs[1].plot(t[o], n[o], "o-", label=NAMES[k])
        axs[0].set_title("history gain R²_D − R²_B", fontsize=9); axs[1].set_title("neighbour gain R²_B − R²_A", fontsize=9)
        for ax in axs:
            ax.set_xscale("log"); ax.set_xlabel("τ"); ax.axhline(0, color="k", lw=0.5)
        axs[0].legend(fontsize=7)
        fig.savefig(fd / "xt_fig4_memory.png", dpi=150); plt.close(fig)
    # fig 5: crest-conditioned averages for the chosen runs (top tercile)
    keys = [k for k in a.cases.split(",") if k in S and "crest_h" in S[k]]
    if keys:
        fig, axs = plt.subplots(len(keys), 2, figsize=(10, 2.8 * len(keys)), squeeze=False, constrained_layout=True)
        for row, key in zip(axs, keys):
            z = S[key]; xc = (np.arange(z["crest_h"].shape[1]) - z["crest_h"].shape[1] // 2) * float(z["xi"][1] - z["xi"][0])
            row[0].plot(xc, z["crest_h"][2], "k", lw=1.2, label="h")
            ax2 = row[0].twinx()
            for k in TARGETS:
                ax2.plot(xc, z[f"crest_{k}"][2], lw=0.9, label=NAMES[k])
                row[1].plot(xc, z[f"crest_e{k}"][2], lw=0.9, label="e " + NAMES[k])
            row[0].set_title(f"{short(key)}: crest average, top tercile", fontsize=9); ax2.legend(fontsize=6)
            row[1].set_title("residuals e_C", fontsize=9); row[1].legend(fontsize=6)
            for ax in row:
                ax.set_xlabel("x − x_crest (h_N)")
        fig.savefig(fd / "xt_fig5_crest.png", dpi=150); plt.close(fig)
    print(f"figures in {fd}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract"); e.add_argument("--procs", type=int, default=16); e.add_argument("--cases")
    e.add_argument("--smoke", action="store_true")
    f = sp.add_parser("fit"); f.add_argument("--procs", type=int, default=16)
    f.add_argument("--nper", type=int, default=150000, help="training samples per case and fold")
    s = sp.add_parser("stats"); s.add_argument("--cases")
    g = sp.add_parser("figs"); g.add_argument("--figdir", default=str(ROOT / "docs/meetings/2026-12-11"))
    g.add_argument("--cases", default="dense__Re120_Ca0_010_theta45,dense__Re040_Ca0_002_theta45,"
                                      "dense__Re020_Ca0_010_theta45,burst__Re200_Ca0_005_theta6_4")
    a = ap.parse_args()
    {"extract": extract, "fit": fit, "stats": stats, "figs": figs}[a.cmd](a)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""How the window half-width Δ changes the lumped-residual targets (explainer 2026-12-07, §4, §8).

compute (SLURM job): for NB bursts per case (evenly spread over each case's complete bursts) and the four dense
  profile runs (dense/<case>/run_t*_budget, 10 time units, profiles every 0.01, no one-step pairs):
  budget.csv   profile_budget.py (method b) momentum residual ||LHS - ∫RHS|| / ||LHS||, raw and G_0.5-filtered,
               at one step and each Δ (bursts Δ <= 0.49; dense up to 2)
  summary.csv  per case and Δ, window targets on the training points (build_window_targets.build_runs, x > 50,
               stride 8, G_w with w = 0.5) for every window [τ_c - Δ, τ_c + Δ] that fits in the run:
                 Y_Δ = (∫ RHS_ROM - (q(τ_c+Δ) - q(τ_c-Δ))) / 2Δ          window target
                 S̄1_Δ = (1/2Δ) ∫ S1                                     window average of the one-step target
               var_kept = var(S̄1_Δ) / var(S1); corr and NRMSE of Y_Δ against S̄1_Δ; NRMSE rms(Ŷ_Δ - Y_Δ)/rms(Y_Δ)
               of each model, Ŷ_Δ = (1/2Δ) ∫ S_θ with S_θ = N(u) - N(h, h³, 0, 0, 0) (rom/flat_mlp.txt, as the ROM).
               Δ = 0 rows: the one-step target S1 itself (NRMSE of S_θ against S1).
  theory.npz   per case: wave speed c (cross-correlation of h over each burst) and the spatial spectrum P(k) of
               S1, for the frozen-wave estimate var_kept ≈ Σ P(k) sinc²(c k Δ) / Σ P(k)
  xt.npz       dense Re120 Ca0.01 β45: Y_Δ(τ_c, x) for 300 < x < 400 at Δ = 0.01, 0.1, 0.5, 1
  check        full-burst Y from build_runs(rhs=True) against the stored training Y (printed)
figs: the four figures (PNG) from those files.

    sbatch ... --wrap "bash -c 'source ./env.sh; LD_LIBRARY_PATH=\\$THINFILM_ENV/lib \\$THINFILM_ENV/bin/python -I \\
        scripts/burst/delta_qoi.py compute --procs 16'"
    python scripts/burst/delta_qoi.py figs --figdir docs/meetings/2026-12-08
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline/burst"))
sys.path.insert(0, str(ROOT / "ml/structured_closure"))
sys.path.insert(0, str(ROOT / "scripts/structured-closure"))
import build_window_targets as BW  # noqa: E402
import data as D  # noqa: E402

STORE = os.environ["THINFILM_STORE"]
OUT = Path(D.BASE) / "delta_qoi"
DENSE = Path(os.environ["THINFILM_DATA"]) / "BasC/DNS/dense"
RUNS = Path(D.BASE) / "runs"
MODELS = ["mlp_lumped_s0.5_L10_seed0", "mlp_lumped_s0.25_L10_seed0",
          "mlp_burst_s0.5_o0.1_L10_seed0", "mlp_burst_s0.25_o0.1_L10_seed0",
          "mlp_burst_s0.5_o1_L10_seed0", "mlp_burst_s0.25_o1_L10_seed0"]
N_BURST = [1, 2, 3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49]          # Δ = n × 0.01
N_DENSE = N_BURST + [75, 100, 150, 200]
BUD_BURST = "0.01,0.02,0.05,0.1,0.2,0.3,0.4,0.49"
BUD_DENSE = BUD_BURST + ",0.75,1,1.5,2"
XT_CASE, XT_N, XT_X = "Re120_Ca0_010_theta45", [1, 10, 50, 100], (300.0, 400.0)
W, X0, STRIDE = D.LUMPED_W, 50.0, 8


def budget(prof_dir, deltas, step):
    with tempfile.NamedTemporaryFile(suffix=".csv") as tf:
        r = subprocess.run([sys.executable, "-I", str(ROOT / "pipeline/extract_closures/profile_budget.py"),
                            str(prof_dir), "--deltas", deltas, "--x0", str(X0), "--centre-step", str(step),
                            "--csv", tf.name], capture_output=True, text=True)
        if r.returncode:
            print(f"budget failed for {prof_dir}: {r.stderr[-300:]}", flush=True); return []
        rows = list(csv.reader(open(tf.name)))
    hdr = rows[0]; ir, is_ = hdr.index("mom b raw"), hdr.index("mom b s0.5")
    return [(0.0 if r[0] == "1 step" else float(r[0][2:]), float(r[ir]), float(r[is_])) for r in rows[1:]]


def wave_speed(o):
    """c from the cross-correlation of h between the first and last profile of each run (parabolic peak)."""
    x = o["x"]; dxs = float(np.median(np.diff(x))); cs = []
    for b in range(o["h"].shape[0]):
        a, z = o["h"][b, 0] - o["h"][b, 0].mean(), o["h"][b, -1] - o["h"][b, -1].mean()
        span = o["tau"][b, -1] - o["tau"][b, 0]
        lags = np.arange(0, int(min(12.0, 6.0 * span) / dxs) + 2)
        cc = np.array([np.dot(a[:len(a) - L], z[L:]) for L in lags])
        i = int(np.argmax(cc[1:-1])) + 1
        d = 0.5 * (cc[i - 1] - cc[i + 1]) / (cc[i - 1] - 2 * cc[i] + cc[i + 1])
        cs.append((lags[i] + d) * dxs / span)
    return float(np.median(cs))


def spectrum(S1, dxs):
    v = S1.reshape(-1, S1.shape[-1]); v = v[np.all(np.isfinite(v), 1)]
    v = (v - v.mean(1, keepdims=True)) * np.hanning(v.shape[1])
    return 2 * np.pi * np.fft.rfftfreq(v.shape[1], dxs), np.mean(np.abs(np.fft.rfft(v, axis=1)) ** 2, 0)


def model_S(o, nets, P):
    out = {}
    dx = float(np.median(np.diff(o["x"]))) / STRIDE
    for name, (net, sig) in nets.items():
        s = f"_s{sig:g}".replace(".", "p")
        c0 = D.c0_second(sig, dx); S = np.empty(o["h"].shape, np.float32)
        for b in range(S.shape[0]):
            for k0 in range(0, S.shape[1], 50):                # chunks: the MLP works in float64
                sl = (b, slice(k0, k0 + 50)); H = o["h"][sl]
                S[sl] = (net(h=H, q=o["q"][sl], h_x=o["h_x" + s][sl], q_x=o["q_x" + s][sl],
                             h_xx=o["h_xx" + s][sl] - c0 * H, **P)
                         - net(h=H, q=H ** 3, h_x=0 * H, q_x=0 * H, h_xx=0 * H, **P))
        out[name] = S
    return out


def windows(o, Sm, ns, step):
    """Per n: stacked window samples of Y, S̄1 and model Ŷ (each (nwin, nx))."""
    nb, nk, nx = o["h"].shape
    res = {}
    for n in ns:
        if 2 * n >= nk:
            continue
        acc = {k: [] for k in ["Y", "S1bar"] + list(Sm)}
        for b in range(nb):
            tau = o["tau"][b]
            for c in range(n, nk - n, step):
                sl = slice(c - n, c + n + 1); tt = tau[sl]; span = tt[-1] - tt[0]
                I = lambda F: np.trapz(F[b, sl], tt, axis=0) / span  # noqa: E731,E741
                acc["Y"].append(I(o["Rs"]) - (o["Qs"][b, c + n] - o["Qs"][b, c - n]) / span)
                acc["S1bar"].append(I(o["S1"]))
                for k, F in Sm.items():
                    acc[k].append(I(F))
        res[n] = {k: np.array(v) for k, v in acc.items()}
    return res


def stats(case, kind, split, We, dtau, o, Sm, res):
    rms = lambda v: float(np.sqrt(np.nanmean(v ** 2)))  # noqa: E731
    S1 = o["S1"]; one = np.isfinite(S1).all()
    rows = []
    if one:
        r = dict(case=case, kind=kind, split=split, We=We, delta=0.0, nwin=int(S1.shape[0] * S1.shape[1]),
                 rmsY=rms(S1), rmsS1=rms(S1), var_kept=1.0, corr=1.0, nrmse_Y_S1bar=0.0)
        for k, F in Sm.items():
            r["nrmse_" + k] = rms(F - S1) / rms(S1)
        rows.append(r)
    for n, a in res.items():
        Y = a["Y"]
        r = dict(case=case, kind=kind, split=split, We=We, delta=round(n * dtau, 4), nwin=len(Y), rmsY=rms(Y),
                 rmsS1=rms(S1) if one else np.nan)
        if one:
            r["var_kept"] = float(np.var(a["S1bar"]) / np.var(S1))
            r["corr"] = float(np.corrcoef(Y.ravel(), a["S1bar"].ravel())[0, 1])
            r["nrmse_Y_S1bar"] = rms(Y - a["S1bar"]) / rms(Y)
        else:
            r.update(var_kept=np.nan, corr=np.nan, nrmse_Y_S1bar=np.nan)
        for k in Sm:
            r["nrmse_" + k] = rms(a[k] - Y) / rms(Y)
        rows.append(r)
    return rows


def load_nets():
    from mlp_np import MLP
    return {m: (MLP(str(RUNS / m / "rom/flat_mlp.txt")), float(json.load(open(RUNS / m / "config.json"))["sigma"]))
            for m in MODELS}


def do_case(job):
    kind, case, nb = job
    nets = load_nets()
    hcases = json.load(open(RUNS / MODELS[2] / "config.json"))["eval_cases"]
    split = "held-out" if case in hcases else ("train" if kind == "burst" else "other")
    if kind == "burst":
        runs = BW.complete_runs(case)
        if not runs:
            return case, None
        runs = [runs[i] for i in np.unique(np.linspace(0, len(runs) - 1, nb).round().astype(int))]
        bud = [(T0, *r) for T0, pr in runs for r in budget(Path(pr[0]).parent, BUD_BURST, 0.05)]
        ns, step = N_BURST, 2
    else:
        rd = sorted(glob.glob(str(DENSE / case / "run_t*_budget")))[0]
        pr = sorted(glob.glob(rd + "/profiles/profile_*.h5"))
        runs = [(int(re.search(r"run_t(\d+)", rd).group(1)), pr)]
        bud = [(runs[0][0], *r) for r in budget(Path(rd) / "profiles", BUD_DENSE, 0.25)]
        ns, step = N_DENSE, 10
    o = BW.build_runs(runs, W, X0, STRIDE, rhs=True)
    P = dict(Re=float(o["Re"]), Ca=float(o["Ca"]), angle=np.radians(float(o["beta"])))
    We = P["Re"] * P["Ca"]
    msg = ""
    if kind == "burst":                       # check against the stored training target (full burst window)
        z = np.load(Path(D.BASE) / "data/burst" / D.BURST_TAG / f"{case}.npz")
        Yf = np.stack([(np.trapz(o["Rs"][b], o["tau"][b], axis=0) - (o["Qs"][b, -1] - o["Qs"][b, 0]))
                       / (o["tau"][b, -1] - o["tau"][b, 0]) for b in range(len(runs))])
        j = [int(np.argmin(np.abs(z["T0"] - T))) for T, _ in runs]
        msg = f"  check full-burst Y vs stored: max rel diff {np.max(np.abs(Yf - z['Y'][j])) / np.max(np.abs(z['Y'][j])):.1e}"
    Sm = model_S(o, nets, P)
    dtau = float(np.median(np.diff(o["tau"][0])))
    res = windows(o, Sm, ns, step)
    rows = stats(case, kind, split, We, dtau, o, Sm, res)
    th = None
    if kind == "burst":
        k, Pk = spectrum(o["S1"], float(np.median(np.diff(o["x"]))))
        th = dict(c=wave_speed(o), k=k, P=Pk, We=We)
    xt = None
    if kind == "dense" and case == XT_CASE:
        m = (o["x"] > XT_X[0]) & (o["x"] < XT_X[1]); xt = {"x": o["x"][m]}
        nk = o["h"].shape[1]
        for n in XT_N:
            cs = np.arange(n, nk - n, 5); tau = o["tau"][0]
            xt[f"Y_n{n}"] = np.stack([(np.trapz(o["Rs"][0, c - n:c + n + 1][:, m], tau[c - n:c + n + 1], axis=0)
                                       - (o["Qs"][0, c + n, m] - o["Qs"][0, c - n, m])) / (tau[c + n] - tau[c - n])
                                      for c in cs])
            xt[f"t_n{n}"] = tau[cs]
    print(f"{kind} {case}: {len(runs)} run(s), We {We:.3g}, split {split}, c {th['c'] if th else float('nan'):.2f}{msg}",
          flush=True)
    return case, dict(kind=kind, split=split, We=We, budget=bud, rows=rows, theory=th, xt=xt)


def compute(a):
    OUT.mkdir(parents=True, exist_ok=True)
    cases = sorted(p.name for p in BW.BURST.iterdir() if p.is_dir() and p.name not in ("lists", "logs")
                   and p.name not in BW.BURST_EXCLUDE)
    dense = sorted(p.name for p in DENSE.iterdir() if p.is_dir() and glob.glob(str(p / "run_t*_budget")))
    jobs = [("dense", c, 1) for c in dense] + [("burst", c, a.nb) for c in cases]
    with Pool(a.procs) as pool:
        res = [r for r in pool.imap_unordered(do_case, jobs) if r[1] is not None]
    allrows = [r for _, d in res for r in d["rows"]]
    keys = list(dict.fromkeys(k for r in allrows for k in r))
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(allrows)
    with open(OUT / "budget.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["case", "kind", "split", "We", "T0", "delta", "mom_b_raw", "mom_b_s0.5"])
        for c, d in res:
            for b in d["budget"]:
                w.writerow([c, d["kind"], d["split"], d["We"], *b])
    th = {}
    for c, d in res:
        if d["theory"]:
            for k, v in d["theory"].items():
                th[f"{c}__{k}"] = v
        if d["xt"]:
            np.savez(OUT / "xt.npz", **d["xt"])
    np.savez(OUT / "theory.npz", **th)
    print(f"wrote {OUT}/summary.csv ({len(allrows)} rows), budget.csv, theory.npz, xt.npz")


# ---------------------------------------------------------------------------------------------- figures
def figs(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "grid.color": "#e6e6e6", "lines.linewidth": 1.5,
                         "legend.frameon": False})
    seq = LinearSegmentedColormap.from_list("blue", ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    MC = {"lumped": "#257de0", "burst_o0.1": "#f47230", "burst_o1": "#00b894"}
    fd = Path(a.figdir); fd.mkdir(parents=True, exist_ok=True)
    S = list(csv.DictReader(open(OUT / "summary.csv")))
    B = list(csv.DictReader(open(OUT / "budget.csv")))
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan  # noqa: E731
    Wes = sorted({float(r["We"]) for r in S}); norm = LogNorm(min(Wes), max(Wes))
    col = lambda We: seq(norm(We))  # noqa: E731
    def short(c):
        m = re.match(r"Re0*(\d+)_Ca(\d)_(\d+)_theta(.+)", c)
        return f"Re{m[1]} Ca{m[2]}.{m[3].rstrip('0') or '0'} β{m[4].replace('_', '.')}" if m else c

    def cbar(fig, ax):
        sm = plt.cm.ScalarMappable(norm=norm, cmap=seq); fig.colorbar(sm, ax=ax, label="We = Re·Ca", pad=0.02)

    # Fig 1: budget residual
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for j, (key, ttl) in enumerate([("mom_b_raw", "raw"), ("mom_b_s0.5", "filtered (G, σ = 0.5)")]):
        ax = axs[j]
        for c in sorted({r["case"] for r in B}):
            rr = [r for r in B if r["case"] == c]; kind = rr[0]["kind"]
            ds = sorted({float(r["delta"]) for r in rr})
            med = [np.median([float(r[key]) for r in rr if float(r["delta"]) == d]) for d in ds]
            dd = [d if d > 0 else 0.004 for d in ds]
            ax.plot(dd[1:] if ds[0] == 0 else dd, med[1:] if ds[0] == 0 else med, "--" if kind == "dense" else "-",
                    color=col(float(rr[0]["We"])), lw=1.2)
            if ds[0] == 0:
                ax.plot(dd[0], med[0], "o", ms=4, color=col(float(rr[0]["We"])))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="major")
        ax.axvline(0.495, color="#666666", lw=0.8, ls=":"); ax.text(0.5, ax.get_ylim()[1] * 0.8, " Δ used", color="#666666", fontsize=8)
        ax.set_xlabel("window half-width Δ  (dots at left: one step)"); ax.set_title(f"momentum budget residual, {ttl}", fontsize=9)
    axs[0].set_ylabel("‖LHS − ∫RHS‖ / ‖LHS‖  (median)")
    axs[1].plot([], [], "-", color="#666666", label="bursts (median of 5 per case, Δ ≤ 0.49)")
    axs[1].plot([], [], "--", color="#666666", label="dense runs (10 time units, Δ ≤ 2; no one-step pairs)")
    axs[1].plot([], [], "o", ms=4, color="#666666", label="one step (q − q_m)/dt")
    fig.legend(*axs[1].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.45, -0.06))
    cbar(fig, axs); fig.savefig(fd / "delta_fig1_budget.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # Fig 2a: variance kept vs Δ, measured and frozen-wave estimate
    th = np.load(OUT / "theory.npz")
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    burst = [r for r in S if r["kind"] == "burst" and f(r, "delta") > 0]
    for c in sorted({r["case"] for r in burst}):
        rr = sorted([r for r in burst if r["case"] == c], key=lambda r: f(r, "delta"))
        d = np.array([f(r, "delta") for r in rr]); We = f(rr[0], "We")
        ax.plot(d, [f(r, "var_kept") for r in rr], "-", color=col(We), lw=1.2)
        cc, k, P = float(th[f"{c}__c"]), th[f"{c}__k"], th[f"{c}__P"]
        dg = np.geomspace(0.01, 0.5, 60)
        ax.plot(dg, [np.sum(P * np.sinc(cc * k * x / np.pi) ** 2) / np.sum(P) for x in dg], ":", color=col(We), lw=1)
    ax.plot([], [], "-", color="#666666", label="measured var(S̄1_Δ) / var(S1)")
    ax.plot([], [], ":", color="#666666", label="frozen waves: Σ P(k) sinc²(ckΔ) / Σ P(k)")
    ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.grid(True); ax.legend(loc="lower left", fontsize=8)
    ax.set_xlabel("window half-width Δ"); ax.set_ylabel("share of S1 variance kept by the window")
    ax.set_title("What the window keeps of the one-step target (bursts, 14 training cases)", fontsize=9)
    cbar(fig, ax); fig.savefig(fd / "delta_fig2a_variance.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # Fig 2b: x-t of Y_Δ, dense held-out Re120 Ca0.01 β45
    if (OUT / "xt.npz").exists():
        z = np.load(OUT / "xt.npz"); x = z["x"]
        fig, axs = plt.subplots(1, len(XT_N), figsize=(11, 3.6), sharey=True)
        vm = np.percentile(np.abs(z[f"Y_n{XT_N[0]}"]), 99)
        for ax, n in zip(axs, XT_N):
            im = ax.pcolormesh(x, z[f"t_n{n}"], z[f"Y_n{n}"], cmap="RdBu_r", vmin=-vm, vmax=vm, shading="auto")
            ax.set_title(f"Δ = {n * 0.01:g}", fontsize=9); ax.set_xlabel("x")
        axs[0].set_ylabel("window centre t"); fig.colorbar(im, ax=axs, label="Y_Δ", pad=0.01)
        fig.suptitle("Window target Y_Δ, dense run Re120 Ca0.01 β45 (held-out), 300 < x < 400", fontsize=9)
        fig.savefig(fd / "delta_fig2b_xt.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # Fig 3: window target vs window-averaged one-step target
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for c in sorted({r["case"] for r in burst}):
        rr = sorted([r for r in burst if r["case"] == c], key=lambda r: f(r, "delta"))
        d = [f(r, "delta") for r in rr]; We = f(rr[0], "We")
        axs[0].plot(d, [f(r, "corr") for r in rr], color=col(We), lw=1.2)
        axs[1].plot(d, [f(r, "nrmse_Y_S1bar") for r in rr], color=col(We), lw=1.2)
        lab = short(c) if We < 0.25 else None
        if lab:
            axs[0].annotate(lab, (d[0], f(rr[0], "corr")), fontsize=7, color="#666666",
                            xytext=(3, 4), textcoords="offset points")
            axs[1].annotate(lab, (d[0], f(rr[0], "nrmse_Y_S1bar")), fontsize=7, color="#666666",
                            xytext=(3, 0), textcoords="offset points")
    for ax, yl in zip(axs, ["corr(Y_Δ, S̄1_Δ)", "rms(Y_Δ − S̄1_Δ) / rms(Y_Δ)"]):
        ax.set_xscale("log"); ax.grid(True); ax.set_xlabel("window half-width Δ"); ax.set_ylabel(yl)
    axs[1].set_yscale("log")
    fig.suptitle("Window target against the window average of the one-step target (bursts, training cases)", fontsize=9)
    cbar(fig, axs); fig.savefig(fd / "delta_fig3_consistency.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # Fig 4: model NRMSE vs Δ
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    groups = [("burst", "train", "bursts, 14 training cases (mean)"), ("dense", "held-out", "dense runs, held-out Re20 and Re120 β45 (mean)")]
    for ax, (kind, split, ttl) in zip(axs, groups):
        rr = [r for r in S if r["kind"] == kind and r["split"] == split]
        ds = sorted({f(r, "delta") for r in rr})
        for m in MODELS:
            fam = "lumped" if "lumped" in m else ("burst_o0.1" if "_o0.1" in m else "burst_o1")
            sig = "0.5" if "_s0.5_" in m else "0.25"
            y = [np.nanmean([f(r, "nrmse_" + m) for r in rr if f(r, "delta") == d]) for d in ds]
            dd = [d if d > 0 else 0.004 for d in ds]
            lab = {"lumped": "lumped (1-step)", "burst_o0.1": "burst, λ₁ 0.1", "burst_o1": "burst, λ₁ 1"}[fam] + f", σ {sig}"
            ls = "-" if sig == "0.5" else "--"
            if ds[0] == 0:
                ax.plot(dd[1:], y[1:], ls, color=MC[fam], label=lab)
                ax.plot(dd[0], y[0], "o", ms=5, color=MC[fam], mfc=MC[fam] if sig == "0.5" else "white")
            else:
                ax.plot(dd, y, ls, color=MC[fam], label=lab)
        ax.set_xscale("log"); ax.grid(True); ax.set_xlabel("window half-width Δ" + ("  (dots: one step; filled σ 0.5, open σ 0.25)" if kind == "burst" else ""))
        ax.axvline(0.495, color="#666666", lw=0.8, ls=":"); ax.set_title(ttl, fontsize=9)
    axs[0].set_ylabel("NRMSE of Ŷ_Δ = (1/2Δ)∫S_θ against Y_Δ"); axs[1].legend(fontsize=7.5, loc="upper right")
    fig.savefig(fd / "delta_fig4_models.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # short text summary
    print("case-median over bursts (training cases):")
    print(f"{'Δ':>6} {'var_kept':>9} {'corr':>6} {'nrmse Y-S̄1':>11} " + " ".join(f"{m.replace('mlp_', '').replace('_L10_seed0', ''):>16}" for m in MODELS))
    for d in sorted({f(r, "delta") for r in burst}):
        rr = [r for r in burst if f(r, "delta") == d]
        med = lambda k: np.nanmedian([f(r, k) for r in rr])  # noqa: E731
        print(f"{d:6.2f} {med('var_kept'):9.3f} {med('corr'):6.3f} {med('nrmse_Y_S1bar'):11.3f} "
              + " ".join(f"{med('nrmse_' + m):16.3f}" for m in MODELS))
    print(f"figures in {fd}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["compute", "figs"])
    ap.add_argument("--nb", type=int, default=5, help="bursts per case")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--figdir", default=str(ROOT / "docs/meetings/2026-12-08"))
    a = ap.parse_args()
    compute(a) if a.cmd == "compute" else figs(a)


if __name__ == "__main__":
    main()

"""A posteriori scores on the controlled tests (docs/paper-writing/08-evaluation-metrics.md).

Periodic boxes (26; subsets validation / test / extrapolation / two-wave), the monochromatic oracle, and broadband
robustness, per model family (seeds pooled: per-seed summaries, then mean +- sd over seeds).
Per-box and per-oracle-run results are cached; only (case, run) pairs not yet in the cache are computed, so rerun after
new runs finish (use --redo to recompute everything).

    python scripts/paper/score_controlled.py [--families KEY ...] [--redo]
Output: $THINFILM_STORE/codes/ml-models/structured_closure/paper/scores/{periodic_boxes,merging,oracle}.csv, summary.md
"""
import argparse, glob, os, pickle, sys
import numpy as np
import pandas as pd
import h5py
sys.path.insert(0, os.path.dirname(__file__))
from style import SC, DATA, ROOT
sys.path.insert(0, str(ROOT / "scripts/periodic")); sys.path.insert(0, str(ROOT / "scripts/structured-closure"))
import periodic_compare as PC  # noqa: E402
import merging as MG  # noqa: E402
from oracle_phase import local_align  # noqa: E402

OUT = SC / "paper/scores"
O = DATA / "BasC/DNS/oracle/Re120_Ca0_010_theta45_f10Hz/rom"
BB = SC / "rom/broadband"
LAM = 89.8                 # DNS wavelength of the oracle case (oracle_errors.py)
FLOOR = 0.24               # top of the DNS L14 vs L15 aligned difference (0.19-0.24)
HOLD = 5                   # horizon: e_al above FLOOR for this many consecutive time units
EXTRAP = ("Re250_", "_theta20_", "_Ca0_002_")   # outside the training range (Re, beta, Ca)


def seeds(base, ks):
    return [base.format(k) for k in ks]


# key: (label, runs (training-run names; periodic adds _sg2, oracle uses the raw name), oracle-only reference dir)
FAMILIES = {
    "lavalle": ("Lavalle", ["lavalle"], None),
    "exact": ("Exact $\\Delta M_x+\\Delta T_w$ (oracle only)", [], O / "runs/Tw_Mx"),
    "final": ("Final: lumped, whole band", seeds("mlp_lumped_s0.5_L10_ext22_osfull_seed{}", range(5)), None),
    "forced": ("Lumped, forced band", seeds("mlp_lumped_s0.5_L10_ext22_seed{}", range(5)), None),
    "mxtw_full": ("$\\Delta M_x+\\Delta T_w$, whole band", seeds("abl22_tgt_mxtw_osfull_seed{}", range(5)), None),
    "mxtw_forced": ("$\\Delta M_x+\\Delta T_w$, forced band", seeds("abl22_tgt_mxtw_seed{}", range(3)), None),
    "mxtw_15": ("$\\Delta M_x+\\Delta T_w$, 15 cases (Dec)", seeds("mlp_s0.5_L10_seed{}", range(5)), None),
    "flat": ("Flat-exact only ($\\lambda_{lin}=0$)", seeds("abl22_con_flat_seed{}", range(3)), None),
    "linqxx_full": ("$\\Delta M_x+\\Delta T_w$ + linear $q_{xx}$, whole band", seeds("abl22_tgt_mxtw_osfull_linqxx_seed{}", range(5)), None),
    "qxx_full": ("$+q_{xx}$, whole band", seeds("abl22_in_qxx_osfull_seed{}", range(3)), None),
    "both_full": ("``both'', whole band", seeds("abl22_in_both_osfull_seed{}", range(3)), None),
    "stepb_one": ("Lumped, step bursts, one-step $\\partial_t q$", seeds("stepb_one_lumped_osfull_seed{}", range(5)), None),
    "stepb_e2e": ("Lumped, step bursts, 11-step $\\partial_t q$", seeds("stepb_e2e_lumped_osfull_seed{}", range(5)), None),
    "stepb_linqxx": ("Lumped + linear $q_{xx}$, step bursts, 11-step $\\partial_t q$", seeds("stepb_e2e_linqxx_osfull_seed{}", range(5)), None),
    # ablation about the final model (run_sweep.sh SWEEP=finalabl, 23 Dec), seeds 0-2
    "ablF_qxxnet": ("Final, $q_{xx}$ as network input", seeds("ablF_in_qxxnet_seed{}", range(5)), None),
    "ablF_both": ("Final, neighbourhood inputs, no $q_{xx}$", seeds("ablF_in_both_seed{}", range(3)), None),
    "ablF_forced": ("Final, OS on the forced band", seeds("ablF_con_forced_seed{}", range(3)), None),
    "ablF_flat": ("Final, no OS penalty", seeds("ablF_con_flat_seed{}", range(5)), None),
    "arch3x128_full": ("3 $\\times$ 128, whole band", seeds("abl22_arch_3x128_osfull_lr2e-3_seed{}", range(3)), None),
}


def subset_of(case, lists):
    if case.endswith("_n2"): return "two-wave"
    if any(s in case for s in EXTRAP): return "extrap"
    return "validation" if case in lists["validation"] else "test"


def pclosure(run):
    return run if run == "lavalle" else run + "_sg2"


def finished(d):
    """True once the ROM run in d has written its exit line (unfinished runs are not scored, so not cached)."""
    try:
        with open(os.path.join(d, "run.log")) as f:
            return any(l.startswith("exit") for l in f.readlines()[-5:])
    except OSError:
        return False


# ---------------------------------------------------------------- periodic
def periodic(runs, redo):
    fn = OUT / "periodic_boxes.csv"
    old = pd.read_csv(fn) if fn.exists() and not redo else pd.DataFrame(columns=["case", "closure"])
    have = set(zip(old.case, old.closure))
    lists = {s: [l.strip() for l in open(os.path.join(PC.DNS, "lists", f"{s}.txt")) if l.strip()] for s in ("validation", "test")}
    rows = []
    for case in lists["validation"] + lists["test"]:
        if case.endswith("_n2"): continue
        todo = [pclosure(r) for r in runs if (case, pclosure(r)) not in have
                and finished(os.path.join(PC.OUT, pclosure(r), case))]
        if not todo: continue
        t, h, q, lx, n = PC.load_dns(case); D = PC.stats(case, t, h, q, lx, n); amp = D["hmax"] - D["hmin"]
        for cl in todo:
            r = PC.load_rom(os.path.join(PC.OUT, cl, case))
            if r is None: continue
            R = PC.stats(case, *r, lx, n)
            rows.append(dict(case=case, subset=subset_of(case, lists), closure=cl,
                             g_err=abs(R["growth"] / D["growth"] - 1), hmax_err=abs(R["hmax"] / D["hmax"] - 1),
                             hmin_err=abs(R["hmin"] / D["hmin"] - 1), c_err=abs(R["c_late"] / D["c_late"] - 1),
                             e_h=np.sqrt(np.mean((R["hprof"] - D["hprof"]) ** 2)) / amp,
                             e_q=np.sqrt(np.mean((R["qprof"] - D["qprof"]) ** 2)) / amp))
            print(f"  periodic {cl} {case}", flush=True)
    P = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    P.to_csv(fn, index=False)
    fn = OUT / "merging.csv"
    old = pd.read_csv(fn) if fn.exists() and not redo else pd.DataFrame(columns=["case", "closure"])
    have = set(zip(old.case, old.closure)); rows = []
    for case in MG.CASES:
        D = MG.analyse(*MG.modes("DNS", case))
        for cl in [pclosure(r) for r in runs]:
            if (case, cl) in have: continue
            m = MG.modes(cl, case) if os.path.exists(os.path.join(PC.OUT, cl, case)) else None
            if m is None: continue
            R = MG.analyse(*m)
            rows.append(dict(case=case, closure=cl, sat_ratio=R["sigma_sat"] / D["sigma_sat"],
                             t_merge=R["t_merge"], t_merge_dns=D["t_merge"], t_end=m[0][-1], t_end_dns=MG.modes("DNS", case)[0][-1]))
    M = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    M.to_csv(fn, index=False)
    return P, M


# ---------------------------------------------------------------- oracle
def dns_speed(tD, x, H, m):
    dx = x[1] - x[0]; out = []
    for i in range(0, len(tD) - 1, max(1, len(tD) // 20)):
        j = int(np.argmin(abs(tD - tD[i] - 1.0)))
        if j <= i or abs(tD[j] - tD[i] - 1.0) > 0.05: continue
        hi, hj = H[i], H[j]; a = hi[m] - hi[m].mean(); idx = np.nonzero(m)[0]
        lags = np.arange(0, int(4.0 * (tD[j] - tD[i]) / dx) + 1)
        cc = [np.dot(a, hj[idx + L] - hj[idx + L].mean()) if idx[-1] + L < len(x) else -np.inf for L in lags]
        out.append(lags[int(np.argmax(cc))] * dx / (tD[j] - tD[i]))
    return float(np.median(out))


def oracle_one(d, tD, x, H, m):
    fn = d / "thinfilm_training_data.h5"
    if not fn.exists(): return None
    rows = []
    with h5py.File(fn) as r:
        tR = r["time"][:]
        for tt in np.r_[np.arange(1.0, 99.5, 1.0), 99.9]:   # last saved frame is t - t0 = 99.9
            j = int(np.argmin(abs(tR - tD[0] - tt))); k = int(np.argmin(abs(tD - tR[j])))
            if abs(tR[j] - tD[0] - tt) > 0.06 or abs(tD[k] - tR[j]) > 1e-6: continue
            hr, hd = r["h"][j], H[k]
            if not np.all(np.isfinite(hr)): break
            e = np.sqrt(np.mean((hr[m] - hd[m]) ** 2)) / hd[m].std()
            el, sh = local_align(hr, hd, x, LAM)
            rows.append((tt, e, el, float(np.median(sh)), hr[m].max() / hd[m].max()))
    return np.array(rows) if rows else None


def oracle(runs_dirs, redo):
    fn = OUT / "oracle.csv"
    old = pd.read_csv(fn) if fn.exists() and not redo else pd.DataFrame(columns=["run"])
    todo = [(n, d) for n, d in runs_dirs if n not in set(old.run) and (d / "thinfilm_training_data.h5").exists()]
    rows = []
    if todo:
        f = h5py.File(O / "rom_forcing.h5"); tD, x = f["t"][:], f["x"][:]; H = f["dns/h"]   # frames read on demand
        m = (x > 20) & (x < 760); c = dns_speed(tD, x, H, m)
        for n, d in todo:
            R = oracle_one(d, tD, x, H, m)
            if R is None: continue
            at = lambda t, col: (R[np.argmin(abs(R[:, 0] - t)), col] if abs(R[:, 0] - t).min() < 0.5 else np.nan)  # noqa: E731
            above = R[:, 2] > FLOOR; hz = np.nan
            for i in range(len(R) - HOLD + 1):
                if above[i:i + HOLD].all(): hz = R[i, 0]; break
            if np.isnan(hz): hz = np.inf if R[-1, 0] >= 99.5 else R[-1, 0]   # stopped early: horizon = stop time
            drift = np.polyfit(R[:, 0], R[:, 3], 1)[0]
            row = dict(run=n, t_end=R[-1, 0], horizon=hz, drift_rel=drift / c, c_dns=c)
            for t in (10, 20, 50, 100):
                row[f"pw_{t}"] = at(t, 1); row[f"al_{t}"] = at(t, 2)
            for t in (50, 100):
                row[f"crest_{t}"] = at(t, 4)
            rows.append(row); print(f"  oracle {n}: horizon {hz}, drift {drift / c:+.3f}", flush=True)
        f.close()
    Q = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    Q.to_csv(fn, index=False)
    return Q


# ---------------------------------------------------------------- broadband
def broadband(run):
    if run == "lavalle" or run.startswith("mlp_lumped_s0.5_L10_ext22_osfull_seed"):
        R = pickle.load(open(SC / "paper/broadband_stats.pkl", "rb"))
        key = "lavalle" if run == "lavalle" else "seed" + run[-1]
        v = [R[k]["pdf_dist"] for k in R if k[1] == key]
        return len(v), float(np.mean(v)) if v else np.nan
    fn = BB / f"broadband_upd_{run}_sg2.csv"
    if not fn.exists(): return np.nan, np.nan
    b = pd.read_csv(fn); b = b[b.closure != "DNS"] if "closure" in b else b
    ok = b[(b.t_last >= 1999) & np.isfinite(b.pdf_dist)]
    return len(ok), float(ok.pdf_dist.mean()) if len(ok) == 7 else np.nan


# ---------------------------------------------------------------- summary
def ms(v, fmt=".3f"):
    v = np.asarray([u for u in v if np.isfinite(u)], float)
    if not len(v): return "–"
    return f"{v[0]:{fmt}}" if len(v) == 1 else f"{v.mean():{fmt}} ± {v.std(ddof=1):{fmt}}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--families", nargs="+", default=[k for k in FAMILIES if not k.startswith(("stepb_", "ablF_"))])
    ap.add_argument("--summary", default="summary.md", help="summary file name (use another one with --families)")
    ap.add_argument("--redo", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fams = {k: FAMILIES[k] for k in a.families}
    runs = [r for _, rs, _ in fams.values() for r in rs]
    P, M = periodic(runs, a.redo)
    odirs = [(r, O / "runs/lavalle" if r == "lavalle" else SC / "rom" / r / "oracle") for r in runs]
    odirs += [(k, d) for k, (_, _, d) in fams.items() if d is not None]
    Q = oracle(odirs, a.redo)

    L = []
    L.append("# Controlled a posteriori scores\n\nDefinitions: docs/paper-writing/08-evaluation-metrics.md. "
             "Per seed: median over the boxes of a subset (max where marked); then mean ± sd over seeds.\n")
    # periodic table
    L.append("## Periodic boxes\n")
    hdr = "| Model | seeds | subset | growth | growth max | crest | trough | e_h | e_q | speed |"
    L += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for key, (lab, rs, _) in fams.items():
        for sub in ("validation", "test", "extrap"):
            per = []
            for r in rs:
                s = P[(P.closure == pclosure(r)) & (P.subset == sub)]
                if len(s): per.append(dict(g=s.g_err.median(), gmax=s.g_err.max(), hx=s.hmax_err.median(),
                                           hn=s.hmin_err.median(), eh=s.e_h.median(), eq=s.e_q.median(), c=s.c_err.median()))
            if not per: continue
            f = lambda k: ms([p[k] for p in per])  # noqa: E731
            L.append(f"| {lab} | {len(per)} | {sub} | {f('g')} | {f('gmax')} | {f('hx')} | {f('hn')} | {f('eh')} | {f('eq')} | {f('c')} |")
    L.append("\n## Two-wave boxes (per box: Re20 β45 / Re120 β45 / Re200 β6.4; σ_sat as ROM / DNS; merging time t_merge = first A₁ ≥ 0.3, 'none' if not by the end of the run)\n")
    dm = M.drop_duplicates("case").set_index("case")
    L.append("DNS t_merge: " + " / ".join("none" if not np.isfinite(dm.t_merge_dns[c]) else f"{dm.t_merge_dns[c]:.0f}" for c in MG.CASES) + "\n")
    L += ["| Model | seeds | σ_sat ratio | t_merge |", "|---|---|---|---|"]
    for key, (lab, rs, _) in fams.items():
        s = M[M.closure.isin([pclosure(r) for r in rs])]
        if not len(s): continue
        cell = lambda col, fmt: " / ".join(ms(s[s.case == c][col], fmt) for c in MG.CASES)  # noqa: E731
        tm = " / ".join(", ".join("none" if not np.isfinite(v) else f"{v:.0f}" for v in s[s.case == c].t_merge) for c in MG.CASES)
        L.append(f"| {lab} | {s.closure.nunique()} | {cell('sat_ratio', '.2f')} | {tm} |")
    L.append(f"\n## Oracle (aligned / pointwise error relative to std h_DNS; horizon: e_al > {FLOOR} for {HOLD} time units)\n")
    hdr = "| Model | runs | al 10 | al 20 | al 50 | al 100 | pw 100 | crest 50 | crest 100 | drift (rel. speed) | horizon |"
    L += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for key, (lab, rs, d) in fams.items():
        names = rs + ([key] if d is not None else [])
        s = Q[Q.run.isin(names)]
        if not len(s): continue
        hz = s.horizon.replace(np.inf, 101.0)
        hzs = ", ".join(">100" if v > 100 else f"{v:.0f}" for v in hz)
        L.append(f"| {lab} | {len(s)} | {ms(s.al_10)} | {ms(s.al_20)} | {ms(s.al_50)} | {ms(s.al_100)} | {ms(s.pw_100)} | "
                 f"{ms(s.crest_50, '.2f')} | {ms(s.crest_100, '.2f')} | {ms(s.drift_rel, '+.3f')} | {hzs} |")
    short = Q[Q.t_end < 99.5]
    if len(short):
        L.append("\nStopped before t − t₀ = 100: " + ", ".join(f"{r.run} ({r.t_end:.0f})" for r in short.itertuples()))
    L.append("\n## Broadband (robustness)\n")
    L += ["| Model | cases completed (of 7), per seed | case-mean PDF distance |", "|---|---|---|"]
    for key, (lab, rs, _) in fams.items():
        b = [broadband(r) for r in rs]
        if not b or all(np.isnan(n) for n, _ in b): continue
        L.append(f"| {lab} | {', '.join('–' if np.isnan(n) else str(int(n)) for n, _ in b)} | {ms([v for _, v in b])} |")
    txt = "\n".join(L) + "\n"
    open(OUT / a.summary, "w").write(txt); print(txt); print("wrote", OUT / a.summary)


if __name__ == "__main__":
    main()

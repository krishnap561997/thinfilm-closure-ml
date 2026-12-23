"""A3 admissibility (09-model-evaluation, Stage A): every periodic box and broadband case of a model completes with
finite h, h > 0 and a mean flux of the right sign, within a band of the DNS mean flux.

Per run: completed (run.log "exit 0"), finite (h and q finite at every saved time), h_min over the run, and the
late-time mean flux qbar (space and time mean over the last quarter of the common time window for periodic boxes;
over X0 < x < X1 and t >= T0 for broadband) against the DNS: ratio qbar_ROM / qbar_DNS. A run fails A3 if it did
not complete, is not finite, has h_min <= 0, or has a ratio <= 0 (reversed flux) or |ratio - 1| > --band.
Decided 18 Dec: only in-range cases count for A3; failures on extrapolation cases (Re250, beta 20, Ca 0.002, as in
score_controlled.EXTRAP) are listed separately and reported with the validation results.

    python scripts/paper/a3_admissibility.py [--band 0.2] [--models lavalle mxtw lumped linqxx] [--seeds 0 1 2 3 4] [--from_csv]
(--from_csv: re-apply the criteria to the saved csv without reading the runs again)
Writes $THINFILM_STORE/.../paper/scores/a3_admissibility.csv and prints a per-model summary and the failures.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import h5py
sys.path.insert(0, os.path.dirname(__file__))
from style import SC, ROOT
sys.path.insert(0, str(ROOT / "scripts/periodic")); sys.path.insert(0, str(ROOT / "ml/structured_closure"))
import periodic_compare as PC  # noqa: E402
import broadband as BB  # noqa: E402

OUT = SC / "paper/scores"
NAMES = {"mxtw": "abl22_tgt_mxtw_osfull_seed{}_sg2", "lumped": "mlp_lumped_s0.5_L10_ext22_osfull_seed{}_sg2",
         "linqxx": "abl22_tgt_mxtw_osfull_linqxx_seed{}_sg2",
         "stepb_one": "stepb_one_lumped_osfull_seed{}_sg2", "stepb_e2e": "stepb_e2e_lumped_osfull_seed{}_sg2",
         "stepb_linqxx": "stepb_e2e_linqxx_osfull_seed{}_sg2"}
T0 = 1000.0
EXTRAP = ("Re250_", "_theta20_", "_Ca0_002_")   # outside the training range, as in score_controlled.py


def exit_ok(d):
    try:
        with open(os.path.join(d, "run.log")) as f:
            tail = f.readlines()[-5:]
    except OSError:
        return None
    ex = [l.split()[1] for l in tail if l.startswith("exit") and len(l.split()) > 1]
    return ex[-1] == "0" if ex else None   # None: no exit line (running or killed)


def rom_series(d, x_lo=None, x_hi=None, t0=None):
    """t, per-time spatial mean of q (over x_lo < x < x_hi if given), h_min over the run, all-finite flag."""
    fn = os.path.join(d, "thinfilm_training_data.h5")
    try:
        f = h5py.File(fn)
    except OSError:
        return None
    with f:
        t = f["time"][:]; H, Q = f["h"], f["q"]
        m = slice(None)
        if x_lo is not None:
            x = f["x"][:].ravel(); m = (x > x_lo) & (x < x_hi)
        qm, hmin, fin = np.empty(len(t)), np.inf, True
        for i in range(len(t)):
            h, q = H[i], Q[i]
            fin &= bool(np.isfinite(h).all() and np.isfinite(q).all())
            hmin = min(hmin, float(np.nanmin(h)))
            qm[i] = np.mean(q[m])
    return t, qm, hmin, fin


def periodic_rows(name, band):
    lists = {s: [l.strip() for l in open(os.path.join(PC.DNS, "lists", f"{s}.txt")) if l.strip()] for s in ("validation", "test")}
    rows = []
    for case in lists["validation"] + lists["test"]:
        d = os.path.join(PC.OUT, name, case)
        if not os.path.isdir(d):
            continue
        ok = exit_ok(d); r = rom_series(d)
        row = dict(kind="periodic", model=name, case=case, subset="validation" if case in lists["validation"] else "test",
                   completed=bool(ok), finite=False, h_min=np.nan, qbar_rom=np.nan, qbar_dns=np.nan, ratio=np.nan)
        if r is not None:
            t, qm, hmin, fin = r
            tD, _, qD, _, _ = PC.load_dns(case)
            te = min(t[-1], tD[-1]); ts = te - 0.25 * (te - max(t[0], tD[0]))
            w, wD = (t >= ts) & (t <= te), (tD >= ts) & (tD <= te)
            qr = float(np.nanmean(qm[w])) if w.any() else np.nan
            qd = float(qD[wD].mean()) if wD.any() else np.nan
            row.update(finite=fin, h_min=hmin, qbar_rom=qr, qbar_dns=qd, ratio=qr / qd, t_end=float(t[-1]), t_dns=float(tD[-1]))
        rows.append(row)
    return rows


def broadband_rows(name, band):
    rows = []
    for case in BB.CASES:
        d = os.path.join(BB.OUT, name, case)
        if not os.path.isdir(d):
            continue
        ok = exit_ok(d); r = rom_series(d, BB.X0, BB.X1)
        row = dict(kind="broadband", model=name, case=case, subset="held-out", completed=bool(ok), finite=False,
                   h_min=np.nan, qbar_rom=np.nan, qbar_dns=np.nan, ratio=np.nan)
        if r is not None:
            t, qm, hmin, fin = r
            with h5py.File(os.path.join(BB.CLOSURE_DATA, f"thinfilm_closure_data_{case}.h5")) as f:
                tD, x = f["t"][:], f["x"][:].ravel(); m = (x > BB.X0) & (x < BB.X1); k = tD >= T0
                qd = float(np.asarray(f["q"][:, k])[m].mean())
            w = t >= T0
            qr = float(np.nanmean(qm[w])) if w.any() else np.nan
            row.update(finite=fin, h_min=hmin, qbar_rom=qr, qbar_dns=qd, ratio=qr / qd, t_end=float(t[-1]), t_dns=float(tD[-1]))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", type=float, default=0.2, help="fail if |qbar_ROM / qbar_DNS - 1| > band")
    ap.add_argument("--models", nargs="+", default=["lavalle", "mxtw", "lumped"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--from_csv", action="store_true")
    a = ap.parse_args()
    names = [n for m in a.models for n in (["lavalle"] if m == "lavalle" else [NAMES[m].format(s) for s in a.seeds])]
    if a.from_csv:
        R = pd.read_csv(OUT / "a3_admissibility.csv"); R = R[R.model.isin(names)]
    else:
        rows = []
        for n in names:
            rows += periodic_rows(n, a.band) + broadband_rows(n, a.band)
            print(f"  read {n}", flush=True)
        R = pd.DataFrame(rows)
    R["extrap"] = R.case.apply(lambda c: any(s in c for s in EXTRAP))
    R["completed"] = R.completed.astype(bool); R["finite"] = R.finite.astype(bool)
    R["reversed"] = R.ratio <= 0
    R["out_of_band"] = (R.ratio - 1).abs() > a.band
    R["bad"] = ~R.completed | ~R.finite | ~(R.h_min > 0) | R.reversed | R.out_of_band
    R["fail"] = R.bad & ~R.extrap
    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / "a3_admissibility.csv"
    if fn.exists() and not a.from_csv:   # keep other models' rows; replace only the models run now
        old = pd.read_csv(fn); old = old[~old.model.isin(names)]
        pd.concat([old, R], ignore_index=True).to_csv(fn, index=False)
    elif not a.from_csv:
        R.to_csv(fn, index=False)
    R = R.copy()
    print(f"\nA3, in-range cases only (band |qbar ratio - 1| <= {a.band}); P = periodic, B = broadband; "
          f"counts below are in-range")
    X = R[R.extrap]; R = R[~R.extrap]
    print(f"{'model':48s} {'P runs':>6s} {'B runs':>6s} {'incompl':>7s} {'nonfin':>6s} {'h<=0':>5s} {'rev':>4s} "
          f"{'band':>5s} {'max|r-1|':>8s} {'A3':>4s}")
    for n in names:
        g = R[R.model == n]
        print(f"{n:48s} {(g.kind == 'periodic').sum():6d} {(g.kind == 'broadband').sum():6d} {(~g.completed).sum():7d} "
              f"{(~g.finite).sum():6d} {(~(g.h_min > 0)).sum():5d} {g.reversed.sum():4d} {g.out_of_band.sum():5d} "
              f"{(g.ratio - 1).abs().max():8.3f} {'FAIL' if g.fail.any() else 'pass':>4s}")
    for title, F in (("failures (in range, count for A3)", R[R.fail]), ("extrapolation failures (validation only)", X[X.bad])):
        if not len(F): continue
        print(f"\n{title}:")
        for _, r in F.iterrows():
            why = [w for w, c in (("incomplete", not r.completed), ("non-finite", not r.finite),
                                  ("h<=0", not r.h_min > 0), ("reversed", r.reversed), ("out of band", r.out_of_band)) if c]
            print(f"  {r.model:46s} {r.kind:9s} {r.case:40s} ratio {r.ratio:+.3f} h_min {r.h_min:.3f}  {', '.join(why)}")


if __name__ == "__main__":
    main()

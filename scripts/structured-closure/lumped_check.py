"""Lumped Lavalle residual (data.py target 'lumped') against the term-by-term targets, per case.

Prints per case: rms of each target, NRMSE of lumped vs all_v2 / mxtw (rms difference / rms lumped),
correlation, and the fraction of non-finite points.  Builds (and caches) the lumped targets.

    python scripts/structured-closure/lumped_check.py [--cases ...] [--csv out.csv]
"""
import argparse, csv, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ml/structured_closure"))
import data as D  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--cases", nargs="*"); ap.add_argument("--csv")
a = ap.parse_args()
dev, held = D.split()
cases = a.cases or dev + held
rows = []
print(f"{'case':28s} {'split':5s} {'We':>6s} {'rmsL':>7s} {'rmsV2':>7s} {'rmsMT':>7s} {'nrmV2':>6s} {'corV2':>6s} {'nrmMT':>6s} {'corMT':>6s} {'bad':>5s} {'sec':>5s}")
for c in cases:
    t0 = time.time()
    L = D.load_case(c, 0.5, target="lumped")["S"]; V = D.load_case(c, 0.5, target="all_v2")["S"]
    M = D.load_case(c, 0.5, target="mxtw")["S"]; We = float(L.dtype.type(0)) if False else None
    d = D.load_case(c, 0.5, target="mxtw"); We = float(d["Re"] * d["Ca"])
    ok = np.isfinite(L) & np.isfinite(V) & np.isfinite(M)
    r = lambda v: float(np.sqrt(np.mean(v[ok] ** 2)))
    cor = lambda u, v: float(np.corrcoef(u[ok], v[ok])[0, 1])
    row = dict(case=c, split="dev" if c in dev else "held", We=We, rms_lumped=r(L), rms_v2=r(V), rms_mxtw=r(M),
               nrmse_v2=r(L - V) / r(L), corr_v2=cor(L, V), nrmse_mxtw=r(L - M) / r(L), corr_mxtw=cor(L, M),
               bad=float(1 - ok.mean()))
    rows.append(row)
    print(f"{c:28s} {row['split']:5s} {We:6.3g} {row['rms_lumped']:7.4f} {row['rms_v2']:7.4f} {row['rms_mxtw']:7.4f} "
          f"{row['nrmse_v2']:6.3f} {row['corr_v2']:6.3f} {row['nrmse_mxtw']:6.3f} {row['corr_mxtw']:6.3f} {row['bad']:5.3f} {time.time()-t0:5.0f}", flush=True)
if a.csv:
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

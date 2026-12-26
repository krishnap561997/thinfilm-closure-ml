"""Where the a priori error of the final closure sits and how it moves (06-discussion-conclusions.md §6.2).

e = (dM_x + dT_w) - S_theta for the final model (linqxx, raw closure, seed 0) on the saved fields of closure_xt.py: per burst
case --runs bursts spread over the record, and the 4 dense runs. The target there is filtered with G_0.5, so S_theta is filtered too.
Same functions and definitions as closure_xt.py stats. Check: the lumped error e_Sth on the same subset against stats/summary.csv.
Printed per case: NRMSE; ridge correlation of e (and e_Sth, h) at tau 0.1 and 0.5; variance of e kept by a +-0.49 window;
crest-conditioned mean error, upper crest tercile: position of its positive and negative extreme ahead of the crest (h_N),
and the share of its square within 0-5 h_N ahead.

    python scripts/paper/closure_error_final.py [--part 0 --of 2] [--seed 0] [--runs 2]
The numbers in §6.2 use --runs 5 (about 3 min as two parallel parts; --runs 2 about 1 min).
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/burst"), str(ROOT / "ml/structured_closure"), str(ROOT / "scripts/paper")]
import closure_xt as X  # noqa: E402
import solitary as SO  # noqa: E402
from style import SC, FINAL  # noqa: E402
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--part", type=int, default=0); ap.add_argument("--of", type=int, default=1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--runs", type=int, default=2); a = ap.parse_args()
clo = SO.Closure(str(SC / "runs" / FINAL.format(a.seed) / "rom/sc_flatmlp.txt")); EDGE = 40
X.AUTOS, X.CROSS = ["h", "eF", "eL"], []


class Par:
    def __init__(self, z): self.Re, self.Ca = float(z["Re"]), float(z["Ca"]); b = float(z["beta"]); self.theta = np.radians(b) if b > 2 else b


def load(fn):
    z = dict(np.load(fn)); P = Par(z); dx = float(z["x"][1] - z["x"][0]); h, q = z["h"].astype(float), z["q"].astype(float)
    S = -np.stack([clo.add(h[k], q[k], dx, P) for k in range(len(h))])          # add() returns the term of q_t, i.e. -S
    T = (z["Mx"] + z["Tw"]).astype(float); s = slice(EDGE, -EDGE)               # EDGE: the periodic derivative wraps there
    r = dict(x=z["x"][s], tau=z["tau"], c=z["c"], h=h[:, s], T=T[:, s], eF=(T - gaussian_filter1d(S, 0.5 / dx, axis=1))[:, s],
             eL=(z["S"] - z["Sth"])[:, s])
    r["raw"] = (T - S)[:, s]; return r


print(f"{'case':30s} {'nrmse':>6s} {'(unf.)':>6s} | e ridge .1/.5 | lumped .1/.5 (saved) | h .5 | kept .49 | crest: x(+max) x(-max) share")
import csv  # noqa: E402
old = {(r["kind"], r["case"]): r for r in csv.DictReader(open(X.OUT / "stats/summary.csv")) if r["field"] == "eSth"}
for i, (kind, case) in enumerate(X.all_cases()):
    if i % a.of != a.part: continue
    fs = sorted((X.OUT / "fields" / kind / case).glob("run_t*.npz")); fs = [fs[j] for j in np.unique(np.linspace(0, len(fs) - 1, a.runs).astype(int))]
    rs = [load(f) for f in fs]; dt = float(np.median(np.diff(rs[0]["tau"]))); dx = float(rs[0]["x"][1] - rs[0]["x"][0])
    cat = lambda k: np.concatenate([r[k].ravel() for r in rs]); T = cat("T"); rms = lambda v: np.sqrt(np.nanmean(v ** 2))  # noqa: E731
    Z = X.normalise(rs, X.AUTOS); lags = [0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]; nxi = 150
    R, _ = X.corr_maps(Z, lags, nxi); tau = np.array(lags) * dt; xi = np.arange(-nxi, nxi + 1) * dx
    v = {k: X.ridge(R[(k, k)], xi, tau)[1] for k in X.AUTOS}; g = lambda k, t: np.interp(t, tau, v[k])  # noqa: E731
    kept = X.window_kept(Z, ["eF"], [0.49], dt)["eF"].get(0.49, np.nan)
    c = X.crest_average(rs, ["h", "eF"]); line = "no crests"
    if c:
        e = c["crest_eF"][2]; xc = (np.arange(len(e)) - len(e) // 2) * dx
        line = f"{xc[e.argmax()]:5.1f} {xc[e.argmin()]:5.1f} {np.sum(e[(xc >= 0) & (xc <= 5)] ** 2) / np.sum(e ** 2):.2f}"
    o = old.get((kind, case)); so = f"{float(o['ridge_0.5']):.2f}" if o else "-"
    print(f"{kind + ' ' + case:30s} {rms(cat('eF')) / rms(T):6.3f} {rms(cat('raw')) / rms(T):6.3f} | {g('eF', .1):.2f} {g('eF', .5):.2f} | "
          f"{g('eL', .1):.2f} {g('eL', .5):.2f} ({so}) | {g('h', .5):.2f} | {kept:.2f} | {line}", flush=True)

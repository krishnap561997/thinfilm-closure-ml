"""Safeguard activity (09-model-evaluation, rule 10): how much the _sg2 safeguard changes the closure on the states of the
safeguarded runs that are ranked (periodic boxes and broadband cases).

For each run, at n_snap saved times in the scoring window (periodic: last quarter of the run; broadband: t >= 1000,
X0 < x < X1), the closure source is evaluated twice on the same (h, q): with the safeguard (sc_flatmlp_sg2.txt) and
without (sc_flatmlp.txt), using solitary.Closure (numpy copy of FlatMLPClosure::add_source, linqxx term included).
  act  = ||S_raw - S_sg2|| / ||S_raw||   (L2 over cells and snapshots)
  f_w  = fraction of cell-snapshots where the taper/fade/envelope weight w < 0.99
  w_min
A run is "mostly inactive" if act <= --tol (default 0.05).

    python scripts/paper/sg2_activity.py [--models lumped mxtw linqxx] [--seeds 0 1 2 3 4] [--n_snap 20] [--tol 0.05]
Writes $THINFILM_STORE/.../paper/scores/sg2_activity.csv and prints a per-model summary and the active runs.
"""
import argparse, os, re, sys
import numpy as np
import pandas as pd
import h5py
sys.path.insert(0, os.path.dirname(__file__))
from style import SC, ROOT
sys.path.insert(0, str(ROOT / "scripts/periodic")); sys.path.insert(0, str(ROOT / "ml/structured_closure"))
import periodic_compare as PC  # noqa: E402
import broadband as BB  # noqa: E402
import solitary as S  # noqa: E402

OUT = SC / "paper/scores"
BASE = {"mxtw": "abl22_tgt_mxtw_osfull_seed{}", "lumped": "mlp_lumped_s0.5_L10_ext22_osfull_seed{}",
        "linqxx": "abl22_tgt_mxtw_osfull_linqxx_seed{}",
        "stepb_one": "stepb_one_lumped_osfull_seed{}", "stepb_e2e": "stepb_e2e_lumped_osfull_seed{}",
        "stepb_linqxx": "stepb_e2e_linqxx_osfull_seed{}"}
EXTRAP = ("Re250_", "_theta20_", "_Ca0_002_")
T0 = 1000.0


def params(case):
    m = re.match(r"Re(\d+)_Ca(\d+)_(\d+)_theta(\d+)(?:_(\d+))?", case)
    Re, Ca = float(m.group(1)), float(f"{m.group(2)}.{m.group(3)}")
    beta = float(m.group(4) + ("." + m.group(5) if m.group(5) else ""))
    return S.Params(Re, Ca, beta)


def activity(fn, case, raw, sg, n_snap, t_lo=None, xr=None):
    P = params(case)
    with h5py.File(fn) as f:
        t, x = f["time"][:], f["x"][:].ravel()
        dx = float(x[1] - x[0])
        lo = t_lo if t_lo is not None else t[-1] - 0.25 * (t[-1] - t[0])
        idx = np.where(t >= lo)[0]
        if not len(idx):
            return None
        idx = idx[np.linspace(0, len(idx) - 1, min(n_snap, len(idx))).astype(int)]
        m = np.ones(len(x), bool) if xr is None else (x > xr[0]) & (x < xr[1])
        num = den = 0.0; nw = nc = 0; wmin = 1.0
        for i in idx:
            h, q = f["h"][i].ravel(), f["q"][i].ravel()
            if not (np.isfinite(h).all() and np.isfinite(q).all()):
                return None
            info = {}
            sr, ss = raw.add(h, q, dx, P), sg.add(h, q, dx, P, info)
            num += float(((sr - ss)[m] ** 2).sum()); den += float((sr[m] ** 2).sum())
            w = info["w"][m]; nw += int((w < 0.99).sum()); nc += w.size; wmin = min(wmin, float(w.min()))
    return dict(act=np.sqrt(num / max(den, 1e-300)), f_w=nw / nc, w_min=wmin, n_snap=len(idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lumped", "mxtw", "linqxx"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n_snap", type=int, default=20)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--csv", default="sg2_activity.csv", help="output name under paper/scores")
    a = ap.parse_args()
    lists = {s: [l.strip() for l in open(os.path.join(PC.DNS, "lists", f"{s}.txt")) if l.strip()] for s in ("validation", "test")}
    rows = []
    for mdl in a.models:
        for s in a.seeds:
            base = BASE[mdl].format(s); rom = os.path.join(S.RUNS, base, "rom")
            raw, sg = S.Closure(os.path.join(rom, "sc_flatmlp.txt")), S.Closure(os.path.join(rom, "sc_flatmlp_sg2.txt"))
            name = base + "_sg2"
            for case in lists["validation"] + lists["test"]:
                fn = os.path.join(PC.OUT, name, case, "thinfilm_training_data.h5")
                if os.path.exists(fn):
                    r = activity(fn, case, raw, sg, a.n_snap)
                    if r: rows.append(dict(model=mdl, seed=s, kind="periodic", case=case, **r))
            for case in BB.CASES:
                fn = os.path.join(BB.OUT, name, case, "thinfilm_training_data.h5")
                if os.path.exists(fn):
                    r = activity(fn, case, raw, sg, a.n_snap, t_lo=T0, xr=(BB.X0, BB.X1))
                    if r: rows.append(dict(model=mdl, seed=s, kind="broadband", case=case, **r))
            print(f"  done {name}", flush=True)
    R = pd.DataFrame(rows)
    R["extrap"] = R.case.apply(lambda c: any(x in c for x in EXTRAP))
    R["active"] = R.act > a.tol
    OUT.mkdir(parents=True, exist_ok=True); R.to_csv(OUT / a.csv, index=False)
    I = R[~R.extrap]
    print(f"\nsg2 activity, in-range runs (act = ||S_raw - S_sg2|| / ||S_raw||; active if > {a.tol})")
    print(f"{'model':8s} {'seed':>4s} {'kind':10s} {'n':>3s} {'act med':>8s} {'act max':>8s} {'f_w med':>8s} {'w_min':>6s} {'active':>6s}")
    for (mdl, s, k), g in I.groupby(["model", "seed", "kind"]):
        print(f"{mdl:8s} {s:4d} {k:10s} {len(g):3d} {g.act.median():8.4f} {g.act.max():8.4f} {g.f_w.median():8.4f} "
              f"{g.w_min.min():6.3f} {g.active.sum():6d}")
    A = I[I.active].sort_values("act", ascending=False)
    if len(A):
        print("\nactive in-range runs:")
        for _, r in A.iterrows():
            print(f"  {r.model:7s} seed {r.seed} {r.kind:9s} {r.case:40s} act {r.act:.3f} f_w {r.f_w:.3f} w_min {r.w_min:.3f}")
    X = R[R.extrap & R.active]
    print(f"\nextrapolation runs active: {len(X)} of {R.extrap.sum()}")


if __name__ == "__main__":
    main()

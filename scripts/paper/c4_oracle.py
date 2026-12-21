"""C4 (09-model-evaluation, Stage C): long-time shape and phase in the oracle, from oracle_errors.npz.
Per run: aligned error e_al (time mean over 0-100 and at 50, 100), crest ratio max h_ROM / max h_DNS at t - t0 = 50 and
100, and the predictability horizon (08-evaluation-metrics §2): first t - t0 after which e_al stays above 0.24 for
5 consecutive time units ("> 100" if never). A run that stops early (blow-up) has horizon = its stop time.

    python scripts/paper/c4_oracle.py [--thr 0.24] [--hold 5]
Writes $THINFILM_STORE/.../paper/scores/c4_oracle.csv.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from style import SC

RUNS = ["lavalle", "TwMx"] + [f"seed{k}" for k in range(5)] + [f"mxtw{k}" for k in range(5)] + [f"linq{k}" for k in range(5)]
LABEL = {"lavalle": "Lavalle", "TwMx": "exact dMx+dTw"}
LABEL.update({f"seed{k}": f"lumped seed {k}" for k in range(5)})
LABEL.update({f"mxtw{k}": f"mxtw seed {k}" for k in range(5)})
LABEL.update({f"linq{k}": f"linqxx seed {k}" for k in range(5)})


def horizon(t, e, thr, hold):
    above = np.isfinite(e) & (e > thr)
    for i in range(len(t)):
        if above[i]:
            j = np.searchsorted(t, t[i] + hold)
            if j >= len(t):          # not enough record left to confirm: counts only if the run stopped (blow-up)
                return t[i] if t[-1] < 99 else np.inf
            if above[i:j + 1].all():
                return t[i]
    return t[-1] if t[-1] < 99 else np.inf


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--thr", type=float, default=0.24); ap.add_argument("--hold", type=float, default=5.0)
    a = ap.parse_args()
    Z = np.load(SC / "paper/oracle_errors.npz", allow_pickle=True)
    rows = []
    for r in RUNS:
        if r not in Z.files:
            continue
        R = Z[r]; R = R[np.isfinite(R[:, 2])]
        t, e, cr = R[:, 0], R[:, 2], R[:, 3]
        at = lambda v, T: float(v[np.argmin(np.abs(t - T))]) if t[-1] >= T - 0.2 else np.nan  # noqa: E731
        rows.append(dict(run=r, model=LABEL[r], t_end=float(t[-1]), e_mean=float(e.mean()), e50=at(e, 50), e100=at(e, 100),
                         crest50=at(cr, 50), crest100=at(cr, 100), horizon=horizon(t, e, a.thr, a.hold)))
    D = pd.DataFrame(rows)
    out = SC / "paper/scores/c4_oracle.csv"; D.to_csv(out, index=False)
    fmt = lambda v: "> 100" if np.isinf(v) else f"{v:.1f}"  # noqa: E731
    print(f"C4 oracle (horizon: e_al > {a.thr} for {a.hold} time units)")
    print(f"{'model':18s} {'t_end':>6s} {'e_mean':>7s} {'e50':>6s} {'e100':>6s} {'crest50':>8s} {'crest100':>9s} {'horizon':>8s}")
    for _, r in D.iterrows():
        print(f"{r.model:18s} {r.t_end:6.1f} {r.e_mean:7.3f} {r.e50:6.3f} {r.e100:6.3f} {r.crest50:8.3f} {r.crest100:9.3f} {fmt(r.horizon):>8s}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

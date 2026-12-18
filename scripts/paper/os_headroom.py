"""Headroom of the OS penalty: linear growth error of trained models against Orr-Sommerfeld at all 85 OS parameter
points, next to the best any (a, b, c, d) closure can do (direct least-squares fit, linear_targets_ext.csv).
Error = max |k_i - k_i,OS| / max |k_i,OS| over 20 frequencies (train.roots and linear_targets_ext.py use the same
metric); 'full' = 0.05-0.95 omega_c, 'band' = forced band (to min(2 omega_max, 0.95 omega_c)).
The model's dispersion includes its input filter (sigma); the direct fit does not.
    python scripts/paper/os_headroom.py [RUN ...]
"""
import json, math, os, sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.dirname(__file__))
from style import ROOT, STORE
sys.path.insert(0, str(ROOT / "ml/structured_closure"))
import data as D  # noqa: E402
import train as TR  # noqa: E402
from model import load_run  # noqa: E402

FITS = os.path.join(STORE, "analysis/orr_sommerfeld/linear_targets_ext.csv")
RUNS = [f"mlp_lumped_s0.5_L10_ext22_osfull_seed{k}" for k in range(5)] + \
       [f"mlp_lumped_s0.5_L10_ext22_seed{k}" for k in range(3)]
BINS = [(0, 5), (5, 15), (15, 30), (30, 70)]


def errors(run, osfile, sigma=0.5):
    model, cfg = load_run(os.path.join(D.BASE, "runs", run)); model.eval(); sigma = cfg.get("sigma", sigma)
    js = json.load(open(os.path.join(D.BASE, osfile)))
    meta = []
    for c, r in sorted(js.items()):
        if "error" in r: continue
        b = math.radians(r["beta_deg"])
        meta.append(dict(case=c, Re=r["Re"], Ca=r["Ca"], beta=b, cotb=1 / math.tan(b), We=r["Re"] * r["Ca"],
                         p=D.pfeat(r["Re"], r["Ca"], b)))
    TR.OS_FILE = osfile
    tg = TR.os_targets(meta, torch.device("cpu"))
    C = dict(Re=torch.tensor([m["Re"] for m in meta], dtype=torch.float64),
             cotb=torch.tensor([m["cotb"] for m in meta], dtype=torch.float64),
             p=torch.tensor(np.stack([m["p"] for m in meta]), dtype=torch.float64))
    return {m["case"]: TR.roots(model, C, tg, sigma, i)[0] for i, m in enumerate(meta)}


def main():
    runs = sys.argv[1:] or RUNS
    F = pd.read_csv(FITS).set_index("case")
    rows = []
    for run in runs:
        for band, osf in (("full", "os_dispersion_full.json"), ("band", "os_dispersion.json")):
            for c, e in errors(run, osf).items():
                rows.append(dict(run=run, band=band, case=c, err=e))
    R = pd.DataFrame(rows)
    R["delta"] = R.case.map(F.delta_lin); R["fit"] = [F.loc[c, f"{b}_abcd_err_ki"] for c, b in zip(R.case, R.band)]
    R["fit_e"] = [F.loc[c, f"{b}_abcde_err_ki"] for c, b in zip(R.case, R.band)]
    R["bin"] = pd.cut(R.delta, [b[0] for b in BINS] + [BINS[-1][1]], right=False)
    R.to_csv(os.path.join(D.BASE, "paper/os_headroom.csv"), index=False)
    fam = lambda r: "full band (final)" if "osfull" in r else "forced band"  # noqa: E731
    R["family"] = R.run.map(fam)
    for band in ("full", "band"):
        print(f"\n== error over the {'whole band (0.05-0.95 w_c)' if band == 'full' else 'forced band'}: median per delta bin; n < 0.10 of {R[(R.band == band)].case.nunique()}")
        S = R[R.band == band]
        f0 = S.drop_duplicates("case")
        print(f"{'':34s}" + "".join(f"{str(b):>11s}" for b in f0.bin.cat.categories) + "   n<0.10")
        print(f"{'best abcd fit':34s}" + "".join(f"{v:11.3f}" for v in f0.groupby('bin', observed=False).fit.median()) + f"   {(f0.fit < 0.1).sum():3d}")
        print(f"{'best abcd + q_xx fit':34s}" + "".join(f"{v:11.3f}" for v in f0.groupby('bin', observed=False).fit_e.median()) + f"   {(f0.fit_e < 0.1).sum():3d}")
        for run in runs:
            s = S[S.run == run]
            print(f"{run.replace('mlp_lumped_s0.5_L10_', ''):34s}" + "".join(f"{v:11.3f}" for v in s.groupby('bin', observed=False).err.median())
                  + f"   {(s.err < 0.1).sum():3d}   excess over fit, median {np.median(s.err - s.fit):+.3f}")
    print("\nper-case excess (model - best abcd fit), whole band, final seed 0, largest 10:")
    s = R[(R.band == "full") & (R.run == runs[0])].assign(ex=lambda d: d.err - d.fit).sort_values("ex", ascending=False)
    print(s[["case", "delta", "fit", "err", "ex"]].head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Phase 0 of docs/plans/rollout-training-plan.md: does the short dense-restart error predict the closed-loop scores?

6 model families x 5 seeds, all with _sg2 (saved scores only, nothing is run). Predictors: h error of the dense restarts
at T = 1, 2, 5, 9.9 (mean over the 3 cases of err / Lavalle's err at the same T) and the held-out a priori NRMSE.
Outcomes: periodic validation growth error and e_h (box mean), broadband PDF distance (7-case mean), oracle aligned error.
  across : Spearman over the 30 models. NRMSE is left out: the lumped and dMx + dTw targets have different noise.
  within : ranks taken inside each family, centred, pooled over the 6 families; does it pick the better seed?
p: one-sided permutation test (positive association). The across test treats the 30 models as independent (optimistic).

    python scripts/rollout/phase0_predictive.py     # also writes paper/scores/rollout_phase0.csv
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
from style import SC  # noqa: E402
P = SC / "paper/scores"
FAM = {"lumped": "mlp_lumped_s0.5_L10_ext22_osfull_seed{}", "mxtw": "abl22_tgt_mxtw_osfull_seed{}",
       "linqxx": "abl22_tgt_mxtw_osfull_linqxx_seed{}", "sb_one": "stepb_one_lumped_osfull_seed{}",
       "sb_e2e": "stepb_e2e_lumped_osfull_seed{}", "sb_linqxx": "stepb_e2e_linqxx_osfull_seed{}"}
TS = (1, 2, 5, 9.9)
rng = np.random.default_rng(0)

de = pd.read_csv(P / "stepb5/dense.csv").drop_duplicates(["case", "closure", "elapsed"])
bb = pd.read_csv(P / "stepb5/broadband.csv").drop_duplicates(["case", "closure"])
pb = pd.read_csv(P / "periodic_boxes.csv"); pb = pb[pb.subset == "validation"]
ora = pd.read_csv(P / "oracle.csv").drop_duplicates("run").set_index("run"); a3 = pd.read_csv(P / "a3_admissibility.csv")
de["T"] = de.elapsed.round(1)
E = de[de["T"].isin(TS)].pivot_table(index=["closure", "case"], columns="T", values="err")
rows = []
for f, pat in FAM.items():
    for s in range(5):
        n = pat.format(s); c = n + "_sg2"; r = dict(family=f, seed=s)
        rel = E.loc[c] / E.loc["lavalle"]
        for t in TS:
            r[f"T{t:g}"] = rel[t].mean()
            for case in rel.index: r[f"T{t:g} {case[:5]}"] = rel.loc[case, t]
        ev = json.load(open(SC / "runs" / n / "metrics.json"))["eval"]; r["nrmse"] = np.mean([v["nrmse"] for v in ev.values()])
        q = pb[pb.closure == c]; assert len(q) == 11, (c, len(q)); r["per_growth"], r["per_eh"] = q.g_err.mean(), q.e_h.mean()
        q = bb[bb.closure == c]; assert len(q) == 7, (c, len(q)); r["broadband"] = q.pdf_dist.mean()
        r["oracle100"] = ora.al_100.get(c, np.nan)
        q = a3[(a3.model == c)]; r["a3_bad"] = bool((q["bad"].astype(bool) & ~q["extrap"].astype(bool)).any())
        rows.append(r)
D = pd.DataFrame(rows); D.to_csv(P / "rollout_phase0.csv", index=False)
OUTC = ("per_growth", "per_eh", "broadband", "oracle100")


def perm_test(groups, n=20000):
    """rho of the pooled, group-centred ranks and its one-sided p, permuting x inside each group (vectorised)."""
    xs = [rankdata(u) - (len(u) + 1) / 2 for u, _ in groups]; ys = [rankdata(v) - (len(v) + 1) / 2 for _, v in groups]
    den = np.sqrt(sum(u @ u for u in xs) * sum(v @ v for v in ys)); r = sum(u @ v for u, v in zip(xs, ys)) / den
    null = sum(rng.permuted(np.tile(u, (n, 1)), axis=1) @ v for u, v in zip(xs, ys)) / den
    return r, (1 + np.sum(null >= r - 1e-12)) / (n + 1)


def across(d, x, y, n=20000):
    return perm_test([(d[x].values, d[y].values)], n)


def within(d, x, y, n=20000):
    return perm_test([(q[x].values, q[y].values) for _, q in d.groupby("family")], n)


def table(d, title):
    d = d.dropna(subset=list(OUTC)); print(f"\n== {title}: {len(d)} models; rho (p)")
    print(f"{'':16s}" + "".join(f"{o:>16s}" for o in OUTC))
    for lab, fn in (("across", across), ("within", within)):
        for x in [f"T{t:g}" for t in TS] + (["nrmse"] if lab == "within" else []):
            print(f"{lab} {x:9s}" + "".join("{:9.2f} ({:.3f})".format(*fn(d, x, o)) for o in OUTC))


if __name__ == "__main__":
    pd.set_option("display.width", 200); num = [f"T{t:g}" for t in TS] + ["nrmse", *OUTC]
    print("family means (dense errors relative to Lavalle)\n", D.groupby("family", sort=False)[num].mean().round(3).to_string())
    print("\nseed sd / family mean\n", (D.groupby("family", sort=False)[num].std() / D.groupby("family", sort=False)[num].mean()).round(2).to_string())
    print("\nmissing:", D[num].isna().sum()[lambda v: v > 0].to_dict(), " A3 failures:", D[D.a3_bad][["family", "seed"]].values.tolist())
    table(D, "all"); table(D[~D.a3_bad], "without A3 failures")
    table(D[~D.family.str.startswith("sb")], "without step-burst families")
    print("\nper dense case, within-family rho")
    for case in ("Re020", "Re120", "Re040"):
        for t in TS: print(f"  {case} T{t:<4g}" + "".join("{:9.2f} ({:.3f})".format(*within(D.dropna(subset=list(OUTC)), f"T{t:g} {case}", o)) for o in OUTC))
    print("\nwithin-family rho between horizons (T1 vs T5, T1 vs T9.9, T5 vs T9.9):", *("%.2f" % within(D, a, b, 1)[0] for a, b in (("T1", "T5"), ("T1", "T9.9"), ("T5", "T9.9"))))

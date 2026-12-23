"""Seeds 0-2 of the step-burst models against the reference models, on equal seeds (docs/plans/step-burst-plan.md, task 5).

Reads the outputs of ml/structured_closure/score_stepb.sh (paper/scores/stepb, stepb_linqxx, and the shared periodic_boxes,
oracle and a3 csvs); prints per-seed values and mean +- sd. Lower is better except crest ratios (1) and horizon.
    python scripts/paper/stepb_table.py                 # seeds 0-2 (23 Dec result)
    python scripts/paper/stepb_table.py stepb5 5        # seeds 0-4, scores in paper/scores/stepb5, with the oracle under _sg2
"""
import os, re, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from style import SC

P = SC / "paper/scores"
DIRS = [sys.argv[1]] if len(sys.argv) > 1 else ["stepb", "stepb_linqxx"]
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
M = {"Lavalle": None, "lumped": "mlp_lumped_s0.5_L10_ext22_osfull_seed{}", "mxtw": "abl22_tgt_mxtw_osfull_seed{}",
     "linqxx": "abl22_tgt_mxtw_osfull_linqxx_seed{}", "sb_one": "stepb_one_lumped_osfull_seed{}",
     "sb_e2e": "stepb_e2e_lumped_osfull_seed{}", "sb_linqxx": "stepb_e2e_linqxx_osfull_seed{}"}
SGK = {"lumped": "lumped", "mxtw": "mxtw", "linqxx": "linqxx", "stepb_one": "sb_one", "stepb_e2e": "sb_e2e", "stepb_linqxx": "sb_linqxx"}
rd = lambda f: pd.concat([pd.read_csv(P / d / f) for d in DIRS], ignore_index=True)  # noqa: E731
bb = rd("broadband.csv").drop_duplicates(["case", "closure"]); de = rd("dense.csv").drop_duplicates(["case", "closure", "elapsed"])
sg = rd("sg2_activity.csv").drop_duplicates(["model", "seed", "kind", "case"]); sg["m"] = sg.model.map(SGK)
pb = pd.read_csv(P / "periodic_boxes.csv"); ora = pd.read_csv(P / "oracle.csv"); a3 = pd.read_csv(P / "a3_admissibility.csv")
comb = {}
for d in DIRS:
    run = None
    for l in open(P / d / "rom_tests.txt"):
        if l.startswith("====="): run = l.split()[1]
        m = re.match(r"comb (Re\d+)\S+ .*median/max ([\d.]+)/([\d.]+) \(Lavalle ([\d.]+)", l)
        if m: comb[run, m[1]] = float(m[2])
names = lambda m, s: "lavalle" if M[m] is None else M[m].format(s)  # noqa: E731
sfx = lambda n: n if n == "lavalle" else n + "_sg2"  # noqa: E731
act = sg[(sg.kind == "broadband") & sg.active]
rows = {}
for m in M:
    for s in range(1 if M[m] is None else NS):
        n, c = names(m, s), sfx(names(m, s)); r = {}
        for sub in ("validation", "test"):
            q = pb[(pb.closure == c) & (pb.subset == sub)]
            for k in ("g_err", "hmax_err", "hmin_err", "e_h", "c_err"): r[f"per {sub[:4]} {k}"] = q[k].median()
        for R in ("Re020", "Re120", "Re200"): r[f"comb {R}"] = comb.get((n, R), np.nan)
        o = ora[ora.run == n]
        for k in ("al_10", "al_50", "al_100", "crest_100", "horizon", "t_end"): r[f"oracle {k}"] = o[k].iloc[0] if len(o) else np.nan
        o = ora[ora.run == c] if M[m] else o
        for k in ("al_10", "al_50", "al_100", "crest_100", "t_end"): r[f"oracle sg2 {k}"] = o[k].iloc[0] if len(o) else np.nan
        q = bb[bb.closure == c].set_index("case").pdf_dist; r["bb pdf all7"] = q.mean() if len(q) == 7 else np.nan
        r["bb worst case"] = q.max(); r["bb n sg2-active"] = len(act[(act.m == m) & (act.seed == s)])
        for t in (1, 5, 9.9): r[f"dense h err t={t}"] = de[(de.closure == c) & (abs(de.elapsed - t) < 0.02)].err.mean()
        q = a3[a3.model == c]; r["A3 fails"] = q.fail.sum(); rows[m, s] = r
T = pd.DataFrame(rows).T
print(f"{'':24s}" + "".join(f"{m:>17s}" for m in M))
for k in T.columns:
    out = []
    for m in M:
        v = T.loc[m][k].astype(float).replace(np.inf, 101).values; g = v[np.isfinite(v)]
        out.append("-" if not len(g) else f"{g[0]:.3f}" if len(v) == 1 else f"{g.mean():.3f}±{g.std(ddof=1) if len(g) > 1 else 0:.3f}" + (f"({len(g)})" if len(g) < NS else ""))
    print(f"{k:24s}" + "".join(f"{x:>17s}" for x in out))
print("\nper seed"); print(T[["bb pdf all7", "bb n sg2-active", "oracle t_end", "oracle horizon", "dense h err t=9.9", "per test e_h", "per vali e_h", "A3 fails"]].round(3).to_string())
B = bb.assign(m=bb.closure.map({sfx(names(m, s)): m for m in M for s in range(NS)})); B = B[B.m.notna()]
print("\nbroadband PDF distance per case, seed mean"); print(B.groupby(["case", "m"]).pdf_dist.mean().unstack()[list(M)].round(3).to_string())
print("\nbroadband sg2-active seeds per case"); print(act.groupby(["case", "m"]).size().unstack(fill_value=0).to_string())
E = de[abs(de.elapsed - 9.9) < 0.02]; E = E.assign(m=E.closure.map({sfx(names(m, s)): m for m in M for s in range(NS)}))
print("\ndense h error at 9.9, per case, seed mean"); print(E.groupby(["case", "m"]).err.mean().unstack().round(3).to_string())
T.to_csv(P / ("stepb_table.csv" if NS == 3 else f"stepb_table_{DIRS[0]}.csv"))

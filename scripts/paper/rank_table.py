"""Stage D table and seed rule of docs/paper-writing/09-model-evaluation.md, from the saved scores (paper/scores).

Rows (validation data only; broadband, periodic test and extrapolation boxes are never read for the ranking):
  B2  comb growth error vs OS: median and max over modes at Re 20, 120, 200
  B3  median |error| in range of k_c, c_c, peak growth, k_max
  C1  periodic validation boxes: growth (early nonlinear, 22 Dec), crest, trough, speed, e_h, e_q;
      median over the 11 boxes, as in 09 §1 and summary.md
  C3  tail length, median |error| over the in-range cases
  C4  oracle: time-mean aligned error, crest ratio (mean of |ratio - 1| at t - t0 = 50, 100), horizon
Seed rule (a): among the seeds passing Stage A (A1 flat film, A3 mean flux in range, A4(a) oracle completes), rank on every
sub-metric (ties share the mean rank, a missing value ranks last), average within a criterion, then over the five criteria; lowest
wins, ties go to the C rows. Sensitivity: other weightings, z-scores instead of ranks, leave one criterion out.

    python scripts/paper/rank_table.py            # writes paper/scores/stage_d.csv and seed_rank.csv
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import SC, FINAL, MXTW  # noqa: E402
LQ = "abl22_tgt_mxtw_osfull_linqxx_seed{}"
P = SC / "paper/scores"
MODELS = {"lumped": FINAL, "mxtw": MXTW, "linqxx": LQ}
SHORT = {"lumped": "seed", "mxtw": "mxtw", "linqxx": "linq"}

comb, flat, run = {}, {}, None
for l in open(P / "stepb5/rom_tests.txt"):
    if l.startswith("====="): run = l.split()[1]
    m = re.match(r"comb (Re\d+)\S+ .*median/max ([\d.]+)/([\d.]+) \(Lavalle ([\d.]+)/([\d.]+)", l)
    if m:
        comb[run, m[1]] = (float(m[2]), float(m[3])); comb.setdefault(("lavalle", m[1]), []).append((float(m[4]), float(m[5])))
    m = re.match(r"uniform: max\|h-1\| (\S+)", l)
    if m: flat[run] = float(m[1])
a3 = pd.read_csv(P / "a3_admissibility.csv"); b3 = pd.read_csv(P / "b3_neutral.csv"); per = pd.read_csv(P / "periodic_boxes.csv")
c3 = pd.read_csv(P / "c3_tails.csv"); c4 = pd.read_csv(P / "c4_oracle.csv").set_index("run")
b3 = b3[b3.in_range]; c3 = c3[~c3.extrap]; per = per[per.subset == "validation"]


def row(name, key, stat="median"):
    r = {}
    for R in ("Re020", "Re120", "Re200"):
        v = comb.get((name, R), (np.nan, np.nan)); v = np.mean(v, axis=0) if name == "lavalle" else v
        r[f"B2 {R} med"], r[f"B2 {R} max"] = v
    b = b3[b3.model == name]
    for k, n in (("ek", "k_c"), ("ec", "c_c"), ("ew", "w_max"), ("ekm", "k_max")): r[f"B3 {n}"] = b[k].abs().median()
    q = per[per.closure == (name if name == "lavalle" else name + "_sg2")]; assert len(q) == 11, (name, len(q))
    for k in ("g_err", "hmax_err", "hmin_err", "c_err", "e_h", "e_q"): r[f"C1 {k}"] = getattr(q[k], stat)()
    r["C3 tail"] = c3[c3.model == name].e_tail.abs().median()
    o = c4.loc[key]; r["C4 e_mean"] = o.e_mean if o.t_end > 99 else np.nan
    r["C4 crest"] = (abs(o.crest50 - 1) + abs(o.crest100 - 1)) / 2; r["C4 -horizon"] = -o.horizon if o.t_end > 99 else np.nan
    return r


def stage_a(name, key):
    bad = a3[(a3.model == name) | (a3.model == name + "_sg2")]; assert len(bad) >= 29, (name, len(bad), sorted(a3.model.unique())[:6])
    bad = bad[bad["bad"].astype(bool) & ~bad["extrap"].astype(bool)]
    f = (["A1"] if flat[name] > 1e-10 else []) + (["A3"] if len(bad) else []) + (["A4a"] if c4.loc[key].t_end < 99 else [])
    return ",".join(f) or "pass"


def mean_rank(T, groups):
    k = T.rank(na_option="bottom", method="average"); return pd.concat([k[g].mean(axis=1) for g in groups], axis=1).mean(axis=1)


D = pd.DataFrame({"Lavalle": row("lavalle", "lavalle")}); pick = {}; out = []
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for m, pat in MODELS.items():
    T = pd.DataFrame({s: row(pat.format(s), f"{SHORT[m]}{s}") for s in range(5)}).T
    A = {s: stage_a(pat.format(s), f"{SHORT[m]}{s}") for s in range(5)}; ok = [s for s in A if A[s] == "pass"]
    crit = {c: [k for k in T if k.startswith(c)] for c in ("B2", "B3", "C1", "C3", "C4")}; U = T.loc[ok]
    S = pd.DataFrame({c: mean_rank(U, [g]) for c, g in crit.items()}); S["mean rank"] = S.mean(axis=1); S["C only"] = S[["C1", "C3", "C4"]].mean(axis=1)
    pick[m] = S.sort_values(["mean rank", "C only"]).index[0]
    z = lambda V: (V - V.mean()) / V.std()  # noqa: E731
    Um = pd.DataFrame({s: row(pat.format(s), f"{SHORT[m]}{s}", "mean") for s in ok}).T
    noG = [k for k in crit["C1"] if k != "C1 g_err"]
    alt = {"all sub-metrics equal": mean_rank(U, [[k] for k in T]), "growth as own row (B1)": mean_rank(U, [["C1 g_err"], crit["B2"], crit["B3"], noG, crit["C3"], crit["C4"]]),
           "medians only in B2": mean_rank(U, [[k for k in crit["B2"] if "med" in k]] + [crit[c] for c in ("B3", "C1", "C3", "C4")]),
           "B and C weighted equally": (S[["B2", "B3"]].mean(axis=1) + S["C only"]) / 2,
           "C1 means instead of medians": mean_rank(Um, list(crit.values())),
           "z-scores": pd.concat([z(U[g]).mean(axis=1) for g in crit.values()], axis=1).mean(axis=1),
           **{f"without {c}": S[[k for k in crit if k != c]].mean(axis=1) for c in crit}}
    print(f"\n=== {m}: Stage A {A} -> seed {pick[m]}"); print(S.round(2).to_string())
    print("sensitivity: " + "; ".join(f"{k}: seed {v.idxmin()} ({', '.join(f'{x:.2f}' for x in v)})" for k, v in alt.items()), f"| {sum(v.idxmin() == pick[m] for v in alt.values())} of {len(alt)} agree")
    if m == "linqxx": print(T.T.round(4).to_string())
    S.insert(0, "model", m); out.append(S)
    D[f"{m} s{pick[m]}"] = T.loc[pick[m]]; D[f"{m} mean"] = T.mean(); D[f"{m} sd"] = T.std()
    D[f"{m} adm"] = T.loc[ok].mean()
print("\n=== Stage D (mean, sd: five seeds, missing values skipped; adm: mean over admissible seeds; last row pair: best model by each)")
C = [f"{m} s{pick[m]}" for m in MODELS]; D["best (seed)"] = D[C].idxmin(axis=1); D["best (adm)"] = D[[f"{m} adm" for m in MODELS]].idxmin(axis=1)
print(D.round(4).to_string())
crit = {c: [k for k in D.index if k.startswith(c)] for c in ("B2", "B3", "C1", "C3", "C4")}
for lab, cols in (("rule seed", C), ("admissible mean", [f"{m} adm" for m in MODELS])):
    k = D.loc[:, cols].astype(float).rank(axis=1, na_option="bottom"); K = pd.DataFrame({c: k.loc[g].mean() for c, g in crit.items()}); K["mean rank"] = K.mean(axis=1)
    print(f"\nmodels ranked, {lab}"); print(K.round(2).to_string())
D.to_csv(P / "stage_d.csv"); pd.concat(out).to_csv(P / "seed_rank.csv")

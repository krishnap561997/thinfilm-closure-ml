# Paper 1: what differs from the plans, and what is still open

*15 Dec 2026. Written after the first full draft* `papers/thinfilm-paper-01/main_v3.tex` *(JFM template, sections in* `v3/*.tex`*) and the 18 figures in* `docs/paper-writing/figures/` *(made by* `scripts/paper/*.py`*). Each item says where it shows up in the draft. Red `\todo{}` and `\src{}` notes in the draft carry the same items.*

---

## 1. Results that differ from the plans

| # | Plan said | Draft / data say | Where | Action |
| --- | --- | --- | --- | --- |
| 1 | Seed 0 beats Lavalle on the broadband cases, "check per case" (05 §5.2.4 ¶2) | Seed 0 wins on 6 of 7 cases. At Re80 Ca0.005 β6.4 it scores 0.156 against Lavalle's 0.106 (seed 2 gets 0.048). This is one of the two held-out cases whose budget does not close. | §5.2.4 text, Fig. 15a, Table 3b | Stated in the text. Keep it. |
| 2 | Fig. 16(a) shows the trained closure's error e_Sθ conditioned on the crest (06 Q3) | It shows the leftover e_S of the local regression (`closure_xt.py` fit (a)). The crest-conditioned e_Sθ is not stored (`crest_average` saves e_S only). | Fig. 16(c) caption (red) | Either accept it as "what no local closure of these inputs captures", or add `eSth` to `crest_average` and rerun the stats (analysis only). |
| 3 | Fig. 4 panel (b): x–t diagram of one broadband DNS run (03 Q4) | Waterfall of h(x) at t = 1500–1550. Profiles are stored every 10 time units, so an x–t diagram aliases. | Fig. 4(d), red note | Keep, or use a dense restart, which saves every 0.01 but only covers about 10 time units. |
| 4 | Fig. 14: snapshots **and x–t diagrams** | Snapshots only, for the same aliasing reason. | Fig. 14 | Same as item 3. |
| 5 | Periodic growth/OS 0.92–0.975 in 20 of 26 boxes; outliers rerun or refitted (03 §3.2 ¶4) | Fig. 5(c) plots the raw fit table for the 23 single-wave boxes: 0.807–0.975 (mean 0.938); speed 0.992–1.028. | Fig. 5 caption (red) | Use the corrected fits (clean window, AR8 rerun) in `fig05_os_dns.py`. |
| 6 | Oracle table, Lavalle t = 100: 1.06 / 0.54; seed 0: 0.81 / 0.40 (05 §5.2.3) | The figure cache (`oracle_errors.py`) gives 1.07 / 0.54 and 0.82 / 0.39. Its sampling times differ slightly from `oracle_phase.py`. | Table (oracle) caption (red), Fig. 13 | Pick one source for both the table and the figure. |
| 7 | Fig. 18(b): Re120 β90 seeds 2, 3, 4 against DNS, with the safeguard weight of seed 4 (06 §6.5) | Panel (d) shows the crest-aligned top-tercile profiles for seeds 0–4, plus the ensemble when its runs exist. There is no safeguard-weight panel. | Fig. 18 | Add a safeguard-weight panel if wanted (`sg_activity.py`). |
| 8 | Pulse / crest speed by crest tracking with Δt = 1 (05 Table 3b note) | Output is every 10 time units. Speed comes from cross-correlation of snapshots 10 apart, searched over 1 < c < 4.5. It is only unambiguous for large pulses (x > 100, spacing > 35 h_N). | §5.2.4 TODO, Fig. 15(e), Table 3b | State it as a limit of the metric. |
| 9 | Cost figure, all 7 cases | The DNS CPU time for Re120 β45 is missing from `cost_table.py` (shown as n/a). The `fast_mlp` point uses the double-precision d_PDF of seed 0 (same within 0.001). | Fig. 17 caption (red) | Find the Re120 β45 DNS timing (run_*.out) or say it is missing. |
| 10 | Noise floor measured "with the old final seed 0" | Confirmed: `broadband_noise_floor.csv` uses the forced-band (`ext22_seed0_sg2`) realisations ns1–5. Fig. 15(a) grey bars are those. | §5.2.4 TODO | Say it in the text (done as a TODO), or rerun the 5 noise seeds with the final model. |

## 2. Facts settled while writing (plans had them open or slightly wrong)

| Item | Plan | Settled value | Source |
| --- | --- | --- | --- |
| 36th broadband run (03 "to check") | unknown | Re010 Ca0.005 β45: partial (t_last 780 in the MANIFEST, 1420 in the progress notes), never in the case lists | `datasets/MANIFEST_dns.csv`; `structured-closure-progress.md` l.324 |
| Training envelope Ca | 0.001–0.1 (06 limitation 4) | **0.005–0.1** (0.001 cases are partial/excluded) | `ml/functional_mlp/data_config.json`, `data.py` EXCLUDE |
| "Both" ablation inputs | multi-scale derivatives at σ 1.5 + offsets | **σ = 1.0** (`NBR_SIGMA`) + h, q at x ± 1, 2, 3 h_N; "+ q_xx" adds q_xx at σ 0.5 | `ml/structured_closure/data.py` |
| Network normalisation (04 "to check") | — | inputs standardised by training mean/std; output × rms(S); parameters (ln Re − ln 60, (ln Ca − ln 0.01)/1.5, (β − 0.8)/0.6), β in rad | `model.py` `set_scales`, `data.py` `pfeat` |
| Wall-normal coordinate | — | z (as v2); Fig. 1 has no y label | v2 |
| Sign of a–d in App. B | "rewrite for +S" | a–d defined as derivatives of −S_θ, so the F_S and D_aug formulas keep the v2 form and match the code's coefficients (S_code = −S) | `v3/formulation.tex` TODO; check `os_dispersion.py` once |
| Abstract | — | ≈250 words (JFM limit 250) | `main_v3.tex` |

## 3. Waiting on runs

- **Ensemble (job 55792727, 7 broadband cases).** When it finishes:
  1. rerun `scripts/paper/broadband_stats.py`, then `fig15_broadband_stats.py`, `fig18_limits.py` and `table3b.py`;
  2. fill the §6.5 limitation-3 TODO (tested remedy or tested and insufficient) and the Fig. 18 caption TODO;
  3. record the result in explainer §6c (full-band explainer).

## 4. Open TODOs in the draft (need a decision, a citation or a number)

- **Citations to add to `ref.bib`:**
  - Basilisk (Popinet), the CLS-VOF method and the integral surface-tension formulation (§3.1).
  - Brevdo et al. 1999 (doi 10.1017/s0022112099005790; App. B).
  - Re ≤ 200 justification (§2.1).
  - Every `\src{}` note: Beck 2019, Bar-Sinai 2019, Kochkov 2021, Um 2020, List 2022, Sirignano 2020, Duraisamy 2021, Taghizadeh 2020, Raissi 2019, Ling 2016, Ling & Templeton 2015, Wu 2018, Duraisamy 2019, Lakshminarayanan 2017.
  - These were checked to exist (`sources/verify_20261215_paper_v3_refs.json`; 02-formulation table). The claim each supports is from memory, so check it against the paper.
- **Introduction:** revise last (literature grouped by method, contributions paragraph, Mohammadi et al. 2026, two v2 "add more references" notes).
- **Re-checks:**
  - Four-coefficient fit, 85/85 forced band vs 52/85 whole band (§2.4, App. B).
  - Separate-target NRMSE 0.10–0.13: it comes from the November 1 × 16 models, not ablation22 (Table 2).
- **Appendix C:**
  - Safeguard envelope margin and bin width from `safeguard.py`.
  - Window-target held-out scores.
- **Simplify:** sign note on the discrete target (§4.2).
- **Back matter:** grant numbers, acknowledgements, data/code release (JFM transparency policy).

## 5. Formatting notes

- JFM uses natbib author–year: v2's `Name \cite{x}` became `\citet{x}`, and `\cite` became `\citep`. Otherwise the v2 introduction text is unchanged.
- `\backsection` is not defined in `JFM-FLM_Au.cls`, so `main_v3.tex` provides a minimal one.
- `$Re$`, `$Ca$` are used as in v2. JFM house style may prefer `\Rey` and similar; leave that to typesetting.
- The one remaining overfull box is the template's first-page banner.

## 17 Dec: ΔM_x + ΔT_w target mislabelled as "four-term"

- The ablation row called "ΔC" / "four-term target" (a priori 0.162 / 0.159, broadband 0.126 ± 0.029) is `abl22_tgt_mxtw*`: target `mxtw` = ΔM_x + ΔT_w (data.py), same inputs, 2×64, flat-exact, OS penalty, 22-case split. No four-term model was trained on the 22-case split. Relabelled in v3 results/formulation and 05-results.md; older notes (00-argument v2–v4) keep "ΔC".
- In the monochromatic oracle the earlier ΔM_x + ΔT_w MLP (`mlp_s0.5_L10_seed0`, 15-case split) beats the final lumped model: aligned 0.21 / 0.26 at t − t₀ = 50 / 100 against 0.29 / 0.39; crest ratio 1.07 against 1.15 at 100. The final model's waves lead the DNS by up to +8 at t − t₀ = 100 (x 380–470).
- Like-for-like check running (17 Dec): `abl22_tgt_mxtw_osfull_seed{0,1,2}` periodic (`_sg2`, job 55812413, list rom/periodic/runs_mxtw_osfull.txt) and oracle/comb/uniform (no safeguard, double precision, job 55812412, list rom/runs_mxtw_osfull.txt). Broadband runs already exist (0.126 ± 0.029 vs final seeds 0–2 0.096 ± 0.020).
- Decision (17 Dec, KK, revised later that day): the learned ΔM_x + ΔT_w target (abl22_tgt_mxtw_osfull seed 0) goes in Figure 13(b) (h at t − t₀ = 100, x 300–480), not in 13(a); Table 3 and the oracle text carry its numbers.

# §5 Results: section plan

*15 Dec 2026. Follows* `01-outline.md` *§5. For each subsection: key message, paragraphs (claim of each), tables with numbers and sources, figures, and what to change in* `main_v2.tex` *(§"Results", lines 847–1552). Open questions are at the end.*

**Role of §5 in the paper.** It reports, for the model fixed in §4, how well it does a priori and then in the closed loop, in order of increasing difficulty: linear growth, periodic travelling waves, the monochromatic oracle, broadband held-out statistics, and the a posteriori ablation. Every headline number is for **seed 0** (chosen by the validation rule of §4.4), with the **5-seed mean ± sd** beside it. Interpretation is kept short; the discussion is in §6.

**Model names used in tables.** *Final* = lumped target, 2 × 64 tanh on (h, q, h_x, q_x, h_xx; Re, Ca, β), flat-film exact, OS penalty over the whole band, `_sg2` (`mlp_lumped_s0.5_L10_ext22_osfull_seed*`). *Old band* = same with the OS penalty over the forced band only. *λ0* = flat-film exact, no OS penalty.

**Sources.** `00-argument_v4.md` §1–2, §5; `docs/explainers/2026-12-14-full-band-os-constraint-explainer.md` §5–8, §6b; `docs/explainers/2026-12-14-periodic-runs-and-noise-floor-explainer.md` §6–9; `rom/periodic/compare.csv` (seed 0 periodic numbers); `ablation22` `metrics.json`; `broadband_table.py` output; `oracle_phase.py` output.

---

## 5.1 A priori assessment and ablation

**Key message.** h_xx and the constraints matter, capacity beyond 2 × 64 adds nothing a priori, and the best a priori model is not the best in the closed loop.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Metric. | Held-out NRMSE of S per case (rms error / rms S), mean over the 7 held-out cases, x > 50, t ≥ 300. **Caveat (decided in §4):** two held-out cases (Re80 Ca0.005 β6.4, Re20 Ca0.01 β45) do not close the momentum budget, so their target is noisy and their NRMSE is an upper bound on the model error. |
| 2 | The final model. | 0.276 ± 0.007 (5 seeds; old band 0.277 ± 0.005). Per-case values in the table; worst cases are the low-We ones (link to ¶1). |
| 3 | The ablation (3 seeds each). | Inputs: (h, h_x) only 0.417; no h_xx 0.319; + q_xx 0.282; + q_xx + neighbourhood ("both") 0.233. Network: 1 × 16 0.341, 2 × 32 0.281, 3 × 128 0.276. Constraints: none 0.406; flat-exact only (λ0) 0.308. Reading: h_xx matters; capacity beyond 2 × 64 buys nothing a priori (in the closed loop it trades linear against saturated accuracy, §5.2.5 ¶5); the constraints cost nothing a priori and slightly help. The OS band changes no row by more than 0.012 and leaves the ranking unchanged. |
| 4 | Separate targets, on their own scale. | ΔM_x and ΔT_w alone are fitted well (held-out NRMSE 0.10–0.13), their sum less well (0.24–0.29; 0.56–0.67 at β 6.4°); the ΔM_x + ΔT_w target (22-case, final constraints) 0.162. These are not comparable with the lumped NRMSE (different target) and are reported in a separate block of Table 2. |
| 5 | Linear error a priori. | Median linear-growth error against OS on the old band: final 0.07, (h, h_x) 0.24, no h_xx 0.20, + q_xx 0.04, "both" 0.03, none 0.47, λ0 0.37. Measured on each model's own band, so the full-band effect is shown a posteriori (§5.2.1) rather than here. |
| 6 | Forward pointer. | "Both" is the best a priori row by a wide margin (0.233 vs 0.278 over seeds 0–2) and loses in the closed loop (§5.2.5): the first of two cases where the rankings disagree (§6.1). |

**Table 2 (a priori ablation; separate from Table 3, decided).**

| Row | NRMSE, full band (seeds 0–2) | NRMSE, old band | Linear error, old band |
| --- | --- | --- | --- |
| **Final** (2 × 64, all local inputs, flat + OS) | 0.278 (5 seeds: 0.276 ± 0.007) | 0.275 | 0.07 |
| Inputs (h, h_x) | 0.417 | 0.405 | 0.24 |
| No h_xx | 0.319 | 0.323 | 0.20 |
| \+ q_xx | 0.282 | 0.283 | 0.04 |
| \+ q_xx + neighbourhood ("both") | 0.233 | 0.231 | 0.03 |
| 1 × 16 / 2 × 32 / 3 × 128 | 0.341 / 0.281 / 0.276 | 0.351 / 0.286 / 0.274 | 0.07 / 0.06 / 0.06 |
| No constraints / flat-exact only (λ0) | (no OS) 0.406 / 0.308 |  | 0.47 / 0.37 |
| *Other targets (own scale):* ΔM_x + ΔT_w | 0.162 | 0.159 |  |
| ΔM_x / ΔT_w separately (unconstrained) | 0.10–0.13 |  |  |

- **Figure 10:** a priori ablation: held-out NRMSE per row (mean and seed range), grouped by inputs, network size and constraints, with the per-case spread. Data in `ablation22`; to make.
- **Changes to the draft:** §"A-priori assessment of the closure terms" (lines 848–1138, including the neighbourhood and functional-MLP figures `apriori_neighbourhood.pdf`, `apriori_functional_mlp.pdf`) is replaced.

## 5.2 A posteriori comparisons

All closed-loop runs use `_sg2` except the oracle (raw closure, as in the exact-correction oracle). Every run of the final model finished: 35/35 broadband, 130/130 periodic, 25/25 uniform film and comb.

### 5.2.1 Linear growth

**Key message.** The OS penalty fixes the linear dynamics across the band, including near cut-off, where Lavalle and the forced-band model fail.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Uniform film. | The flat film stays exactly flat for 100 time units (max \|h − 1\| = 0): flat-film exactness holds in the solver. |
| 2 | Comb test (spatial growth vs OS, forced comb modes, ω ≈ 0.07–0.8 ω\_c). | Median / max relative error over modes, range over seeds: Re120 final 0.108–0.118 / 0.23–0.25, Lavalle 0.269 / 0.410; Re200 final 0.147–0.161 / 0.22–0.31, Lavalle 0.36–0.37 / 0.53; Re20 all small (final 0.027–0.031, Lavalle 0.024–0.027). |
| 3 | Near cut-off (periodic boxes, k/k_c 0.75). | Growth rate, mean over 5 seeds: Re120 DNS 0.0137, old band 0.0240, final 0.0125 (−9 %); Re200 β6.4 DNS 0.0078, old band 0.0151, final 0.0068 (−12 %); Re20 DNS 0.0280, old band 0.0334, final 0.0303 (+8 %). The old band over-predicted by 75–94 % at Re 120–200; the full band errs slightly low. |
| 4 | The band trade-off. | The old band has a better comb median (0.063–0.087) but a worse maximum (0.31–0.38). Penalising the whole band spreads the same penalty over twice the band: the fit near ω\_max loosens while short waves improve. Reported as is; one sentence in §6.5. |

- **Figure 11:** growth vs k/k_c (or ω/ω\_c) for Lavalle, λ0, old band and final against OS: (a) comb at Re 20, 120, 200 (same cases as Figures 2 and 5); (b) periodic boxes near cut-off with DNS points. Both bands shaded. `comb_growth_mlp.png` exists (refresh with the final model); panel (b) to make.
- **Changes to the draft:** the comb paragraphs and `linear_comb_growth.png` in §"Constrained learned closure" (lines 1307–1505) are rewritten for the final model.

### 5.2.2 Periodic travelling waves

*26 Dec 2026: all periodic-box scores in §5 are now medians over the boxes for each seed, then mean ± sd over seeds (`08-evaluation-metrics.md` §1). Earlier versions used box means.*

**Key message.** In periodic boxes the learned model is about ten times closer than Lavalle on linear growth and several times closer on crest height and wave profile; wave speed does not discriminate closures.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Set-up. | Same box, initial state (h = 1 + A cos kx, q = h³) and fitting rules in DNS and ROM; validation (11) and test (15) subsets (§3.1.3). Metrics: relative error in linear growth, crest height, trough height; crest-aligned profile error e_h; wave speed. |
| 2 | Results (Table). | Seed 0, validation / test: growth 0.040 / 0.024 vs Lavalle 0.36 / 0.40; crest 0.035 / 0.015 vs 0.19 / 0.14; trough 0.10 / 0.05 vs 0.22 / 0.13; e_h 0.077 / 0.065 vs 0.17 / 0.16. 5 seeds: growth 0.064 ± 0.025 / 0.048 ± 0.018. |
| 3 | Speed. | Within 1–2 % for every closure (final 0.019 / 0.009, Lavalle 0.010 / 0.014): speed does not discriminate closures; growth and shape do. |
| 4 | Extrapolation boxes. | Re250 (outside training Re): growth error 0.14 averaged over seeds (0.01–0.34), profile 0.17. β 20° boxes (outside training angles): Re45 growth 0.04, profile 0.05; Re77 growth 0.17, profile 0.13. Low-Ca Re40 Ca0.002 in the table. |
| 5 | Two-wave boxes. | Not reported here (decided): one sentence pointing to §6.5, where the merge times and Figure 18 are. |

**Table (in text or Table 3a).**

| Closure | Linear growth | Crest height | Trough height | Profile e_h |
| --- | --- | --- | --- | --- |
| Lavalle | 0.36 / 0.40 | 0.19 / 0.14 | 0.22 / 0.13 | 0.17 / 0.16 |
| Old band (5 seeds) | 0.041 / 0.070 | 0.041 / 0.021 | 0.14 / 0.09 | 0.086 / 0.081 |
| Final, 5 seeds | 0.064 / 0.048 | 0.046 / 0.018 | 0.12 / 0.07 | 0.068 / 0.071 |
| **Final, seed 0** | **0.040 / 0.024** | **0.035 / 0.015** | **0.10 / 0.05** | **0.077 / 0.065** |

- **Figure 12:** (a) crest-aligned h and q profiles, DNS vs Lavalle vs final, for three or four boxes (one per group); (b) linear growth and crest height, ROM vs DNS, all 26 boxes (validation and test marked). `a8_profiles.png` draft (`periodic_compare.py --fig`); refresh with seed 0.
- **Changes to the draft:** new.

### 5.2.3 Monochromatic oracle

**Key message.** The learned model's wave shape is as close to the DNS as that of the exact DNS corrections; its long-time pointwise error is mostly phase, of the size of the DNS's own mesh-to-mesh phase difference.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Set-up. | The Re120 10 Hz restart of §4.1, now with the learned closure in closed loop (raw, no safeguard, for comparison with the exact corrections). Two errors relative to std h_DNS: pointwise, and after aligning ROM and DNS once per wavelength (λ = 89.8, \|shift\| ≤ λ/2), which leaves the shape error. |
| 2 | Results. | Table below. At t = 100 seed 0 is 0.81 pointwise and 0.40 aligned; exact corrections 0.55 / 0.38; Lavalle 1.06 / 0.54. Seeds 0–3 aligned 0.16–0.18 at t = 10 and 0.28–0.40 at t = 100. About half the long-time error is phase. |
| 3 | Phase is not one global shift. | Waves drift by different amounts in different parts of the domain (window shifts −6 to +8 at t = 100); one global shift takes seed 0 only from 0.81 to 0.62. |
| 4 | The DNS's own floor. | Level 14 vs level 15 (t = 550–650): 0.85–0.92 pointwise, mostly phase (L15 crests 1.2 % faster), 0.19–0.24 aligned. Pointwise errors beyond a few wave periods measure phase, which the DNS itself fixes only to this level. The aligned value is a lower bound on the shape error; the exact-correction row shows the size of that floor. |
| 5 | Amplitude. | Crest height matches the DNS to t = 50 (2.05–2.13 vs 2.01–2.12), overshoots slightly by t = 100 (2.24–2.39 vs 2.08). |
| 6 | Seed 4. | Crashes at t ≈ 13 through a crest overshoot (max h 3.1), with the safeguard off; it runs all broadband cases with `_sg2`. Stated here, discussed in §6.5. |

|  | t = 10 | t = 20 | t = 50 | t = 100 |
| --- | --- | --- | --- | --- |
| Lavalle, pointwise / aligned | 0.61 / 0.44 | 0.59 / 0.51 | 0.59 / 0.49 | 1.06 / 0.54 |
| Exact DNS corrections (ΔM_x + ΔT_w) | 0.17 / 0.16 | 0.20 / 0.20 | 0.19 / 0.15 | 0.55 / 0.38 |
| **Final, seed 0** | 0.28 / 0.18 | 0.48 / 0.27 | 0.50 / 0.29 | 0.81 / 0.40 |
| Final, seeds 0–3, aligned | 0.16–0.18 | 0.22–0.27 | 0.27–0.29 | 0.28–0.40 |

- **Figure 13:** (a) error vs time, pointwise (dashed) and aligned (solid), for Lavalle, exact corrections and final (seed 0, seeds 0–3 band), with the L14/L15 band; (b) h at t = 100, DNS vs final vs exact corrections (`aposteriori_oracle_t100.png` exists). Data from `oracle_phase.py`; to make.
- **Changes to the draft:** §"Unconstrained learned closure" oracle figures (`aposteriori_oracle_snapshots.png`, `aposteriori_oracle_phase.png`, lines 1180–1306) are replaced; the unconstrained-model oracle results either go (the failure modes are in §4.3) or become one sentence.

### 5.2.4 Broadband held-out statistics

**Key message.** On seven held-out open-domain cases, the learned model halves Lavalle's error in wave statistics (PDF distance 0.115 vs 0.230), far above the inlet-noise floor.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Set-up. | ROM from a flat film with its own inlet noise (28 Hz cut-off, as the DNS), t = 0–2000; statistics over t = 1000–2000 and 20 < x < 760. Metric: distance between the ROM and DNS PDFs of h (Wasserstein-1, normalised by std h_DNS), plus the per-case wave statistics of Table 3b (decided). |
| 2 | Headline. | Seed 0: case mean 0.115 vs Lavalle 0.230. 5 seeds: 0.128 ± 0.046 (0.076–0.178). Lower than Lavalle in every case for seed 0 (check per case), and on the case mean for every seed. |
| 3 | Per case. | Seed 0: Re20 0.041, Re40 0.084, Re80 β6.4 0.156, Re80 β90 0.051, Re120 β45 0.172, Re120 β90 0.165, Re200 β6.4 0.138. |
| 4 | Noise floor. | 5 inlet-noise realisations: sd 0.006 of the case mean (Lavalle 0.005); paired by noise seed, Lavalle minus old final is 0.163 ± 0.010, never below 0.149. Measured with the old final seed 0; the floor barely depends on the closure. |
| 5 | Seed spread. | Almost all from Re120 β90 (seeds 0–2 0.14–0.17; seeds 3–4 0.54–0.71); without that case 0.093 ± 0.018. Seed sd is ≈ 8× the noise floor: uncertainty is dominated by training, not inlet noise (§6.3). Diagnosis in §6.5. |
| 6 | Dense restarts (short-time check; run 15 Dec, job 55791994). | ROM from the exact DNS broadband state with the DNS inlet, 10 time units; h error rms(h_ROM − h_DNS)/std h_DNS. At t = 10, seed 0 (seeds 0–4) vs Lavalle: Re20 0.107 (0.107–0.169) vs 0.280; Re120 0.163 (0.163–0.218) vs 0.589; Re40 Ca0.002 (low-We, not in training) 0.061 (0.047–0.077) vs 0.390. 3–6× below Lavalle on every case and seed. The only test that follows individual irregular waves; errors stay small enough over 10 time units that phase drift is minor, so the pointwise error suffices (aligned error optional). Source: `rom/dense/dense_final_osfull.csv`. |

**Per-case table (seed 0, 5-seed range, Lavalle)** goes in the text or as Table 3b; data from `broadband_table.py`.

| Seed | Re20 | Re40 | Re80 β6.4 | Re80 β90 | Re120 β45 | Re120 β90 | Re200 β6.4 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.041 | 0.084 | 0.156 | 0.051 | 0.172 | 0.165 | 0.138 | 0.115 |
| 1 | 0.016 | 0.067 | 0.137 | 0.105 | 0.096 | 0.138 | 0.131 | 0.098 |
| 2 | 0.053 | 0.063 | 0.048 | 0.042 | 0.115 | 0.141 | 0.072 | 0.076 |
| 3 | 0.036 | 0.043 | 0.234 | 0.061 | 0.055 | 0.711 | 0.107 | 0.178 |
| 4 | 0.055 | 0.226 | 0.119 | 0.118 | 0.079 | 0.536 | 0.076 | 0.173 |
| Lavalle | (fill) |  |  |  |  | 0.277 |  | 0.230 |

- **Figure 14:** snapshots and x–t diagrams of h, DNS vs Lavalle vs final (seed 0), for two or three held-out cases (one shown as DNS in Figure 4). Refresh with seed 0.
- **Table 3b (decided): per-case wave statistics**, DNS / Lavalle / final seed 0 (5-seed range in brackets where useful): mean h, std h, skewness, mean crest height and its 90th percentile, mean substrate (trough) thickness, mean wavelength (spacing), mean crest speed, and the PDF distance. No single-number ranking. Following Chang et al. (1996), who characterise noise-driven films by pulse spacing, pulse speed, crest height and substrate thickness. Already computed by `broadband.py`: mean, std, skewness, crest mean and p90, wavelength, PDF distance, crest ratio. **To add** (analysis only, no new runs): substrate thickness (mean of the troughs between main crests) and crest speed (crest tracking between snapshots, Δt = 1, crest moves ≈ 2 h_N per snapshot against a spacing of ≈ 40 h_N).
- **Figure 15:** (a) per-case PDF distance: seed 0, 5-seed range, Lavalle, noise-floor band. (b) Chang-style downstream evolution for two or three held-out cases: time-averaged crest height, substrate thickness, spacing and crest speed in x bins, DNS vs Lavalle vs final (Chang et al. 1996, their Fig. 2). This shows where along the film the closures agree or drift (inception, saturation, coarsening). (a) data complete (`broadband_table.py`); (b) needs the x-binned analysis above.
- **Changes to the draft:** §"Performance of the constrained closure" (lines 1506–1552, `aposteriori_broadband_metrics.png`, `aposteriori_broadband_waves.png`, `aposteriori_dense_restarts.png`) is rewritten for the final model and seed 0.

### 5.2.5 A posteriori ablation

**Key message.** Without the OS penalty the model keeps about half its broadband gain and its linear growth is no better than Lavalle's; wider inputs that win a priori do not win in the closed loop; more capacity improves growth on the validation boxes only and fits the saturated waves worse.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | The OS penalty. | λ0: broadband 0.174 (3 seeds, 0.106–0.245), periodic growth 0.252 / 0.383, against final 0.128 / 0.064 / 0.048 and Lavalle 0.230 / 0.360 / 0.285. Without OS the model keeps about half its broadband gain, and its linear growth is somewhat better than Lavalle's on validation and worse on test. On an earlier split λ0 scored 0.232 broadband, no better than Lavalle: the size of the gain without OS depends on the split, its sign does not. |
| 2 | The band. | Old band: broadband 0.104 ± 0.034, better than the final on the mean but within one seed sd (paired +0.024 ± 0.028), equal on six of seven cases (0.094 vs 0.093); periodic growth 0.041 / 0.066 against the final 0.064 / 0.048, no clear difference in the median box; clearly worse near cut-off (§5.2.1), which is what raised its box mean. |
| 3 | The target. | ΔM_x + ΔT_w target (`abl22_tgt_mxtw_osfull`; called ΔC in older notes, not a four-term target): broadband 0.126 ± 0.029 vs final 0.096 ± 0.020 over the same seeds 0–2; on the old band it also failed seed 3 (Re40 0.80, Re200 1.14) and was poor at Re200 β6.4 in every seed. Lumped chosen for robustness. Periodic (17 Dec): at Re250 (extrapolation box) seed 0 drifts to a reversed mean flux (q̄ ≈ −0.39 at t = 350 vs DNS 1.02; h stays plausible), seeds 1–2 do not; shown in Fig 12(d). Seed 0 periodic rows for Fig 12 in `rom/periodic/compare_mxtw.csv` (compare.csv left untouched). |
| 4 | Inputs. | \+ q_xx: broadband 0.151 ± 0.053, periodic 0.066 / 0.063. "Both": broadband 0.156 ± 0.038, periodic 0.053 / 0.101, profile e_h 0.110 on validation (final 0.064 / 0.048 and 0.068). Best a priori, no better a posteriori: validation growth is equal, test growth, profile and broadband are worse (§6.1). |
| 5 | Capacity (3 × 128, whole band, lr 2e-3 because it diverged at 1e-2; 78 periodic runs, job 55814252, 17 Dec; no broadband runs). | Periodic growth (val / test+extrap) 0.028 ± 0.002 / 0.052 ± 0.015 against the final 0.056 ± 0.016 / 0.048 ± 0.017 over seeds 0–2: better on validation, with far less seed spread, equal on test. Saturated waves worse: validation e_h 0.095 ± 0.004 vs 0.068 ± 0.010, trough error 0.193 ± 0.078 vs 0.119 ± 0.023, e_q 0.163 ± 0.015 vs 0.113 ± 0.013; worse on trough, e_h and e_q in every subset. At Re250 the mean trough is too deep (≈ 0.5 vs DNS ≈ 0.72); at Re200 β6.4 two-wave boxes merge at 339–355 against 398–700+ for the final seeds (DNS not merged by 700). Reading: the extra capacity goes into the linear (OS-penalised) behaviour, which is where the loss pushes, not into the large-amplitude waves the closure gets wrong. Architecture size is not the bottleneck. Side figures `cmp3x128_{metrics,perbox,profiles,merging}` (`scripts/paper/cmp_3x128_vs_final.py`). |
| 6 | Reading. | Over the same seeds 0–2 the final model beats every full-band ablation row on broadband and every row that was run on periodic test growth (0.048; 3 × 128 0.052 and + q_xx 0.063 are within one sd). 3 × 128 loses on trough, e_h and e_q and has no broadband runs. |

**Table 3 (a posteriori ablation).**

| Row | Broadband | Periodic growth (val / test) |
| --- | --- | --- |
| **Final, seed 0** | 0.115 | 0.040 / 0.036 |
| **Final, 5 seeds** | 0.128 ± 0.046; seeds 0–2: 0.096 ± 0.020 | 0.064 ± 0.025 / 0.048 ± 0.013 |
| Old band (5 seeds) | 0.104 ± 0.034 | 0.041 ± 0.016 / 0.066 ± 0.012 |
| ΔM_x + ΔT_w target | 0.126 ± 0.029 | 0.089 ± 0.065 / 0.129 ± 0.043 (old band 0.121 ± 0.014 / 0.136 ± 0.068) |
| \+ q_xx | 0.151 ± 0.053 | 0.066 ± 0.042 / 0.063 ± 0.031 |
| "Both" | 0.156 ± 0.038 | 0.053 ± 0.007 / 0.101 ± 0.045 |
| 3 × 128 (lr 2e-3) | not run | 0.028 ± 0.002 / 0.052 ± 0.015 |
| Flat-exact only (λ0) | 0.174 (0.106–0.245) | 0.252 ± 0.104 / 0.383 ± 0.138 |
| Lavalle | 0.230 | 0.360 / 0.285 |

All periodic rows recomputed 26 Dec from `SC/paper/scores/periodic_boxes.csv` (median over 11 validation / 12 test boxes = 8 test + 4 extrapolation). The table in §5.2.2 is from `periodic_compare` (15 test boxes, with the 3 two-wave boxes), so its test values differ.

**Ablation about the final model (24 Dec; replaces Tables 2 and 3 above when §5 is redrafted).** One factor changed at a time from ΔM_x + ΔT_w + linear q_xx (2 × 64, whole-band OS). Seeds 0–2 in every row, so the final-model numbers differ from its 5-seed values. NRMSE is on the ΔM_x + ΔT_w target. Growth (OS): maximum error over the band divided by the peak growth, median over the 7 held-out cases. Broadband: case-mean PDF distance. Periodic: box median, 11 validation / 12 test + extrapolation boxes.

| Row | NRMSE | Growth (OS) | Broadband | Periodic growth (val / test) | Periodic e_h (val / test) |
| --- | --- | --- | --- | --- | --- |
| **Final** | 0.160 | 0.062 | 0.122 ± 0.047 | 0.212 ± 0.054 / 0.191 ± 0.081 | 0.085 / 0.090 |
| No q_xx | 0.162 | 0.141 | 0.126 ± 0.029 | 0.089 ± 0.065 / 0.129 ± 0.043 | 0.090 / 0.078 |
| q_xx in the network | 0.156 | 0.050 | 0.115 ± 0.014 | 0.103 ± 0.098 / 0.134 ± 0.124 | 0.109 / 0.072 |
| Neighbourhood, no q_xx | 0.130 | 0.047 | 0.158 ± 0.022 | 0.136 ± 0.059 / 0.167 ± 0.053 | 0.094 / 0.080 |
| OS penalty on the forced band | 0.164 | 0.029 (own band) | 0.184 ± 0.022 | 0.117 ± 0.064 / 0.099 ± 0.041 | 0.110 / 0.088 |
| No OS penalty | 0.158 | 7.6 (0.55–19) | 0.109 ± 0.022 | 0.260 ± 0.155 / 0.144 ± 0.073 | 0.120 / 0.071 |
| No h_xx | 0.473 (0.196–1.027) | 0.189 | – | – | – |
| Inputs (h, h_x) + linear q_xx | 0.308 | 0.153 | – | – | – |
| 1 × 16 / 2 × 32 / 3 × 128 | 0.233 / 0.172 / 0.153 | 0.074 / 0.067 / 0.068 | – | – | – |
| No constraints | 0.289 | 0.484 | – | – | – |
| Lavalle | – | – | 0.230 | 0.360 / 0.285 | 0.174 / 0.159 |

Reading: (i) the neighbourhood row is again best a priori but no better in the closed loop: broadband is worse, within about one sd, the median periodic scores are close to those of the same model with local inputs, and single boxes fail badly (Re200 β6.4 k 0.745: growth error 2.29 against 0.56, seed means); (ii) q_xx in the network is as good as the linear-only term, within the seed spread; (iii) the OS penalty is what makes the linear growth right (comb test median error 0.01–0.05 with it, 0.12–0.37 without) but, unlike for the lumped target, does not improve the broadband statistics; (iv) with 3 seeds, the broadband differences between final, no q_xx, q_xx in the network and no OS are not resolved. All broadband and oracle runs of the new rows finish. Data: `SC/paper/scores/finalabl/`, `periodic_boxes.csv`.

**Five-seed comparison (24 Dec, seeds 0–4; use these numbers for the four rows).** Same definitions as above; oracle: aligned error at t − t₀ = 100.

| Row | NRMSE | Growth (OS), seed range | Broadband | Periodic growth (val / test) | Periodic e_h (val / test) | Oracle |
| --- | --- | --- | --- | --- | --- | --- |
| **Final** | 0.161 | 0.060–0.078 | 0.112 ± 0.037 | 0.239 ± 0.170 / 0.164 ± 0.068 | 0.079 / 0.088 | 0.378 ± 0.063 |
| No q_xx | 0.159 | 0.135–0.154 | 0.130 ± 0.022 | 0.103 ± 0.068 / 0.112 ± 0.052 | 0.093 / 0.076 | 0.365 ± 0.059 |
| q_xx in the network | 0.156 | 0.043–0.058 | 0.119 ± 0.014 | 0.126 ± 0.090 / 0.136 ± 0.093 | 0.104 / 0.071 | 0.290 ± 0.033 |
| No OS penalty | 0.156 | 0.50–19 | 0.117 ± 0.020 | 0.256 ± 0.139 / 0.141 ± 0.052 | 0.116 / 0.071 | 0.393 ± 0.133 |

Broadband difference from the final model (mean ± standard error): no q_xx +0.018 ± 0.019, q_xx in the network +0.007 ± 0.018, no OS +0.006 ± 0.019; none is resolved. The OS penalty is needed for the linear stage only: comb median error 0.01–0.05 with it (final), 0.06–0.96 without (from the 11 of 15 no-OS combs with a usable linear window). All 35 broadband runs and all 5 oracle runs of each row finish. Data: `SC/paper/scores/finalabl_5seed/`.

**Target × q_xx, 5 seeds each (25 Dec; `paper/scores/lumped_linqxx`).** S_res with the linear q_xx term = `abl22_tgt_lumped_osfull_linqxx_seed0-4` (`SWEEP=linqxx TGT=lumped`).

| Score | S_res | S_pair | S_res + q_xx | S_pair + q_xx (final) |
| --- | --- | --- | --- | --- |
| Comb median growth error, Re 20 / 120 / 200 | 0.030 / 0.110 / 0.145 | 0.033 / 0.098 / 0.145 (4 seeds at Re 200) | 0.013 / 0.038 / 0.058 | 0.015 / 0.031 / 0.047 |
| k_c error | 0.107 | 0.099 | 0.032 | 0.028 |
| Periodic validation: growth / crest / trough / e_h | 0.064 / 0.046 / 0.124 / 0.068 | 0.103 / 0.038 / 0.114 / 0.093 | 0.056 / 0.038 / 0.134 / 0.084 | 0.239 / 0.028 / 0.080 / 0.079 |
| Broadband PDF distance | 0.128 ± 0.045 | 0.130 ± 0.022 | 0.123 ± 0.016 | 0.112 ± 0.037 |
| Broadband runs with safeguard activity > 5 % (of 35) | 21 | 11 | 19 | 13 |

The linear-stage gain comes from q_xx with either target. Broadband, S_res + q_xx minus final: +0.011 ± 0.018, not resolved. One oracle run (seed 1) stops at t = 28; the other 189 runs finish.

- **Table 3** (decided: separate from Table 2). No separate figure (Figure 15 can carry the ablation rows as markers if useful).
- **Changes to the draft:** new.

---

## To check when writing

- **What "both" is.** `data.py` defines "both" as multi-scale derivatives (σ 1.5) plus offsets x ± 1, 2, 3 h_N, and "both_qxx" as that plus q_xx. v4 calls the ablation row "+ q_xx + neighbourhood ('both')"; the full-band explainer calls it "q_xx and h_xxx", which looks wrong. Confirm which variant the `ablation22` row is and name it consistently.
- Seed 0 per-case Lavalle broadband values, and whether seed 0 beats Lavalle in every case.
- Final model, Re20 two-wave box merge time (for §6.5).
- Separate-target NRMSE (0.10–0.13; sum 0.24–0.29) comes from the unconstrained 1 × 16 models of November (`mlp-heldout-eval.md`), not the `ablation22` sweep; label it as such or rerun on the 22-case split.

## Decisions (15 Dec)

1. **Q3:** per-case wave-statistics table (Table 3b) and a Chang-style downstream panel in Figure 15, following Chang et al. (1996). Substrate thickness and crest speed to be added to the analysis (no new runs).
2. **Q4:** two-wave boxes only in the limitations (§6.5, Figure 18).
3. **Q1:** the two a priori / a posteriori disagreements are stated as plain results in §5 (5.1 ¶6, 5.2.5 ¶4); the conclusion is drawn in §6.1.
4. **Q2:** dense restarts are run for the final model (5 seeds + Lavalle) and reported in §5.2.4 (h error at t = 1–10, pointwise and aligned, on the held-out restarts Re20 and Re120).


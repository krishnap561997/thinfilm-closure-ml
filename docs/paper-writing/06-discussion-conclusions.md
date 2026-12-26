# §6 Discussion and §7 Conclusions: section plan

*15 Dec 2026. Follows* `01-outline.md` *§6–7. For each subsection: key message, paragraphs (claim of each), numbers with source, figures, and what to change in* `main_v2.tex` *(§"Conclusions", line 1555; there is no discussion section yet). Open questions are at the end.*

**Role of §6.** It interprets §5: why closed-loop tests decide, where the remaining error sits, what the uncertainty is made of, what the model costs, and where it fails. Each limitation is written as a result: what fails, by how much, the likely cause, and what would fix it. **Role of §7.** One page: the claim, the three constraints, what is open.

**Sources.** `00-argument_v4.md` §2 step 8, §10; `docs/explainers/2026-12-14-full-band-os-constraint-explainer.md` §6a, §8; `docs/plans/structured-closure-progress.md` (14 Dec late: merging analysis, cost figure); `docs/explainers/2026-12-14-rom-speedup-explainer.md`; `docs/explainers/2026-12-11-closure-spacetime-correlations-explainer.md` §9.3, §9.5; lessons doc on Martin-Linares et al. (2023).

---

## 6.1 A priori scores do not choose the model

**Key message.** A better fit to DNS states did not give a better reduced model, so the model must be chosen on closed-loop tests.

*Updated 26 Dec 2026 for the final model (ΔM_x + ΔT_w + linear q_xx, `_sg2`; seed 0 reported, seeds 0–4 for spreads). Lumped-model numbers are labelled.*

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | The cases (stated as results in §5). | (i) The unconstrained sum model has the same ΔM_x + ΔT_w target as the final model but no constraints. It fitted the DNS well a priori, but in the ROM its linear growth was 20–28 % off (twice OS at Re 120–200), its base state shifted, and its net power had the wrong sign. (ii) Neighbourhood inputs have the best a priori NRMSE (0.130, against 0.162 for the same model with local inputs; seeds 0–2, neither with q_xx) but are no better in the closed loop. In the periodic boxes (medians) test growth is 0.167 ± 0.053 against 0.129 ± 0.043 and the validation profile 0.094 against 0.090, no clear difference; single boxes fail badly (Re200 β6.4 k 0.745: growth error 2.29 against 0.56). Broadband is worse, 0.158 ± 0.022 against 0.126 ± 0.029, but within about one seed sd. (iii) Among seeds, the a priori error does not show the bad one: at Re200 β6.4, 0.139 for seed 1 (PDF distance 0.580) and 0.160 for seed 2 (0.052). |
| 2 | Why. | A priori NRMSE measures the closure on DNS states. In the closed loop the closure acts on its own states and feeds back on them, so errors that are small on DNS states but have the wrong structure can grow: wrong linear growth, a base-state offset, a wrong response at large amplitude. The constraints fix the first two. The OS penalty costs nothing a priori (0.161 with it, 0.156 without, 5 seeds); a model with no constraint at all is worse even a priori (0.289, seeds 0–2). The third is not constrained, and that is where the final model still fails (§6.5, items 1–3). |
| 3 | Contrast with earlier work (see Q4). | Martin-Linares et al. (2023) integrate an unconstrained learned operator successfully, but train and test on a periodic domain that settles to one travelling wave. An open, inlet-driven, broadband film visits a much wider set of states, and there the structure matters. One or two sentences. |
| 4 | Consequence for practice. | Choose the model and the seed on closed-loop tests: comb, neutral curve, periodic validation boxes, wave tails and oracle (Stages A–D). Keep the periodic test boxes and the broadband cases out of the ranking. State that the broadband results were already known when the final model was chosen. |

## 6.2 Where the remaining error sits

**Key message.** The remaining closure error is systematic and travels with the waves; it is not noise and not memory. It does not sit at one place on the wave.

*Updated 26 Dec 2026 for the final model (ΔM_x + ΔT_w + linear q_xx, `_sg2`; seed 0 reported, seeds 0–4 for spreads). Lumped-model numbers are labelled.*

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | It travels with the waves. | Error e = (ΔM_x + ΔT_w) − S\_θ, seed 0, on the DNS bursts (14 training cases, 5 bursts each) and 4 dense runs, both sides filtered with σ = 0.5. Along the wave ridge it keeps 0.97 of its correlation after 0.5 time units (median over the burst cases; range 0.83–0.99), nearly as much as h itself (0.99–1.00). At τ = 0.1 it keeps 0.90–1.00, so there is almost no fast, noisy part. The lumped model's error had one (0.85 at τ = 0.5), because its target contains ∂ₜq. A ±0.49 time window keeps 79 % of the variance of e (median), so averaging in time would not remove it. |
| 2 | Where it sits. | *A priori:* no common place. In the crest-averaged error of the tallest third of the waves, the largest values lie anywhere from 8 h_N behind to 10 h_N ahead of the crest, depending on the case, and the 5 h_N ahead of the crest hold 21 % of it (median), about their share of the window. The earlier statement, that the error is concentrated ≈ 2 h_N ahead of the crest and on the ripples, was for the lumped residual and must not be used for the final model. *In the closed loop:* the error shows as waves that grow too fast and crests that are too high (oracle 7–27 % at t − t₀ = 100), see §6.5 item 1. |
| 3 | What would reduce it. | Not memory (the history test, §4.1, is on the targets and does not depend on the model). The linear q_xx term, listed here before as a candidate, is now in the model: it cuts the cut-off error from 0.099 to 0.028, and the periodic growth error did not improve with it (validation 0.239 ± 0.170 against 0.103 ± 0.068 without). What is missing is information on finite-amplitude growth: saturated and merging waves in training, or a loss on their growth rate. Training through the solver on short rollouts is not supported by a first check: the error over 1–10 time units does not predict the closed-loop scores (`docs/plans/rollout-training-plan.md` §3.1). One sentence each. |

- **Figure 16** (`fig16_wave_shape.py`, made): (a) the lumped residual S and what a local fit leaves of it, conditioned on the crest; (b) crest-aligned mean profiles in broadband, DNS against Lavalle and the learned models. **To fix:** panel (a) shows the lumped target, not the final one; redo it with e from `scripts/paper/closure_error_final.py`, or say so in the caption.

## 6.3 Uncertainty and metrics

**Key message.** The spread between training seeds is larger than the inlet noise, mostly because of one case; and for wave trains, pointwise errors beyond a few periods measure phase, which even the DNS fixes only to a mesh-dependent level.

*Updated 26 Dec 2026 for the final model (ΔM_x + ΔT_w + linear q_xx, `_sg2`; seed 0 reported, seeds 0–4 for spreads). Lumped-model numbers are labelled.*

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Seed vs noise. | Broadband case-mean sd over seeds 0.037; over inlet-noise realisations 0.006 (measured on the lumped model with the forced band, not repeated for the final model; Lavalle 0.005). That is about 6×, but without Re200 β6.4 the seed sd falls to 0.012, about 2×. Periodic growth error (box median) sd over seeds: 0.170 on validation, 0.078 on the in-range test boxes. So error bars are seed spreads, and a single reported model needs a stated selection rule (§4.4). |
| 2 | Phase as a metric. | In the oracle at t − t₀ = 100, seed 0 has a pointwise error of 0.62 and 0.36 after alignment. Over the seeds, alignment removes 37–67 % of the error. The DNS's own L14/L15 difference is 0.85–0.92 pointwise and 0.19–0.24 aligned. So long-time pointwise errors are not a fair metric for wave trains; aligned shape errors and statistics are. *Speed:* during growth in the periodic boxes it does not separate the models (median error Lavalle 1.3 %, final 0.7–4.6 %). On saturated waves it does: Lavalle 11 %, final 2.5–5.0 % (seed 0 2.5 %). The earlier statement that speed is right for every closure holds only for the growth stage. |
| 3 | The DNS's own offsets. | Open-domain DNS waves are 3–7 % slow against experiment (≈ 1 % from the inlet flux); the ROM inlet carries q = 1 against the DNS's 0.98, and a flux-matched ROM inlet changes no ranking. One or two sentences; detail in §3. |

## 6.4 Cost

**Key message.** The learned ROM costs about 2.7 times Lavalle and two orders of magnitude less than the DNS.

*Updated 26 Dec 2026 for the final model (ΔM_x + ΔT_w + linear q_xx, `_sg2`; seed 0 reported, seeds 0–4 for spreads). Lumped-model numbers are labelled.*

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Numbers. | Per broadband case (t = 0–2000), seed 0: DNS 336–1225 CPU h (6 cases; Re120 β45 timing missing); Lavalle 1.4–1.6 CPU h; learned ROM 3.5–4.3 CPU h (0.9–1.1 h on 4 cores) with the single-precision network (`fast_mlp`), 14–17 CPU h in double precision. Median DNS/ROM CPU-time ratio 120 (double 33, Lavalle 322). The lumped model took 3.1–3.3 CPU h; the runs were not timed side by side, so do not assign the difference to the q_xx term. |
| 2 | Where the overhead is, and what does not change. | Network ≈ 57 % of run time, Gaussian derivative filters ≈ 14 % (profiled on the lumped model; the final one adds one filter, for q_xx). Single precision leaves the broadband statistics unchanged (seed 0 PDF distance the same to 0.001 in all 7 cases). Results in the paper are double precision; the cost figure shows both. |
| 3 | Cost against accuracy. | Case-mean PDF distance against CPU hours: Lavalle 0.230 at about 1.5 CPU h, learned 0.111 at about 4 CPU h, DNS at 336–1225 CPU h (Figure 17). |

- **Figure 17** (`fig17_cost.py`, made with the final model).

## 6.5 Limitations

**Key message.** The model amplifies finite-amplitude waves too strongly: they grow too fast, merge too early at higher Re and, at Re200 β6.4, become too long. The size of this error depends on the training seed. The model also relies on the safeguard near the highest crests and is trained for a stated envelope.

*Updated 26 Dec 2026 for the final model (ΔM_x + ΔT_w + linear q_xx, `_sg2`). Ranges are over seeds 0–4; the reported model is seed 0. Seed 1 fails the flux test A3 and cannot be the reported seed. Numbers for the earlier lumped model are labelled.*

Each item: what fails, by how much, the likely cause, the fix.

| \# | Limitation | Content and numbers |
| --- | --- | --- |
| 1 | Growth at finite amplitude is too fast. | This replaces the OS band trade-off, which does not carry over (last sentence). Growth of strictly small waves is right: comb median error 0.011–0.019 / 0.021–0.036 / 0.043–0.050 at Re 20 / 120 / 200 (Lavalle about 0.03 / 0.28 / 0.37). But in the periodic boxes, where the fit covers wave amplitudes of about 0.06–0.25, the growth error (median over the boxes) is 0.239 ± 0.170 on validation (seed 0 0.173) and 0.149 ± 0.078 on the in-range test boxes (seed 0 0.198). Lavalle has 0.360 / 0.287; the earlier lumped model was much better here, 0.064 / 0.040. The oracle shows the same: crests 7–27 % too high at t − t₀ = 100 (seed 0 11 %). *Cause:* the OS penalty fixes only infinitesimal waves; nothing in training fixes the growth of larger ones. This is the price of the target chosen: ΔM_x + ΔT_w + q_xx is better on linear growth, cut-off and tails, lumped on finite-amplitude growth and crest height. *Band:* with the penalty on the forced band only, broadband is worse (0.184 ± 0.022 against 0.122 ± 0.047, seeds 0–2) and comb medians are similar, so the whole band costs nothing visible. |
| 2 | Waves merge too fast at higher Re. | *Updated 26 Dec for the final model (linqxx, seeds 0–4; seed 0 in brackets).* Two-wave boxes, merge time (box mode ≥ 0.3): Re20 DNS 406, final 401–522 (474), on time or late; Re120 DNS does not merge by t = 600 (box mode peaks at 0.09, then falls), final 246–316 (316), Lavalle 358; Re200 β6.4 DNS not merged by 700 but close (box mode 0.26 and rising), final 376–605 (514), Lavalle none. So Re120 is a wrong outcome, Re200 mainly a timing error. *Cause:* growth rate of the box mode on the saturated wave, DNS against final: Re20 0.020 / 0.014–0.019 (0.015); Re120 0.013 / 0.022–0.032 (0.023), 1.7–2.4 times too fast; Re200 0.013 / 0.015–0.026 (0.016). As a fraction of the flat-film OS rate at Re 20 / 120 / 200: DNS 0.37 / 0.40 / 0.65, final 0.26–0.35 / 0.68–0.99 / 0.75–1.29. The Re120 excess holds for every fit window tried. At Re200 seeds 0 and 2 are only 15–20 % too fast, so growth before saturation also matters there. In the linear stage the final model's seeds scatter more (0.49–1.85 of OS over the three boxes; DNS 0.96–1.12). The earlier lumped model was worse at Re120 (merge 221–248, rate 0.034–0.043). One DNS run per box. Merging is a secondary instability of the saturated wave, which the OS penalty (linear, about the flat film) and the training data do not constrain; the old band and λ0 behave the same. *Consequence:* the broadband run at the same Re200 β6.4 has waves 1.5–2.7 × too long in every seed (seed 0 1.8 ×), consistent with merging too early, though the link is not proven. In the other six cases the wavelength is 0.70–1.13 of DNS (seed 0 0.88–1.09), so no general trend with Re is claimed. *Fix:* not obvious; periodic two-wave states as training data would cost the validation set. More capacity does not help (tested on the lumped model; "final" in this sentence is lumped): 3 × 128 (whole band, seeds 0–2) merges at the same too-early time at Re120 (208–283) and earlier than every final seed at Re200 β6.4 (339–355 against 398–700+), with σ_sat 2.19 ± 0.30 of DNS against 1.79 ± 0.12 (§5.2.5 ¶5). The missing information is the secondary instability itself, not network size. |
| 3 | Seed sensitivity, concentrated at one held-out point. | Broadband case mean 0.081–0.173 over seeds (0.112 ± 0.037; seed 0 0.111; Lavalle 0.230). The spread comes from Re200 β6.4: 0.052–0.580 (seed 0 0.226; Lavalle 0.291). Without it the five seeds give 0.088 ± 0.012; without seed 1 the seven-case mean is 0.096 ± 0.015. At this point the bad seeds all fail the same way, with waves too tall and too long: seed 1 has mean crest 1.40 (DNS 1.16), p90 crest 1.85 (1.38) and wavelength 2.7 × DNS; seed 0 has 1.24, 1.55 and 1.8 ×. Only seed 2 is close (crests 1.17 and 1.40, PDF distance 0.052), though its waves are still 1.5 × too long. The a priori error does not flag it: 0.139 for seed 1, 0.160 for the good seed 2. The periodic validation boxes do flag seed 1: it nearly dries out and reverses the flux at Re80 Ca0.02 β45, so A3 excludes it. They do not flag the milder error of seed 0. *Cause:* not isolated; consistent with item 1. *Fix:* the stated seed rule and the 5-seed spread (done). A 5-member ensemble was tested on the lumped model only: it removed that model's gross failures at Re120 β90 (0.206 against 0.54–0.71) but did not match its good seeds (0.14–0.17). The final model does not have that failure (0.070–0.129 at Re120 β90). |
| 4 | Extrapolation, and the lowest inclination. | *Outside the training range* (seeds 0–4, mean in brackets): Re250 growth error 0.39–0.71 (0.53; Lavalle 0.60) and profile error 0.09–0.31 (0.18; Lavalle 0.24), so little better than Lavalle; Re77 β20° growth 0.05–0.67 (0.33; Lavalle 0.40); Re45 β20° 0.03–0.25 (0.11; Lavalle 0.17), but seed 1 loses the mean flux there; Re40 Ca0.002 0.10–0.18 (0.13), worse than Lavalle (0.07). *Inside it,* β 6.4° has the weakest broadband case (Re200, item 3), and at Re80 β6.4 seed 0 (0.151) is worse than Lavalle (0.106), while seeds 1–4 are better (0.030–0.091). State the trained envelope (Re 10–200, Ca 0.001–0.1, β 6.4–90°) and that use outside it needs new data. |
| 5 | Reliance on the safeguard. | With `_sg2` every run finishes (35/35 broadband, 130/130 periodic). Without it the oracle also finishes for all five seeds, but solitary waves run away: 31 of the 64 scored runs blew up, including all 20 at Re ≥ 120 (26 more were unfinished when scored). *Activity on broadband:* it touches few cells, 0–0.5 % for seed 0 and up to 4.7 % over all seeds, but they lie near the crests, where the closure is large. Measured by how much of the closure it changes (‖S_raw − S_sg2‖ / ‖S_raw‖), it exceeds 5 % in 13 of 35 runs: every seed at Re40 Ca0.04 (0.12–0.40), four of five at Re120 β45 (0.17–0.30), two at Re120 β90 (0.07, 0.10), and seed 1 at Re200 β6.4 (0.44) and Re80 β90 (0.05). For seed 0 it is 0.12 and 0.17 at the first two and ≤ 0.012 elsewhere. So it is not just a rarely used backstop, and the broadband results must be reported with this activity. In the in-range periodic boxes it is active in 6 of 110 runs, never for seed 0. *Consequence:* on large solitary waves outside the training envelope the safeguard switches the closure off, and the wave speed is Lavalle's by construction. |
| 6 | Grid and scheme dependence. | The earlier reason no longer applies: the ΔM_x + ΔT_w target comes from the DNS profiles, not from the ROM's discrete operator, so the closure is not trained to correct the ROM's own discretisation error. That error therefore stays in the results. The closure has only been run at dx = 0.2 with the MUSCL–Rusanov scheme in the reported tests; another grid or flux needs a check, not necessarily retraining. |
| 7 | Scope. | 2D, passive gas, Re ≤ 200 (justified in §2.1). ΔP_x cannot be extracted reliably and ΔD_x is negligible; the data target leaves both out. The OS penalty applies to the whole closure, so it can make up for the missing ΔP_x for infinitesimal waves but not for large ones. The training split was chosen on broadband results before the validation set existed (§4.4). The final target was chosen later by Stages A–D, which do not rank on broadband, but the broadband results were known by then. |

- **Figure 18** (`fig18_limits.py`, made): (a–c) box-mode amplitude against time in the three two-wave boxes; (d) crest-aligned profiles at Re200 β6.4 for seeds 0–4 against the DNS; (e) PDF distance for the same case. Panels (d, e) replace the lumped model's Re120 β90.

## 7. Conclusions

**Key message.** A stable backbone plus a small, local correction learned from DNS gives a reduced model that is about twice as close to held-out DNS statistics as its backbone, at about 2.7 times its cost. The constraints make its linear behaviour right; finite-amplitude growth is still too fast.

*Updated 26 Dec 2026 for the final model (ΔM_x + ΔT_w + linear q_xx, `_sg2`; seed 0 reported, seeds 0–4 for spreads). Lumped-model numbers are labelled.*

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | What was done. | Lavalle backbone; exact depth-integrated momentum equation; ΔM_x + ΔT_w from DNS as target; local, memoryless 2 × 64 network on (h, q, h_x, q_x, h_xx; Re, Ca, β) plus a linear q_xx term; OS penalty over the whole unstable band. |
| 2 | What it achieves (seed 0, 5-seed mean in brackets, Lavalle last). | *Linear:* comb median growth error at Re 20 / 120 / 200 0.014 / 0.027 / 0.043 (0.015 / 0.031 / 0.047) vs about 0.03 / 0.28 / 0.37. *Periodic test boxes in range (box medians):* crest height 0.019 (0.017) vs 0.129; profile 0.054 (0.054) vs 0.136; speed 0.028 (0.029) vs 0.088; early nonlinear growth 0.198 (0.149) vs 0.287, the weakest gain. *Oracle:* aligned shape error at t − t₀ = 100 0.36 (0.38) vs 0.55, equal to the exact ΔM_x + ΔT_w corrections (0.38); averaged over the run it is 0.29 (0.31) against 0.21 for the exact ones and 0.50 for Lavalle. *Broadband PDF distance:* 0.111 (0.112 ± 0.037) vs 0.230. Range Re 20–200, β 6.4–90°. Cost about 2.7× Lavalle, \~120× less than DNS. |
| 3 | What makes it work. | Flat-film exactness keeps the base state. The OS penalty makes linear growth right (comb median error 0.01–0.05 with it, 0.06–0.96 without). It does **not** explain the broadband gain: without it broadband is 0.117 ± 0.020 against 0.112 ± 0.037, no difference. The safeguard makes every run finish. Closed-loop tests, not a priori scores, decide. Do not write "the constraints, not the network, make it work": that was a lumped-model result. |
| 4 | What is open. | Finite-amplitude growth, and with it merging at higher Re and the too-long waves at Re200 β6.4 (needs a constraint or data on saturated waves); seed robustness; extension to 3D, sheared gas and higher Re; the same approach for other two-equation backbones. See Q5. |

- **Changes to the draft:** §"Conclusions" (line 1555) is empty; written last, after §6.

---

## Numbers used in §6–7 and their sources

| Number | Value | Source |
| --- | --- | --- |
| Unconstrained sum model in the ROM | growth 20–28 % off, 2× OS at Re 120–200 | `00-argument_v4.md` item 4 |
| Neighbourhood vs local inputs, neither with q_xx, seeds 0–2 | a priori 0.130 vs 0.162; broadband 0.158 vs 0.126; periodic test growth (box median) 0.167 vs 0.129 | `05-results.md`, ablation of 24 Dec |
| No OS penalty vs final, 5 seeds | a priori 0.156 vs 0.161; broadband 0.117 vs 0.112 | `05-results.md`, five-seed table |
| Error of the final closure along the ridge at τ = 0.5 | 0.97 (median of 14 burst cases); lumped 0.85 | `scripts/paper/closure_error_final.py --runs 5` (26 Dec); correlations explainer §9.5 |
| Broadband sd, seeds / noise | 0.037 (0.012 without Re200 β6.4) / 0.006 | `paper/scores/stepb5/broadband.csv`; noise from the lumped model, `broadband_noise_floor.csv` |
| Cost per broadband case | DNS 336–1225 CPU h; Lavalle 1.4–1.6; learned 3.5–4.3 (fast), 14–17 (double); median ratio 120 / 33 / Lavalle 322 | `cost_table.py`, linqxx seed 0 (26 Dec) |
| Network / filter share of run time | ≈ 57 % / ≈ 14 % (lumped model) | v4 limitation 6 |
| Periodic scores (box medians), oracle | §7 ¶2 | `paper/scores/periodic_boxes.csv`, `c4_oracle.csv` |
| Merge times (final = linqxx, seeds 0–4, seed 0 in brackets) | Re20 DNS 406, final 401–522 (474); Re120 DNS none to 600, final 246–316 (316), Lavalle 358; Re200 DNS none by 700 (A₁ 0.26, rising), final 376–605 (514), Lavalle none | `paper/scores/merging.csv` (26 Dec) |
| Box-mode growth on saturated wave, fraction of OS, Re 20 / 120 / 200 | DNS 0.37 / 0.40 / 0.65; final 0.26–0.35 / 0.68–0.99 / 0.75–1.29 | `scripts/periodic/merging.py` functions, linqxx seeds 0–4 (26 Dec) |
| Seed spread at Re200 β6.4 | PDF distance 0.052–0.580, seed 0 0.226 | `paper/scores/stepb5/broadband.csv` |
| Periodic growth and profile errors | limitation 1 (box medians), limitation 4 (single boxes) | `paper/scores/periodic_boxes.csv` |
| Comb growth errors | limitation 1 | `paper/scores/stepb5/rom_tests.txt`; forced band `finalabl/` |
| Solitary runs without safeguard | 31 of 64 scored blew up (90 planned) | `paper/scores/solitary_linqxx.csv` (20 Dec, partial) |
| Safeguard activity, broadband | > 5 % of the closure in 13 of 35 runs (seed 0: 2 of 7); 0–4.7 % of cells | `paper/scores/sg2_activity.csv` |

**Correction to earlier docs:** v4 §5 and the §5 plan said "Re200 β6.4 DNS merges at ≈ 700". The merging analysis of 14 Dec (late) corrected this to "not merged by 700 (box mode 0.26)". Use the corrected value.

## Decisions (15 Dec)

- **Q1.** Run the 5-member ensemble average of S (final model seeds 0–4, `_sg2`) on the 7 broadband held-out cases. If it removes the Re120 β90 failures, §6.5 limitation 3 reports it as a tested remedy with its cost; if not, as tested and insufficient. **Status (17 Dec):** done. Tested and partial: it removes the Re120 β90 seed failures (0.206 against 0.54–0.71) but stays worse than seeds 0–2 there (0.14–0.17); case mean 0.094 against 0.115 for seed 0. Written into limitation 3.
- **Q2.** Seed-4 cause (network vs safeguard fade) stated as untested; no extra run.
- **Q3.** Figure 16 has two panels: (a) a priori, closure error e_Sθ conditioned on the crest (`xt_fig5_crest.png`); (b) a posteriori, ROM−DNS h error conditioned on the crest in the broadband runs (new analysis, no new runs).
- **Q4.** Keep one or two Martin-Linares sentences in §6.1.
- **Q5.** Keep a short "what is open" paragraph in §7.

## Open questions for §6–7 (answered)

- **Q1. Ensemble average as a remedy.** Limitation 3 lists a 5-member ensemble average of S as a possible fix (5× network cost, so about 5× the learned ROM's overhead). It has not been run. Mention it only as future work, or run it on the 7 broadband cases (35 runs, \~1 h each with `fast_mlp`, on bala1s-b) to show whether it removes the Re120 β90 failures? **KK: Run it on 7 broadband cases to see if it fixes it**
- **Q2. Seed 4 cause and effect.** Whether the network drives q down on thick parts by itself, or the safeguard's fade holds the film in that state, is untested. One run (seed 4, Re120 β90, `_sg` instead of `_sg2`, ≈ 4 h CPU) would separate the two. Run it, or state it as untested? **KK: State it as untested**
- **Q3. Figure 16, remaining error.** (a) A priori: the trained closure's error e_Sθ conditioned on the crest, from the correlation study (`xt_fig5_crest.png` exists); or (b) a posteriori: ROM−DNS h error conditioned on the crest in the broadband runs (new analysis, no new runs). (a) is ready and shows where the closure is wrong; (b) shows where the solution is wrong. Which, or both as panels? **KK: Both**
- **Q4. Martin-Linares comparison in §6.1.** Keep the one or two sentences on why their unconstrained operator works in a periodic box and ours would not in an open broadband film, or leave the comparison to the introduction? **KK: Keep one or two sentences here**
- **Q5. Outlook in §7.** Keep a short "what is open" paragraph (merging, seed robustness, 3D / gas shear / higher Re, other backbones), or end on the results alone? **KK: Keep a short what is open**

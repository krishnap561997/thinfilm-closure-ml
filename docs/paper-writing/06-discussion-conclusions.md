# §6 Discussion and §7 Conclusions: section plan

*15 Dec 2026. Follows* `01-outline.md` *§6–7. For each subsection: key message, paragraphs (claim of each), numbers with source, figures, and what to change in* `main_v2.tex` *(§"Conclusions", line 1555; there is no discussion section yet). Open questions are at the end.*

**Role of §6.** It interprets §5: why closed-loop tests decide, where the remaining error sits, what the uncertainty is made of, what the model costs, and where it fails. Each limitation is written as a result: what fails, by how much, the likely cause, and what would fix it. **Role of §7.** One page: the claim, the three constraints, what is open.

**Sources.** `00-argument_v4.md` §2 step 8, §10; `docs/explainers/2026-12-14-full-band-os-constraint-explainer.md` §6a, §8; `docs/plans/structured-closure-progress.md` (14 Dec late: merging analysis, cost figure); `docs/explainers/2026-12-14-rom-speedup-explainer.md`; `docs/explainers/2026-12-11-closure-spacetime-correlations-explainer.md` §9.3, §9.5; lessons doc on Martin-Linares et al. (2023).

---

## 6.1 A priori scores do not choose the model

**Key message.** Twice a better a priori model did worse in the closed loop, so the model must be chosen on closed-loop tests.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | The two cases (stated as results in §5). | (i) The unconstrained sum model fitted S well a priori but in the ROM had linear growth 20–28 % off (twice OS at Re 120–200), a shifted base state with spurious equilibria, and net power of the wrong sign. (ii) "Both" has the best a priori NRMSE (0.233 vs 0.278 over seeds 0–2) and is worse on broadband (0.156 ± 0.038 vs 0.096 ± 0.020) and on periodic test growth (0.159 vs 0.073). |
| 2 | Why. | A priori NRMSE measures the closure on DNS states. In the closed loop the closure acts on its own states and feeds back on them. Errors that are small on DNS states but have the wrong structure (wrong linear growth, a base-state offset, a large-amplitude response the data do not pin down) grow. The constraints act exactly on these structures, which is why they cost nothing a priori (0.31 vs 0.28) and decide the closed loop. |
| 3 | Contrast with earlier work (see Q4). | Martin-Linares et al. (2023) integrate an unconstrained learned operator successfully, but train and test on a periodic domain that settles to one travelling wave. An open, inlet-driven, broadband film visits a much wider set of states, and there the structure matters. One or two sentences. |
| 4 | Consequence for practice. | Selection on a closed-loop validation set (here the periodic validation boxes), with the closed-loop test set kept apart. |

## 6.2 Where the remaining error sits

**Key message.** The remaining closure error is systematic, sits on the steep fronts and capillary ripples, and travels with the waves; it is not noise and not memory.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | It travels with the waves. | The leftover of the local fit, and the trained closure's error e_Sθ = S − S\_θ, keep 0.85 of their correlation along the wave ridge at τ = 0.5; only about 10 % decorrelates at once (the ∂ₜq noise). Time windows remove mostly the fast part (window ±0.49 keeps 43 % of the leftover), which is why window targets did not help. |
| 2 | It sits on fronts and ripples. | Crest-conditioned averages: the error is concentrated ≈ 2 h_N ahead of the crest (steep front) and on the capillary ripples, and is odd about the crest like the terms themselves. In the closed loop: the back of the wave at Re80 Ca0.04 and the ripple phase in the oracle. |
| 3 | What would reduce it. | Not memory (the history test, §4.1). Candidates: sampling weighted by \|h_x\| or by the ripple region; a q_xx term in the linear part (it fixes the short-wave OS fit, 84 of 85 points vs 52) if a way is found to keep its closed-loop cost down; training through the solver (a posteriori loss). One sentence each. |

- **Figure 16:** remaining error conditioned on the crest: see Q3 for a priori vs a posteriori.

## 6.3 Uncertainty and metrics

**Key message.** The uncertainty of the results is dominated by the training seed, not by inlet noise; and for wave trains, pointwise errors beyond a few periods measure phase, which even the DNS fixes only to a mesh-dependent level.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Seed vs noise. | Broadband case-mean sd over seeds 0.046, over inlet-noise realisations 0.006 (Lavalle 0.005): about 8×. Periodic growth sd over seeds 0.024 / 0.029. So error bars are seed spreads, and a single reported model needs a stated selection rule (§4.4). |
| 2 | Phase as a metric. | In the oracle about half the long-time error is phase, of the size of the L14/L15 difference (0.85–0.92 pointwise, 0.19–0.24 aligned); the periodic boxes show correct speeds (1–2 %) for every closure, Lavalle included. Speed does not discriminate closures; growth, amplitude and shape do. Long-time pointwise errors are not a fair metric for wave trains; aligned shape errors and statistics are. |
| 3 | The DNS's own offsets. | Open-domain DNS waves are 3–7 % slow against experiment (≈ 1 % from the inlet flux); the ROM inlet carries q = 1 against the DNS's 0.98, and a flux-matched ROM inlet changes no ranking. One or two sentences; detail in §3. |

## 6.4 Cost

**Key message.** The learned ROM costs about twice Lavalle and two orders of magnitude less than the DNS.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Numbers. | Per broadband case (t = 0–2000): DNS 336–1225 CPU h; Lavalle 1.4–1.6 CPU h (0.36–0.39 h on 4 cores); learned ROM 3.1–3.3 CPU h (0.76–0.83 h on 4 cores) with the single-precision network (`fast_mlp`), 15–17 CPU h in double precision. Median DNS/ROM CPU-time ratio 150 (Lavalle 322). |
| 2 | Where the overhead is, and what does not change. | Network ≈ 57 % of run time, Gaussian derivative filters ≈ 14 %. Single precision leaves broadband statistics unchanged (seed 0 case mean 0.115 in both, per case within 0.001). Results in the paper are double precision; the cost figure uses `fast_mlp`. |
| 3 | Cost against accuracy. | PDF distance against CPU hours: the learned ROM sits between Lavalle and DNS in cost and much closer to DNS in accuracy (Figure 17). |

- **Figure 17:** cost (made: `cost_fig.py` → `structured_closure/figures/cost.png`).

## 6.5 Limitations

**Key message.** The model is least reliable for the slow merging of waves at higher Re and is sensitive to the training seed at one held-out point; it relies on a rarely used safeguard and is trained for a stated envelope.

Each item: what fails, by how much, the likely cause, the fix.

| \# | Limitation | Content and numbers |
| --- | --- | --- |
| 1 | OS band trade-off (one sentence). | The whole band removes the near-cut-off over-prediction (1.7–1.9× → −9 to −12 %) and lowers periodic growth error, but the comb median at Re 120–200 roughly doubles (0.06–0.09 → 0.11–0.16) while the maximum falls, and the broadband mean is slightly worse and more seed-sensitive. A penalty weighted towards ω\_max or a larger λ\_lin might recover both; not tested. |
| 2 | Waves merge too fast at higher Re. | Two-wave boxes, merge time (box mode ≥ 0.3): Re20 DNS 406, final 423–531 (matches); Re120 DNS does not merge by t = 600 (box mode 0.03–0.06), final 221–248, Lavalle 358; Re200 β6.4 DNS not merged by 700 (box mode 0.26), final 398–512, Lavalle none. *Cause:* in the linear stage the box mode grows about right (DNS 0.96–1.12 of OS, final 0.80–1.06); on the saturated wave the DNS slows it to 0.4–0.65 of the flat-film rate while the ROM keeps growing at 1.05–1.3 × OS. Merging is a secondary instability of the saturated wave, which the OS penalty (linear, about the flat film) and the training data do not constrain; the old band and λ0 behave the same. *Consequence:* coarsening statistics in open domains may be biased at Re ≳ 100 (broadband wavelength ratio, seed 0: 0.77–1.19 of DNS; no clear trend claimed). *Fix:* not obvious; periodic two-wave states as training data would cost the validation set. More capacity does not help: 3 × 128 (whole band, seeds 0–2) merges at the same too-early time at Re120 (208–283) and earlier than every final seed at Re200 β6.4 (339–355 against 398–700+), with σ_sat 2.19 ± 0.30 of DNS against 1.79 ± 0.12 (§5.2.5 ¶5). The missing information is the secondary instability itself, not network size. |
| 3 | Seed sensitivity, concentrated at one held-out point. | Broadband case mean 0.076–0.178 over seeds (sd 0.046). Re120 β90 (Re 120, Ca 0.02, vertical): 0.14–0.17 in seeds 0–2, 0.54–0.71 in seeds 3–4; without it 0.093 ± 0.018. Seed 3 overgrows (solitary-like waves ≈ 40 % too tall, mean crest 2.41 vs 1.57, mean film thinned to 0.87); seed 4 forms thick, slow, too-sinusoidal humps (mean h 1.08, skew 0.36 vs 1.12, wavelength 42 vs 37) with near-dry troughs (0.04–0.05). Each settles early into a steady wrong state. Not flagged by the a priori metrics (NRMSE 0.149–0.151, inside the good seeds' range) nor by the periodic validation box at the same point (mild versions of the same tendencies); the same two seeds were also worst with the old band. *Cause:* nothing in training pins down the large-amplitude behaviour at this point; the OS penalty constrains only infinitesimal waves. *Fix:* the stated seed rule and 5-seed spread (done); a larger network is not one: 3 × 128 cuts the seed spread of periodic growth error (validation box mean 0.047 ± 0.005 against 0.067 ± 0.021 over seeds 0–2) but has worse saturated waves in every subset and was not run on the broadband cases, so its behaviour at Re120 β90 is untested; a 5-member ensemble average of S (5× the network cost), **tested: a partial remedy**. Broadband case-mean PDF distance 0.094 against 0.115 for seed 0 and 0.128 ± 0.045 for the 5-seed mean (Lavalle 0.230); better than seed 0 on 6 of 7 cases (Re120 β45 0.097 vs 0.172, Re200 β6.4 0.096 vs 0.138). At Re120 β90 it avoids the failures of seeds 3–4 (0.54–0.71) but scores 0.206, worse than seeds 0–2 (0.14–0.17): it overgrows in the same direction as seed 3, more mildly (mean crest 1.70 vs DNS 1.57 and seed 3 2.41; p90 crest 2.32 vs 1.99; std h 0.44 vs 0.33; wavelength 29 vs 37; envelope error 0.38). So averaging removes the gross seed failures but does not recover the good seeds' accuracy at this point. It has no periodic validation runs, so the selection rule (08 §4) cannot choose it; it is reported as a remedy, not as the model. Runs 15 Dec, `mlp_lumped_s0.5_L10_ext22_osfull_ens5_sg2`; scores job 55814253, `rom/broadband/broadband_ens5.csv`; a long periodic box at this point as an extra validation case. See Q2. |
| 4 | Extrapolation. | Re250 growth error 0.14 averaged over seeds (0.01–0.34) against a test mean of 0.07, profile 0.17; β 6.4° gives some of the weakest broadband cases (Re200 β6.4 0.07–0.14 across seeds); Re80 Ca0.04 has the wrong wave-back shape; β 20° boxes: Re45 below the test mean (growth 0.04, profile 0.05), Re77 above (0.17, 0.13). State the trained envelope (Re 10–200, Ca 0.001–0.1, β 6.4–90°) and that use outside it needs new data. |
| 5 | Reliance on the safeguard. | Without `_sg2` the ROM crashes when a trough drains to a near-dry state; with it every run finishes (35/35 broadband, 130/130 periodic, 63/63 ablation broadband). Where it fades the correction the ROM is Lavalle. Activity (t ≥ 1000, weight < 0.99): 0.1–0.2 % of cell-time for seeds 0–2; at Re120 β90 1.9 % for seed 3 and 24 % for seed 4 (9 % with the correction mostly off), driven by q falling below the training envelope on thick parts of the film. For the reported model it is a rarely used backstop; for a bad seed at a hard point it can hold the film in an unphysical state instead of crashing. The oracle crash of seed 4 (raw closure) is a crest overshoot, not a drain, so the safeguard covers more than one failure mode. |
| 6 | Grid and scheme dependence (from §2/§4.2 decision). | The target is computed with the ROM's discrete operator, so the closure is tied to dx = 0.2 and the MUSCL–Rusanov scheme; a different grid or flux needs retraining or a check. |
| 7 | Scope. | 2D, passive gas, Re ≤ 200 (justified in §2.1); ΔP_x not extractable reliably and modelled only inside the lumped target; training split and target chosen on broadband results before the validation set existed (§4.4). |

- **Figure 18:** limitations: (a) box-mode amplitude vs time in the three two-wave boxes, DNS vs Lavalle vs final (`scripts/periodic/merging.py`, `figures/merging.png` exists); (b) Re120 β90 h profiles / statistics for seeds 2, 3, 4 vs DNS, with the safeguard weight for seed 4 (`bb_case_profile.py`, `sg_activity.py`). To make.

## 7. Conclusions

**Key message.** A stable backbone plus a small, constrained, local correction learned from DNS gives a reduced model that reproduces held-out DNS far better than its backbone at about twice its cost; the constraints, not the network, make it work.

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | What was done. | Lavalle backbone; exact depth-integrated momentum equation; lumped DNS residual as target; local, memoryless 2 × 64 network on (h, q, h_x, q_x, h_xx; Re, Ca, β). |
| 2 | What it achieves (seed 0, 5-seed mean in brackets). | Periodic linear growth error 0.039 vs 0.38 (0.073); crest height 0.023 vs 0.13; profile 0.075 vs 0.17; oracle wave shape as close as the exact DNS corrections; broadband PDF distance 0.115 vs 0.230 (0.128 ± 0.046); Re 20–200, β 6.4–90°; about 2× Lavalle's cost, \~150× less than DNS. |
| 3 | What makes it work. | Flat-film exactness, the OS penalty over the whole unstable band, the run-time safeguard; without the OS penalty about half the broadband gain remains and linear growth is no better than Lavalle's. Closed-loop tests, not a priori scores, decide. |
| 4 | What is open. | Merging at higher Re (a nonlinear, saturated-wave constraint); seed robustness (ensembles, nonlinear validation cases); extension to 3D, sheared gas and higher Re; the same approach for other two-equation backbones. See Q5. |

- **Changes to the draft:** §"Conclusions" (line 1555) is empty; written last, after §6.

---

## Numbers used in §6–7 and their sources

| Number | Value | Source |
| --- | --- | --- |
| Unconstrained sum model in the ROM | growth 20–28 % off, 2× OS at Re 120–200 | `00-argument_v4.md` item 4 |
| "Both" vs final, seeds 0–2 | a priori 0.233 vs 0.278; broadband 0.156 vs 0.096; periodic test 0.159 vs 0.073 | item 5 |
| e_Sθ ridge correlation at τ = 0.5 | 0.85 | correlations explainer §9.5 |
| Broadband sd, seeds / noise | 0.046 / 0.006 | v4 §2 step 7 |
| Cost per broadband case | DNS 336–1225 CPU h; Lavalle 1.4–1.6; learned 3.1–3.3 (fast), 15–17 (double); median ratio 150 / 322 | progress 14 Dec (late); v4 limitation 6 |
| Network / filter share of run time | ≈ 57 % / ≈ 14 % | v4 limitation 6 |
| Merge times | Re20 DNS 406, final 423–531; Re120 DNS none to 600, final 221–248, Lavalle 358; Re200 DNS none by 700 (A₁ 0.26), final 398–512, Lavalle none | progress 14 Dec (late), `merging.csv` |
| Box-mode growth on saturated wave | DNS 0.4–0.65 of OS; final 1.05–1.3 × OS (Re 120–200) | same |
| Re120 β90 seed failures | see table in limitation 3 | full-band explainer §6a |
| Safeguard activity | seeds 0–2 0.1–0.2 %; seed 3 1.9 %; seed 4 24 % | full-band explainer §6a |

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

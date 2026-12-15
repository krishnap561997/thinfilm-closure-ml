# Paper 1: argument, v3

*14 Dec 2026. Target: J. Fluid Mech. Manuscript:* `papers/thinfilm-paper-01/main_v2.tex`*. v2 (12 Dec) is* `00-argument_v2.md`*, kept for reference; v1 is* `00-argument.md`*. What changed since v2 is listed in section 0. Sources:* `docs/plans/structured-closure-progress.md` *(to 14 Dec),* `docs/explainers/2026-12-14-periodic-runs-and-noise-floor-explainer.md`*,* `docs/explainers/2026-12-14-full-band-os-constraint-explainer.md`*,* `docs/explainers/2026-12-11-closure-spacetime-correlations-explainer.md`*,* `docs/explainers/2026-12-12-using-the-correlations-explainer.md`*,* `docs/results/*.md`*, plan* `docs/paper-writing/01-plan.md`*. Check every number against those files before drafting.*

## 0. What changed since v2

1. **The periodic set is run and analysed.** 26 DNS boxes agree with temporal Orr–Sommerfeld (OS): wave speed within 1 % in 24/26, growth 0.92–0.975 of OS in most. The final model beats Lavalle on linear growth, crest height and wave profile, on validation and test (section 5).
2. **The claim "without the OS penalty the learned model is no better than Lavalle" is corrected.** On the 22-case split the flat-exact-only row (λ0) scores 0.174 broadband, between the final model (0.104) and Lavalle (0.230). Its linear growth is as poor as Lavalle's. New wording in section 1, item 2.
3. **q_xx was ported to the ROM and tested a posteriori. Not adopted** (item 6).
4. **The ablation is redone** on the final target and architecture, a priori and a posteriori (items 2, 4; section 2, step 6).
5. **The broadband noise floor is measured:** sd 0.006 against a training-seed sd of 0.034. Error bars come from training seeds.
6. **Model selection on the periodic validation subset** confirms the final model (item 9).
7. **Limitations are now results:** wave merging too fast at higher Re, seed sensitivity, extrapolation. They go in a Discussion subsection (section 2, step 8; section 10).
8. **The final model changed on 14 Dec: the OS penalty now covers the full band.** The penalty used to stop at ω = 2 ω_max, about half the cut-off frequency, and the old final model over-predicted growth near cut-off by up to about 2×. With the band extended to 0.95 ω_c (`mlp_lumped_s0.5_L10_ext22_osfull_seed*`), periodic growth error falls from 0.114 / 0.163 to 0.074 / 0.073 (val / test, 5 seeds) and the near-cut-off error from +75–94 % to −9 to −12 %. A priori is unchanged (0.276 vs 0.277). The old limitation 1 is now a result (section 10). **Broadband is worse on the mean** (0.128 ± 0.046 vs 0.104 ± 0.034), entirely because of one case, Re120 β90, in two seeds. The decision is **flagged for review** (section 9). Numbers below are for the full-band model unless marked "old final"; ablation rows are retrained with the full band.

## 1. Review of the story (updated 14 Dec)

### What holds

- **Lavalle as the backbone, corrected by DNS-based closures.** The oracle test supports it: the exact DNS corrections restore the wave height Lavalle loses (max h 2.10 vs DNS 2.12 vs Lavalle 1.45) (`oracle-a-posteriori.md`).
- **The OS solver and its DNS validation.** Against the comb DNS at Re 80–200 the growth agrees to a median 2–3 % and the phase speed to 1–1.5 %, and the extracted ΔM_x, ΔT_w to 1–3 % (`orr-sommerfeld.md`, gate GB). **New:** the periodic DNS adds a temporal check across 26 points: speed within 1 % of OS in 24/26, growth 0.92–0.975 of OS in most (section 5).
- **DNS validation against Liu & Gollub, Denner et al. and a mesh study.**
  - Liu & Gollub at 1.5 and 3 Hz: crests match to 0.005.
  - Denner C3: matches Denner's DNS.
  - Mesh: L14 within 0.06 % of the Richardson value for flux-normalised celerity, crest L14 vs L15 0.1 %.
  - Open issue: our waves are systematically 3–7 % slow (Liu & Gollub, Denner C3). The ~2 % inlet flux deficit explains ~1 %; the rest is not resolution. C6 is worse than Dhopeshwar's run (crest u_s 12 % low). The periodic boxes have no inlet and their speed matches OS to 1 %, which points the remaining gap at the open-domain inlet rather than the solver.
- **ΔT_w and ΔM_x are strongly anticorrelated and must be modelled together.** R(0, 0) = −0.98 on the bursts and −0.90 on the dense runs, at every lag. ΔT_w alone crashes the oracle ROM within 8 time units.
- **The safeguard follows from crashes caused by film drainage.** Every crash starts with a trough draining to a near-dry spot outside the training range. `_sg2` fixes the clamp-corner drain-out of `_sg`; with `_sg2`, 70 of 70 lumped broadband runs, 84 of 84 ablation runs and 468 of 468 periodic runs finish.
- **The broadband PDFs are reproduced.** Lumped + full-band OS + `_sg2`, 22-case split: 0.128 ± 0.046 (5 seeds; 0.076–0.178) against Lavalle 0.230. On six of the seven held-out cases it is equal to the old final model (0.093 vs 0.094). Re120 β90 is worse in seeds 3–4 (0.711, 0.536). Old final: 0.104 ± 0.034; with the flux-matched inlet 0.105 ± 0.031 vs 0.220. The inlet-noise floor is sd 0.006 (5 realisations, old final seed 0); paired by noise seed, Lavalle minus old final is 0.163 ± 0.010 and never below 0.149.

### What needs correcting

1. **The constraints come in order, and they are nested.** Flat-film exactness comes first. The OS penalty linearises the corrected model about the Nusselt film, which only makes sense if the Nusselt film is a steady state of that model. Without the flat-film subtraction, unconstrained MLPs had S(1, 1, 0, 0) ≠ 0 and spurious uniform equilibria at h ≈ 2–3 (`structured-closure.md` A.1). Flat-film exactness is a prerequisite for the OS constraint, so the ablation cell "OS without flat exactness" is an argument, not a run.

2. **The OS penalty is what makes the closed loop work, but "no better than Lavalle without it" is too strong.** The evidence now:

   | Without the OS penalty (flat-exact only) | Old band (old final) | Full band (final) | Lavalle | Source |
   | --- | --- | --- | --- | --- |
   | Broadband 0.232 (5 seeds, earlier split) | 0.121 | | 0.230 | paper runs A, 12 Dec §4.8 |
   | Broadband 0.174 (3 seeds, 0.106–0.245, 22-case split) | 0.104 ± 0.034 | 0.128 ± 0.046 | 0.230 | ablation22, 13–14 Dec |
   | Periodic growth error 0.32 / 0.44 (val / test) | 0.11 / 0.16 | 0.074 / 0.073 | 0.37 / 0.38 | A8, full-band explainer |
   | A priori: held-out NRMSE 0.308 | 0.277 | 0.276 | | ablation22, `metrics.json` |

   Wording: *without the OS penalty the learned closure keeps about half of its broadband gain over Lavalle (0.174 vs 0.128 and 0.230), and its linear growth is no better than Lavalle's.* With the old final it was "less than half" (0.104). The OS penalty fixes the linear dynamics, and the closed-loop gain follows. How far the band extends trades linear accuracy near cut-off against broadband robustness (section 10, item 1).

3. **Which DNS were used for what.**

   | DNS set | What it is | Used for |
   | --- | --- | --- |
   | Broadband parameter space (`param_space`) | 36 open-domain runs from inlet noise, L = 800, t = 0–2000, 2D snapshots | **Training** (22 development cases; lumped target from (t, t − dt) snapshot pairs) and the **held-out test** (7 cases) |
   | Periodic boxes | 26 boxes, one or two wavelengths, from h = 1 + A cos kx; 11 validation, 15 test | **Validation** (model selection) and **test**: linear growth vs OS, saturated wave, merging |
   | Dense restarts | 4 restarts from broadband states, profiles every 0.01 for ~10 time units | Short a posteriori restarts; space-time correlation study. Not training |
   | Bursts | 470 one-time-unit restarts from dumps of 14 training cases | Window-target study (no gain) and correlation study |
   | Monochromatic oracle | Re120 Ca0.01 β45, 10 Hz, restart at t = 1800 | Exact-closure oracle test; a posteriori test (deterministic) |
   | Comb-forced DNS | 5 cases at β 45°, Re 20–200 | Validation of the OS solver and the linear closure targets |
   | Liu & Gollub, Denner C3/C6 | Monochromatic, vs experiment | DNS validation |
   | Mesh study L13/14/15 | Oracle case, t 650–750 | DNS validation |

4. **The a priori claims, with the final target.** A small unconstrained network fits ΔM_x and ΔT_w separately well (held-out NRMSE 0.10–0.13), their sum less well (0.24–0.29; 0.56–0.67 at β 6.4°), and fails in the ROM in identifiable ways (`ml_sum_hhx`: linear growth 20–28 % off, twice OS at Re 120–200; shifted base state and spurious equilibria; net power of the wrong sign). The final model is a 2 × 64 tanh network on (h, q, h_x, q_x, h_xx; Re, Ca, β), lumped target, OS penalty over the full band, held-out NRMSE 0.276 ± 0.007 (5 seeds; old band 0.277 ± 0.005).

5. **The space-time correlations support a local, memoryless closure. Wider inputs gain a priori and lose in the closed loop.**
   - Correlations (11 Dec §9): patterns travel with the waves (ridge correlation 0.94–1.00 over 0.5 time units); terms follow the slope, not the height (corr with h_x ±0.6–0.7, with h ≈ 0); the local state explains R² 0.96–1.00 of ΔM_x, ΔT_w and 0.83–0.995 of S; history up to two time units adds ≤ +0.001.
   - Neighbourhood plus q_xx ("both"), retrained with the full band (3 seeds): a priori best of all rows (0.233 vs 0.278 for the final model's seeds 0–2); broadband worse (0.156 ± 0.038 vs 0.096 ± 0.020 over the same seeds 0–2); periodic growth slightly better on validation (0.064 ± 0.025 vs 0.074 ± 0.024) and worse on test (0.159 ± 0.083 vs 0.073 ± 0.029); profile e_h worse on validation (0.132 vs 0.085). With the old band it was the same picture (a priori 0.231, broadband 0.152, periodic 0.072 / 0.137). Earlier runs: Re200 β6.4 error doubled, crest overshoot in the Re120 dense restarts. **Not adopted.**
   - This is the second case where a priori and a posteriori rankings disagree (the first is the unconstrained sum model).

6. **q_xx is now tested in the closed loop and not adopted.** Ported to the ROM (same zero-sum Gaussian derivative as h_xx; C++ vs torch 6–7e-9). With the full band, a priori NRMSE is 0.282 (unchanged). A posteriori: broadband 0.151 ± 0.053 (vs 0.096 for the final model's seeds 0–2); periodic growth 0.083 ± 0.040 / 0.103 ± 0.023 (val / test), against 0.074 / 0.073. With the old band the result was the same (0.161; 0.099 / 0.195). Under the stopping rule (P4) it is a one-line negative result in the ablation.

7. **"Better on the oracle case" holds for amplitude and shape; the long-time pointwise error is mostly phase** (see the 14 Dec evening decisions, item 6). Full-band oracle runs (raw closure, no `_sg2`; seeds 0–3): h error relative to the wave amplitude 0.10 vs Lavalle 0.54 at t = 5, 0.44 vs 0.59 at t = 20, 0.68 vs 1.07 at t = 100 (old final, seeds 0–2: 0.10 / 0.43 / 0.66). Seed 4 crashes at t ≈ 13 (crest overshoot to 3.1, then q non-finite); `_sg2` is off in the oracle. Earlier three-seed runs on the old split gave 0.11 / 0.40 / 1.09. Crest height and shape are clearly better (max h 2.1–2.2 vs DNS 2.1 vs Lavalle 1.45). The long-time pointwise error is phase drift (learned waves 3–6 % slow on the oracle). Note the periodic boxes show wave speed within 1–3 % of DNS for every closure, so the oracle's phase drift is specific to the forced open-domain wave train; the phase/shape split is still to compute.

8. **Three things the outline missed (still true):** the exact-correction oracle test; the lumped target; the cost (learned ROM about 2× Lavalle with `fast_mlp`, DNS/ROM CPU ratio median 150 vs 322; about 10× before the speed-up, median 31).

9. **Selection on the test set is partly fixed.** The periodic validation subset now exists and was used: it does not prefer another configuration by more than the seed spread ("both" leads on growth by about one seed sd and loses broadband), so the final model stands. The full-band decision was made after looking at the periodic test and comb results as well. The validation subset alone supports it (growth 0.074 vs 0.114, better in 4 of 5 seed pairs), so say that it was chosen on validation and confirmed on test. What remains: the training split (22 cases) and the target (lumped vs ΔC) were chosen on broadband results before the validation set existed. State this in the methods; the periodic test subset is untouched by any choice.

## 2. Corrected story

**Working title (kept):** A machine-learning augmented reduced model for thin liquid films down an inclined plane

**Objective.** A reduced-order solver for falling films that is stable because it rests on a stable theoretical model (the Lavalle et al. two-equation model: conservative, hyperbolic), and accurate across the parametric regime because a DNS-trained correction removes the error of its analytical momentum closure.

**Central claim (revised 14 Dec, full band).** A local neural correction to the momentum closure of the Lavalle model, trained on the DNS residual of its momentum equation, gives a reduced-order solver that stays stable and reproduces held-out DNS more closely than Lavalle. In periodic boxes it is about five times closer on linear growth (error 0.073 vs 0.38 on test), including near the cut-off wavenumber, and about two to four times closer on crest height (0.03 vs 0.13) and wave profile (0.09 vs 0.17). On broadband wave statistics in open domains it is about two times closer (PDF distance 0.128 ± 0.046 vs 0.230). This holds across Re 20–200 and β 6.4–90°. It needs three things: the correction is exact for the flat film, its linear growth is constrained to Orr–Sommerfeld over the whole unstable band, and it is kept inside its training distribution at run time. Without the OS constraint the learned model keeps about half of the broadband gain, and its linear growth is no better than Lavalle's. The model is least reliable for the slow merging of waves at higher Re, and it is sensitive to the training seed. *(If the review in section 9 reverts to the old band: broadband 0.104 ± 0.034, periodic growth 0.16 on test, near-cut-off growth over-predicted up to 2×.)*

**The story in eight steps.**

1. **Backbone and limit.** The Lavalle model is stable and conservative but loses wave amplitude at moderate Re. Depth integration without the long-wave assumption gives an exact momentum equation with four closure terms (Appendix A). Extracted from DNS, they close the budget, and imposed in the ROM they restore the waves (oracle). The closure is the limit, not the structure.

2. **Trustworthy data.** Basilisk two-phase DNS, validated against Liu & Gollub (1994), Denner et al. (2018), a three-level mesh study, and temporal OS in 26 periodic boxes. A parameter space of 36 broadband runs (Re 10–200, Ca 0.001–0.1, β 6.4–90°), split into development, extra and held-out cases; a periodic set split into validation and test.

3. **What the data say about the closure.** ΔM_x and ΔT_w cancel (−0.98); ΔD_x is negligible; ΔP_x is hard to extract (amplifies short-wave noise by 1/We); all terms move with the waves, follow the slope, and are fixed by the local state; the history adds nothing. So the closure should be local, instantaneous, and target the combined residual.

4. **The target: the lumped residual** S = RHS_Lavalle(h, q) − ∂ₜq (section 3).

5. **Physical constraints, in order:** flat-film exactness by construction; an OS penalty on the linearisation of the corrected model over the whole unstable band (ω from 0.05 to 0.95 ω_c, 30 points per case; the forced band ω ≤ 2 ω_max is the ablation), using an OS solver validated against comb-forced DNS (Appendix B); a run-time safeguard that fades the correction outside the training distribution. Each tied to the failure it prevents (failure-mode table).

6. **A priori, with the redone ablation** (3 seeds per row, seeds 0–2; held-out NRMSE with the old and the full OS band; median linear-growth error vs OS on the old band):

   | Row | NRMSE, old band | NRMSE, full band | Linear error (old band) |
   | --- | --- | --- | --- |
   | **Final** (2 × 64, all local inputs, flat + OS) | 0.275 | 0.278 | 0.07 |
   | Inputs (h, h_x) | 0.405 | 0.417 | 0.24 |
   | No h_xx | 0.323 | 0.319 | 0.20 |
   | + q_xx | 0.283 | 0.282 | 0.04 |
   | + q_xx + neighbourhood ("both") | 0.231 | 0.233 | 0.03 |
   | 1 × 16 / 2 × 32 / 3 × 128 | 0.351 / 0.286 / 0.274 | 0.341 / 0.281 / 0.276 | 0.07 / 0.06 / 0.06 |
   | No constraints / flat-exact only | 0.406 / 0.308 | (no OS penalty) | 0.47 / 0.37 |

   Reading: h_xx and the constraints matter; capacity beyond 2 × 64 buys nothing; the OS penalty is what fixes the linear growth. The band changes no row by more than 0.012 and leaves the ranking unchanged. Linear errors are measured on each model's own band, so full-band values cannot be compared with these; the full-band effect on linear growth is shown a posteriori (periodic, near cut-off). Rows on separate targets (ΔM_x, ΔT_w, ΔC) have their own NRMSE scale and are reported separately.

7. **A posteriori, in order of increasing difficulty:**
   - **linear:** comb growth vs OS, median over modes 0.11–0.12 at Re120 and 0.15–0.16 at Re200 (max 0.22–0.31) against Lavalle's 0.27 / 0.36 (max 0.41 / 0.53). The old band had a better median (0.06–0.09) but a worse maximum (0.31–0.38). Periodic linear growth below, including near cut-off: −9 % at Re120 and −12 % at Re200 β6.4, against +75 % and +94 % with the old band;
   - **periodic travelling waves** (section 5): growth error 0.074 / 0.073 (val / test) vs Lavalle 0.37 / 0.38; crest height 0.047 / 0.032 vs 0.17 / 0.13; crest-aligned profile 0.085 / 0.087 vs 0.19 / 0.17; speed within 1–2 % for every closure; two-wave boxes for merging;
   - **the monochromatic oracle:** amplitude, shape, short-time pointwise error, with a phase/shape split;
   - **dense restarts;**
   - **broadband held-out statistics:** 0.128 ± 0.046 (5 seeds) vs Lavalle 0.230; noise floor sd 0.006. Six of the seven cases are as good as with the old band. Re120 β90 is seed-sensitive (0.14–0.17 in seeds 0–2, 0.54–0.71 in seeds 3–4).

   A posteriori ablation (broadband / periodic growth val, test; all rows with the full band unless marked):

   | Row | Broadband | Periodic growth |
   | --- | --- | --- |
   | **Final** (5 seeds) | 0.128 ± 0.046 (0.076–0.178); seeds 0–2: 0.096 ± 0.020 | 0.074 ± 0.024 / 0.073 ± 0.029 |
   | Old band (old final, 5 seeds) | 0.104 ± 0.034 (0.062–0.148) | 0.114 ± 0.036 / 0.163 ± 0.040 |
   | ΔC target | 0.126 ± 0.029 | not run (old band 0.131 ± 0.017 / 0.171 ± 0.084) |
   | + q_xx | 0.151 ± 0.053 | 0.083 ± 0.040 / 0.103 ± 0.023 |
   | "both" | 0.156 ± 0.038 | 0.064 ± 0.025 / 0.159 ± 0.083 |
   | Flat-exact only (λ0) | 0.174 (0.106–0.245) | 0.323 ± 0.131 / 0.437 ± 0.204 |
   | Lavalle | 0.230 | 0.37 / 0.38 |

   Reading:
   - Over the same seeds 0–2, the final model beats every full-band ablation row on broadband.
   - On periodic test growth it beats every row that was run.
   - λ0 and Lavalle separate clearly from the final model.
   - The old band is better on the broadband mean but within one seed sd (paired +0.024 ± 0.028). It is clearly worse on periodic growth.

8. **Discussion:**
   - a priori and a posteriori rankings disagree twice (the unconstrained sum model; the wider inputs), which is why closed-loop tests decide;
   - the remaining error sits on the fronts and ripples and travels with the waves;
   - uncertainty is dominated by the training seed, not by inlet noise (broadband sd 0.046, old final 0.034, vs 0.006);
   - the OS band is a trade-off: the full band fixes linear growth near cut-off and improves the periodic waves, while the broadband mean is slightly worse and more seed-sensitive;
   - phase drift on the oracle vs correct speeds in the periodic boxes;
   - **Limitations** (subsection; section 10): merging at higher Re, seed sensitivity (now including Re120 β90 broadband), extrapolation, reliance on the safeguard, cost, scope (2D, passive gas, Re ≤ 200). The near-cut-off growth is now a result (the OS band).

## 3. Where the lumped model fits

Unchanged from v2. The lumped residual is the target of the final closure and sits between "what the data say" (step 3) and "the constraints" (step 5):

1. The four extracted terms are the physics (oracle, correlations) and stay as diagnostics.
2. Modelling them separately is fragile: ΔM_x and ΔT_w cancel, so their errors must cancel too; ΔP_x is dominated by extraction noise in about half the cases; ΔD_x is negligible.
3. The ROM needs one number per cell. S = RHS_Lavalle(h, q) − ∂ₜq is that number, from DNS h and q without extracting any term; it correlates with the four-term sum at 0.92–0.99 in 18 of 22 cases and is 10–40 % smaller in rms.
4. Against the four-term (ΔC) closure with the same constraints: broadband 0.124 vs 0.104 (22-case split, 3 seeds); earlier, ΔC failed seed 3 (Re40 0.80, Re200 1.14) and was poor at Re200 β6.4 in every seed (0.26–0.32 vs 0.14); lumped is better on the dense restarts; periodic growth comparable (0.131 vs 0.114 on validation). **Lumped is chosen for robustness**, with ΔC as the ablation.
5. Its one-step ∂ₜq carries noise; averaging the target over time windows removes little of the model error, which is systematic and travels with the waves. One sentence or a short appendix.

## 4. Proposed JFM structure

| § | Section | Content | State in `main_v2.tex` |
| --- | --- | --- | --- |
| 1 | Introduction | kept; revise contributions; grouping by method | keep |
| 2 | Formulation | Lavalle model; exact depth-integrated equation; closure terms; lumped residual | partly; rewrite |
| 3 | DNS | method; validation (Liu & Gollub, Denner, mesh, periodic vs OS); parameter space; periodic set; data roles (item 3 table) | methods exist; validation placeholder |
| 4 | Structure of the closure | budget; oracle; cancellation; space-time correlations | new (oracle exists) |
| 5 | The constrained learned closure | target, inputs, architecture; flat exactness; OS penalty and band; safeguard; failure-mode table; training protocol, seeds, selection protocol | rewrite |
| 6 | A priori results | held-out NRMSE; redone ablation | replace |
| 7 | A posteriori results | linear; periodic (growth, saturated wave, merging); oracle; dense; broadband with noise floor; ablations | rewrite |
| 8 | Discussion | a priori vs a posteriori; remaining error; uncertainty sources; phase; cost; **8.x Limitations** | new |
| 9 | Conclusions | | rewrite |
| App. A | Depth-integrated momentum equation | kept | keep |
| App. B | Orr–Sommerfeld constraint and solver validation | kept; add OS–DNS (comb and periodic) | keep |
| App. C | Safeguard details; window-target study | short | new |

## 5. Periodic DNS: what was run and what it shows

**Set (26 boxes; 11 validation, 15 test).**

| Group | Points | k/k_c | Split |
| --- | --- | --- | --- |
| P1 wavenumber sweeps | Re20 Ca0.01 β45, Re120 Ca0.01 β45, Re200 Ca0.01 β6.4 | 0.15, 0.3, 0.5, 0.75 | Re120 validation; Re20, Re200 test |
| P2 most-unstable k | Re40 Ca0.04 β45, Re80 Ca0.005 β6.4, Re80 Ca0.01 β90, Re120 Ca0.02 β90, Re80 β45 at Ca 0.005 / 0.02 / 0.04 | k_max | validation |
| P3 shallow incline | Denner fluid C: Re45 Ca0.025 β20, Re77 Ca0.036 β20 | k_max | test |
| P4 extrapolation | Re250 Ca0.01 β45; Re40 Ca0.002 β45 | k_max | test |
| P5 two wavelengths | the three P1 points, box = 2λ | 0.5 | test |

**DNS vs OS.** All 26 finished (no NaN, mass drift ≤ 3.3e-4). Speed 0.99–1.01 of OS in 24/26; growth 0.92–0.975 of OS in 20/26. Low ratios at k/k_c 0.15 and 0.75 (0.88–0.91) are partly windowing (slow growth, long fit window). Two outliers diagnosed: Re40 Ca0.002 is a fit artefact (clean window t 20–35 gives 0.948); Re20 two-wave with an odd block count (AR 7) was defective (odd modes seeded at 1e-7, forced mode 30 % slow), rerun at AR 8 gives 0.972 and replaces it.

**Saturated waves.** No box ends linear; the k/k_c 0.75 boxes are nearest sinusoidal. One clean solitary wave (Re20 k/k_c 0.15: one hump on a flat substrate at h ≈ 0.67); Re120 k/k_c 0.15 solitary-like but unsteady; Re200 β6.4 k/k_c 0.15 not solitary.

**ROM vs DNS** (same box, initial state and fitting rules; mean |relative error|, validation / test):

| Closure | Linear growth | Crest height | Profile e_h |
| --- | --- | --- | --- |
| Lavalle | 0.37 / 0.38 | 0.17 / 0.13 | 0.19 / 0.17 |
| Old final, old band (5 seeds) | 0.11 / 0.16 | 0.05 / 0.04 | 0.11 / 0.11 |
| **Final, full band (5 seeds)** | **0.074 / 0.073** | **0.047 / 0.032** | **0.085 / 0.087** |

Trough height: 0.15 / 0.10 (old 0.20 / 0.13; Lavalle 0.33 / 0.24). Wave speed 1–2 % for every closure: speed does not discriminate closures; growth and shape do. Seed-paired, the full band has lower growth error in 4 of 5 seeds on validation and 5 of 5 on test.

**Near cut-off** (k/k_c 0.75; growth rate, mean over 5 seeds): Re120 DNS 0.0137, old 0.0240, full 0.0125; Re200 β6.4 DNS 0.0078, old 0.0151, full 0.0068; Re20 DNS 0.0280, old 0.0334, full 0.0303.

**Two-wave boxes (merging).** In the DNS, grid noise seeds the box mode at ~1e-5; the ROM is seeded at the same level (`init_sub_amp` 1e-5). Merge times (box mode 0.3–0.5):

| Box | DNS | Lavalle | Old final | Final (full band) |
| --- | --- | --- | --- | --- |
| Re20 β45 | t ≈ 400–500 | ≈ 500 | 400–550 (matches) | |
| Re120 β45 | never (box mode levels off at 0.04) | ≈ 300–400 | ≈ 200–300 | ≈ 200–300 |
| Re200 β6.4 | ≈ 700 | not by 700 | ≈ 300 | ≈ 400 |

**Caveat.** Periodic waves are not open-domain dynamics; they complement the broadband test. If later used as training data they can no longer serve as validation.

## 6. Contributions (for the end of the introduction)

1. A stable ML-augmented reduced-order solver for falling films: the Lavalle model with a local, DNS-trained correction to its momentum closure, keeping the backbone's conservation form and flux.
2. The closure target, from an exact depth-integrated momentum equation without the long-wave assumption, and the evidence for its form: the exact-correction oracle; the cancellation of momentum flux and wall shear corrections; space-time analysis showing that the closure is set by the local wave shape, with no memory.
3. Physical constraints for the learned correction: flat-film exactness, an Orr–Sommerfeld penalty from a DNS-validated OS solver, and a run-time safeguard. Without the OS penalty the learned model keeps less than half of its closed-loop gain and its linear growth is no better than Lavalle's.
4. A posteriori evaluation on held-out DNS across Re 20–200 and β 6.4–90°: linear growth, periodic travelling waves (growth, saturated shape, merging) with a validation/test split, a monochromatic oracle, and broadband statistics over 1000 time units, with seed spread and noise floor. It includes two documented cases where a priori gains do not carry over to the closed loop, and identifies where the learned model still fails.

## 7. Figures (updated)

| \# | Figure | Point | Status |
| --- | --- | --- | --- |
| 1 | Schematic and workflow | the method | schematic exists; workflow panel to make |
| 2 | Parameter space and data roles | coverage, split | `param_space.png` exists; add periodic points |
| 3 | DNS validation: Liu & Gollub, Denner C3/C6, mesh, periodic growth/speed vs OS | DNS trustworthy | panels exist; periodic panel from `periodic_os_table.txt` to make |
| 4 | OS solver vs comb DNS | OS solver trustworthy | exists; refresh |
| 5 | Oracle: Lavalle vs exact corrections | closure is the limit | done |
| 6 | Space-time correlations | local, memoryless closure | `docs/meetings/2026-12-11/xt_fig1/4/5` |
| 7 | Failure modes without constraints | why each constraint | to make |
| 8 | Linear growth vs OS: Lavalle, no OS, OS (comb and periodic) | OS penalty works | `comb_growth_mlp.png`; add periodic growth vs k/k_c |
| 9 | A priori ablation | a priori picture | data exist (ablation22); to make |
| 10 | Periodic travelling waves: crest-aligned h, q profiles; growth, h_max across k and parameters | controlled nonlinear validation | `a8_profiles.png` draft (`periodic_compare.py --fig`) |
| 11 | Oracle with phase/shape split | amplitude right, phase drifts | split metric to compute |
| 12 | Broadband: snapshots and x–t diagrams | what the film looks like | refresh with final model |
| 13 | Broadband metrics per case: seeds, noise floor, ablations | headline and ablations | data complete (`broadband_table.py`, ± noise rows) |
| 14 | Remaining error: crest-conditioned error on fronts and ripples | what is left | to make |
| 15 | **OS band: growth vs k/k_c, old and full band, with both bands marked (result); box-mode history in two-wave boxes (limitation)** | band matters; where it still fails | data exist; to make |
| 16 | Cost | ROM value | **made** (14 Dec): `scripts/structured-closure/cost_fig.py` → `structured_closure/figures/cost.png`. (a) CPU hours per case: DNS 336–1225, Lavalle 1.4–1.6, learned double 15–17, learned `fast_mlp` 3.1–3.3; (b) broadband PDF distance vs CPU hours, median DNS/ROM 322 / 31 / 150. DNS timing missing for Re120 β45 |

## 8. Still to do

Done since v2: periodic DNS and ROM (A4–A8); broadband noise floor (D); redone ablation incl. q_xx port (C1–C4); model check on the validation subset (P6).

1. **Phase/shape split** of the oracle and dense-restart errors (analysis only).
2. ~~Near-cut-off check~~ **Done (14 Dec):** the full band fixes it; the full-band model is the final model (under review, section 9). Optional: an OS weight concentrated near ω_max or a larger λ_lin, to recover the old comb median and broadband robustness. Not run: full-band ΔC on the periodic set.
3. **Merging analysis:** box-mode growth rate on the saturated wave, DNS vs ROM, for the three two-wave boxes; a sentence on why OS cannot constrain it.
4. **Figures 3, 8, 9, 10, 15** from existing data.
5. ~~**ROM speed-up** (float32 or batched MLP), or state the cost as a limitation.~~ Done 14 Dec: `fast_mlp`, about 2× Lavalle.
6. **Re ≤ 200 justification:** literature, with verified citations.
7. **DNS wave-speed offset (3–7 % slow in open domains):** state it, give the inlet-flux part (~1 %), and note that the periodic boxes match OS speed to 1 %.
8. **Denner C6:** a second forcing amplitude, or report as is.
9. **ΔP_x in-situ extraction fix:** only if ΔP_x is discussed beyond "inside the lumped target".

## 9. Decisions

**12 Dec** (from v2; replies there): final model lumped + OS + `_sg2` on the 22-case split; periodic runs approved; extra inputs kept only if they improve a posteriori; flux-matched inlet on the back burner (one sentence in the DNS methods); a priori ablation redone on the final target and architecture.

**13–14 Dec:**
1. Neighbourhood inputs and q_xx: tested a posteriori, **not adopted**; ablation rows only.
2. Final model **confirmed** on the periodic validation subset (P6): "both" leads on growth by about one seed sd, loses broadband; not a clear preference.
3. Error bars: **training-seed spread** (5-seed mean ± sd); noise floor stated in one sentence.
4. The AR 7 Re20 two-wave DNS is **replaced** by the AR 8 rerun.
5. Two-wave ROM runs are **seeded** (`init_sub_amp` 1e-5) to match the DNS noise level.
6. Limitations go in a **subsection of the Discussion** (for now).
7. Figures stay out of git; scripts rebuild them.

**14 Dec (afternoon):** the **final model is the full-band OS model** `mlp_lumped_s0.5_L10_ext22_osfull_seed*` (`_sg2` at run time). It was chosen on the periodic (validation and test), comb and oracle evidence. The old final `mlp_lumped_s0.5_L10_ext22_seed*` becomes the "old band" ablation row. The proviso: revisit if broadband comes back clearly worse than 0.104.

**14 Dec (20:00), review flagged.** Broadband came back at 0.128 ± 0.046 (5 seeds), against 0.104 ± 0.034. The paired difference is +0.024 ± 0.028, less than one seed sd. It comes entirely from Re120 β90 in seeds 3–4; on the other six cases the two models are equal (0.093 vs 0.094). The full band is still clearly better on periodic growth and near cut-off. To decide: (1) keep the full band and report the trade-off; (2) revert to the old band and report the full band as an ablation; or (3) try a middle ground (OS weight near ω_max, larger λ_lin), which needs new training. Numbers in this document follow the full band until decided.

**14 Dec (evening), decided:**
1. **Full band is the final model.** ROM broadband inlet noise checked: 28 Hz cutoff, the same as the DNS, in all 7 cases (dimensionless cutoffs agree). The review flag is closed; report the broadband trade-off (section 10, items 1 and 3).
2. **One model, chosen by a stated rule.** The best seed on the periodic validation subset, reported with the 5-seed mean ± sd alongside. For the full band that is **seed 0** (validation growth 0.044, test 0.039, broadband 0.115). State the rule in the methods. Seed 2 has the best broadband (0.076) but is not chosen, because that would be selecting on test.
3. **Merging** is a limitation (section 10, item 2).
4. **ROM speed-up** done (`fast_mlp`, single precision and blocked network evaluation; speed-up explainer). Broadband seed 0 unchanged (case mean 0.115 in both; per case within 0.001, noise floor 0.009). New cost: 0.76–0.83 h per broadband case on 4 cores vs 3.76–4.26 h in double and 0.36–0.39 h for Lavalle; DNS/ROM CPU ratio median 150 (Lavalle 322, double 31). Installed as the default binary (14 Dec, late).
5. **Denner C6** reported as is, or left out. **ΔP_x**: one sentence that it cannot be extracted reliably. **DNS validation** kept brief.
6. **Oracle reported as shape plus phase** (full-band explainer §6b). The aligned shape error of the learned models (0.16–0.29 to t = 50, 0.27–0.40 at t = 100) is close to that of the exact DNS corrections (0.15–0.20, 0.38), and the Level 14 / Level 15 meshes differ in shape by 0.19–0.24 on the same metric. Pointwise, the two meshes differ by 0.85–0.92, mostly phase, so the long-time pointwise error is not a headline.

## 10. Limitations (Discussion subsection)

Write each as a result: what fails, by how much, the likely cause, and what would fix it. One figure (Fig. 15) for the first two.

1. **Now a result: the OS band (was "linear growth near cut-off is over-predicted").** With the penalty over the forced band only (ω ≤ 2 ω_max ≈ 0.45–0.57 ω_c; k ≲ 0.5 at Re120, where k_c ≈ 0.93), the old final model grew 1.7–1.9× faster than the DNS at k/k_c ≈ 0.75 (Re120 k0.701: 0.024 vs 0.014; Re200 k0.745: 0.015 vs 0.008). The broadband data carry little energy there, so nothing else constrained it. Extending the band to 0.95 ω_c brings these to 0.0125 and 0.0068 (−9 %, −12 %) and lowers the periodic growth error overall (0.074 / 0.073 vs 0.114 / 0.163). What remains as a limitation is the trade-off: the comb median error at Re 120–200 roughly doubles (0.06–0.09 → 0.11–0.16) while the maximum falls, and the broadband mean is slightly worse and more seed-sensitive (item 3). Present the band as a result in the constraints section, and give the trade-off one sentence here.

2. **Waves merge too fast at higher Re.** In two-wave boxes the final model merges the waves at Re120 (t ≈ 200–300) where the DNS never does (the box mode levels off at 0.04), and at Re200 about 400 time units early. At Re20 it matches the DNS. Lavalle is also wrong at Re120 (merges at ≈ 300–400) and too slow at Re200. *Cause:* merging is a secondary instability of the saturated wave; neither the OS penalty (linear, about the flat film) nor the training data constrain it directly. *Consequence:* in open domains, coarsening statistics (wavelength growth downstream) may be biased at Re ≳ 100. Check the broadband wavelength ratio (final seed 0: 0.77–1.19 of DNS per case) for a systematic trend before claiming more. *Fix:* not obvious; periodic two-wave states as training data would cost the validation set.

3. **Sensitivity to the training seed.** Broadband case-mean 0.076–0.178 across 5 seeds (old final 0.062–0.148), sd 0.046, about 8× the inlet-noise floor. One case dominates: Re120 β90 scores 0.14–0.17 in seeds 0–2 and 0.54–0.71 in seeds 3–4. Periodic growth sd 0.024 / 0.029 (val / test). In the oracle (no safeguard) one seed of five crashes. The seed spread sets the uncertainty of every comparison. *Fix:* report seed mean ± sd (decided); a 5-member ensemble average of S at run time is a possible improvement (5× cost).

4. **Extrapolation.** Outside the training range the model is less reliable. Re250 has a growth error of 0.14 averaged over seeds (0.01–0.34), against a test mean of 0.07 (old final: 0.37 against 0.16). Its profile e_h is 0.17. β 6.4° gives the weakest held-out cases for the old final (Re200 β6.4 broadband 0.08–0.20 across seeds; full band 0.07–0.14). At Re80 Ca0.04 the back of the wave has the wrong shape. The β 20° periodic boxes (outside the training inclinations): Re45 sits below the test mean (growth 0.04, profile 0.05), while Re77 is above it (growth 0.17, profile 0.13, against means 0.07 and 0.09). State the trained envelope (Re 10–200, Ca 0.001–0.1, β 6.4–90°) and that use outside it needs new data.

5. **Reliance on the run-time safeguard.** Without `_sg2` the ROM crashes when a trough drains to a near-dry state outside the training range. With it every run finishes (70/70 broadband, 84/84 ablation, 468/468 periodic; full band 35/35 broadband, 130/130 periodic, 63/63 ablation broadband), but the correction is faded in those states, so they are effectively Lavalle there. The oracle runs without `_sg2`. There the full-band seed 4 crashes through a crest overshoot (max h 3.1 at t ≈ 10), not a drain, so the safeguard covers more than one failure mode. State the fraction of cell-time the fade is active, if cheap to measure.

6. **Cost.** With single-precision blocked evaluation of the network (`fast_mlp`) the learned ROM costs about 2× Lavalle (0.76–0.83 h vs 0.36–0.39 h per broadband case on 4 cores; DNS/ROM CPU-time ratio median 150 vs 322). In double precision it was about 10× (median 31); the broadband statistics are unchanged by the switch (case mean 0.115 in both). The remaining overhead is the network itself (about 57 % of run time) and the Gaussian derivative filters (about 14 %). Results in the paper were computed in double precision; the cost figure uses `fast_mlp`.

7. **Scope.** 2D, passive gas, Re ≤ 200 (justification to add), DNS waves 3–7 % slow against experiments in open domains (inlet flux explains ~1 %; periodic boxes match OS speed to 1 %), ΔP_x extraction limited at low We. Model selection: the split and the target were chosen on broadband results before the periodic validation set existed (section 1, item 9).

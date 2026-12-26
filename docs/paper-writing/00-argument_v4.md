# Paper 1: argument, v4 (final)

*14 Dec 2026 (late). Target: J. Fluid Mech. Manuscript:* `papers/thinfilm-paper-01/main_v2.tex`*. This is the final argument: every model and reporting decision is made. v3 (14 Dec, during the full-band review) is* `00-argument_v3.md`*, kept for reference; what changed since v3 is listed in section 0. Sources:* `docs/plans/structured-closure-progress.md` *(to 14 Dec, late),* `docs/explainers/2026-12-14-full-band-os-constraint-explainer.md` *(§6, §6a, §6b, §7, §9),* `docs/explainers/2026-12-14-rom-speedup-explainer.md`*,* `docs/explainers/2026-12-14-periodic-runs-and-noise-floor-explainer.md`*,* `docs/explainers/2026-12-11-closure-spacetime-correlations-explainer.md`*,* `docs/explainers/2026-12-12-using-the-correlations-explainer.md`*,* `docs/results/*.md`*, plan* `docs/paper-writing/01-plan.md`*. Seed 0 periodic numbers are from* `rom/periodic/compare.csv`*. Check every number against those files before drafting.*

## 0. What changed since v3

1. **The final model is settled:** lumped target, full-band OS penalty, `_sg2` at run time, 22-case split (`mlp_lumped_s0.5_L10_ext22_osfull_seed*`). The review flag of 14 Dec (20:00) is closed. The old band is an ablation row.
2. **One reported model, chosen by a stated rule:** the best seed on the periodic validation subset (seed 0). Headline numbers are now seed 0, with the 5-seed mean ± sd alongside. The central claim is rewritten accordingly (section 2).
3. **The oracle is reported as shape plus phase.** Per-wavelength alignment and the Level 14 / Level 15 mesh difference are computed. The long-time pointwise error is no longer a headline (section 1, item 7; section 6).
4. **Re120 β90 seed failures are diagnosed.** Seeds 3 and 4 fail in opposite ways, and neither the a priori metrics nor the periodic validation box flags them. This goes into limitation 3 (section 10).
5. **Safeguard activity is measured** (limitation 5): 0.1–0.2 % of cell-time for seeds 0–2, 24 % for seed 4 at Re120 β90.
6. **The ROM speed-up is done** (`fast_mlp`). The learned ROM costs about 2× Lavalle instead of 10×. The cost figure is made, and limitation 6 is rewritten.
7. **Inlet noise checked:** the ROM broadband runs use the DNS's 28 Hz cutoff (methods sentence).
8. **Reporting decisions:** merging is a limitation; Denner C6 is reported as is or left out; ΔP_x gets one sentence (it cannot be extracted reliably); DNS validation is kept brief.
9. **Corrections to v3:** contribution 3 said "less than half of its closed-loop gain"; with the final model it is "about half" (consistent with item 2). Item 7 said the phase/shape split was still to compute. Limitation 2 said the final model merges about 400 time units early at Re200; its own table gives DNS ≈ 700 against final ≈ 400, so 300 (400 was the old band). The two mesh studies (oracle-case L13/14/15; L800 L14/L15) are listed separately. Merge times now come from `merging.py` (first A₁ ≥ 0.3); by that rule the Re200 DNS has not merged by t = 700 (A₁ 0.26), replacing "≈ 700". The to-do list and figure table are brought up to date.

## 1. The evidence, item by item

### What holds

- **Lavalle as the backbone, corrected by DNS-based closures.** The oracle test supports it: the exact DNS corrections restore the wave height Lavalle loses (max h 2.10 vs DNS 2.12 vs Lavalle 1.45) (`oracle-a-posteriori.md`).
- **The OS solver and its DNS validation.** Against the comb DNS at Re 80–200 the growth agrees to a median 2–3 % and the phase speed to 1–1.5 %, and the extracted ΔM_x, ΔT_w to 1–3 % (`orr-sommerfeld.md`, gate GB). The periodic DNS adds a temporal check across 26 points: speed within 1 % of OS in 24/26, growth 0.92–0.975 of OS in most (section 5).
- **DNS validation (kept brief in the paper).**
  - Liu & Gollub at 1.5 and 3 Hz: crests match to 0.005.
  - Denner C3: matches Denner's DNS. C6 (crest u_s 12 % low against Dhopeshwar's run): reported as is, or left out.
  - Mesh: L14 within 0.06 % of the Richardson value for flux-normalised celerity; crest L14 vs L15 0.1 %.
  - Open-domain waves are 3–7 % slow against experiment (Liu & Gollub, Denner C3). The ~2 % inlet flux deficit explains ~1 %; the rest is not resolution. The periodic boxes have no inlet and match OS speed to 1 %, which points the gap at the open-domain inlet rather than the solver.
- **ΔT_w and ΔM_x are strongly anticorrelated and must be modelled together.** R(0, 0) = −0.98 on the bursts and −0.90 on the dense runs, at every lag. ΔT_w alone crashes the oracle ROM within 8 time units.
- **The safeguard follows from crashes caused by film drainage.** Every crash starts with a trough draining to a near-dry spot outside the training range. `_sg2` fixes the clamp-corner drain-out of `_sg`. With `_sg2` every run finishes: 70/70 lumped broadband, 84/84 ablation and 468/468 periodic (old band); 35/35 broadband, 130/130 periodic and 63/63 ablation broadband (full band).
- **The broadband PDFs are reproduced.** Final model, seed 0: 0.115 against Lavalle 0.230. Over 5 seeds: 0.128 ± 0.046 (0.076–0.178). The inlet-noise floor is sd 0.006 (5 realisations, old final seed 0); paired by noise seed, Lavalle minus old final is 0.163 ± 0.010 and never below 0.149.

### What the paper states, with its evidence

1. **The constraints come in order, and they are nested.** Flat-film exactness comes first. The OS penalty linearises the corrected model about the Nusselt film, which only makes sense if the Nusselt film is a steady state of that model. Without the flat-film subtraction, unconstrained MLPs had S(1, 1, 0, 0) ≠ 0 and spurious uniform equilibria at h ≈ 2–3 (`structured-closure.md` A.1). So the ablation cell "OS without flat exactness" is an argument, not a run.

2. **The OS penalty is what makes the closed loop work.**

   | Without the OS penalty (flat-exact only, λ0) | Old band | Final (full band) | Lavalle | Source |
   | --- | --- | --- | --- | --- |
   | Broadband 0.174 (3 seeds, 0.106–0.245) | 0.104 ± 0.034 | 0.128 ± 0.046 (seed 0: 0.115) | 0.230 | ablation22, 13–14 Dec |
   | Periodic growth error 0.32 / 0.44 (val / test) | 0.11 / 0.16 | 0.074 / 0.073 (seed 0: 0.044 / 0.039) | 0.37 / 0.38 | A8, full-band explainer |
   | A priori held-out NRMSE 0.308 | 0.277 | 0.276 | | ablation22, `metrics.json` |

   Wording: *without the OS penalty the learned closure keeps about half of its broadband gain over Lavalle (0.174 against 0.128 and 0.230), and its linear growth is no better than Lavalle's.* The OS penalty fixes the linear dynamics, and the closed-loop gain follows. On an earlier split the λ0 row scored 0.232, no better than Lavalle; say that the size of the gain without OS depends on the split, the sign does not.

3. **Which DNS are used for what.**

   | DNS set | What it is | Used for |
   | --- | --- | --- |
   | Broadband parameter space (`param_space`) | 36 open-domain runs from inlet noise (28 Hz cutoff), L = 800, t = 0–2000, 2D snapshots | **Training** (22 development cases; lumped target from (t, t − dt) snapshot pairs) and the **held-out test** (7 cases) |
   | Periodic boxes | 26 boxes, one or two wavelengths, from h = 1 + A cos kx; 11 validation, 15 test | **Validation** (model and seed selection) and **test**: linear growth vs OS, saturated wave, merging |
   | Dense restarts | 4 restarts from broadband states, profiles every 0.01 for ~10 time units | Short a posteriori restarts; space-time correlation study. Not training |
   | Bursts | 470 one-time-unit restarts from dumps of 14 training cases | Window-target study (no gain) and correlation study |
   | Monochromatic oracle | Re120 Ca0.01 β45, 10 Hz, restart at t = 1800 (Level 14) | Exact-closure oracle test; deterministic a posteriori test |
   | Comb-forced DNS | 5 cases at β 45°, Re 20–200 | Validation of the OS solver and the linear closure targets |
   | Liu & Gollub, Denner C3/C6 | Monochromatic, vs experiment | DNS validation |
   | Mesh studies | L13/14/15 on the oracle case, t 650–750 (Richardson celerity); L14/L15 at L = 800, t = 550–650 (`mesh-sensitivity.md`) | DNS validation; the L14/L15 shape and phase difference is the oracle's floor |

4. **The a priori claims.** A small unconstrained network fits ΔM_x and ΔT_w separately well (held-out NRMSE 0.10–0.13), their sum less well (0.24–0.29; 0.56–0.67 at β 6.4°), and fails in the ROM in identifiable ways (`ml_sum_hhx`: linear growth 20–28 % off, twice OS at Re 120–200; shifted base state and spurious equilibria; net power of the wrong sign). The final model is a 2 × 64 tanh network on (h, q, h_x, q_x, h_xx; Re, Ca, β), lumped target, OS penalty over the full band: held-out NRMSE 0.276 ± 0.007 (5 seeds; old band 0.277 ± 0.005).

5. **The space-time correlations support a local, memoryless closure. Wider inputs gain a priori and lose in the closed loop.**
   - Correlations (11 Dec §9): patterns travel with the waves (ridge correlation 0.94–1.00 over 0.5 time units); terms follow the slope, not the height (corr with h_x ±0.6–0.7, with h ≈ 0); the local state explains R² 0.96–1.00 of ΔM_x, ΔT_w and 0.83–0.995 of S; history up to two time units adds ≤ +0.001.
   - Neighbourhood plus q_xx ("both"), full band, 3 seeds: best a priori of all rows (0.233 vs 0.278 for the final model's seeds 0–2); broadband worse (0.156 ± 0.038 vs 0.096 ± 0.020 over seeds 0–2); periodic growth slightly better on validation (0.064 vs 0.074) and worse on test (0.159 vs 0.073); profile e_h worse on validation (0.132 vs 0.085). **Not adopted.**
   - This is the second case where a priori and a posteriori rankings disagree (the first is the unconstrained sum model).

6. **q_xx is tested in the closed loop and not adopted.** Ported to the ROM (same zero-sum Gaussian derivative as h_xx; C++ vs torch 6–7e-9). A priori 0.282 (unchanged); broadband 0.151 ± 0.053; periodic growth 0.083 / 0.103 (val / test). A one-line negative result in the ablation.

7. **The oracle: shape is right, the long-time pointwise error is mostly phase.** `oracle_phase.py` aligns ROM and DNS once per wavelength (λ = 89.8, |shift| ≤ λ/2) and reports what remains as shape error (h error relative to std h_DNS; raw closure, no `_sg2`):

   | | t = 10 | t = 20 | t = 50 | t = 100 |
   | --- | --- | --- | --- | --- |
   | Lavalle, pointwise / aligned | 0.61 / 0.44 | 0.59 / 0.51 | 0.59 / 0.49 | 1.06 / 0.54 |
   | Exact DNS corrections | 0.17 / 0.16 | 0.20 / 0.20 | 0.19 / 0.15 | 0.55 / 0.38 |
   | **Final, seed 0** | 0.28 / 0.18 | 0.48 / 0.27 | 0.50 / 0.29 | 0.81 / 0.40 |
   | Final, seeds 0–3, aligned | 0.16–0.18 | 0.22–0.27 | 0.27–0.29 | 0.28–0.40 |

   - About half the long-time error is phase. The aligned shape error of the learned model matches that of the exact DNS corrections and is well below Lavalle's. The waves drift by different amounts in different parts of the domain (window shifts −6 to +8 at t = 100; one global shift only takes seed 0 from 0.81 to 0.62).
   - **The DNS's own floor:** Level 14 against Level 15 (t = 550–650) differs pointwise by 0.85–0.92, mostly phase (L14 lags; crest celerity +1.2 % at L15), and by 0.19–0.24 after alignment. Pointwise h errors beyond a few wave periods measure phase, which the DNS itself pins down only to this level.
   - Crest height matches the DNS to t = 50 (2.05–2.13 vs 2.01–2.12) and overshoots slightly by t = 100.
   - The aligned value is a lower bound on the shape error (shifting can only lower it); the exact-correction row shows the size of that floor.
   - Seed 4 crashes in the oracle at t ≈ 13 through a crest overshoot (max h 3.1), with the safeguard off. It runs all broadband cases with `_sg2`.

8. **Things the outline missed (still true):** the exact-correction oracle test; the lumped target; the cost (learned ROM about 2× Lavalle with `fast_mlp`).

9. **Selection protocol, stated in the methods.**
   - The periodic validation subset selects the configuration and the seed. It confirms the final model ("both" leads on growth by about one seed sd and loses broadband). The full band beats the old band on validation alone (growth 0.074 vs 0.114, better in 4 of 5 seed pairs); say it was chosen on validation and confirmed on test.
   - **Seed rule:** the reported model is the seed with the lowest periodic validation growth error: seed 0 (0.044; seeds 0.044–0.108). Its test growth is 0.039 and broadband 0.115 (third of five). Seed 2 has the best broadband (0.076) but is not chosen, because that would be selecting on test. Every table also gives the 5-seed mean ± sd.
   - What remains: the training split (22 cases) and the target (lumped vs ΔC) were chosen on broadband results before the validation set existed. State this; the periodic test subset is untouched by any choice.

## 2. The paper

**Working title (kept):** A machine-learning augmented reduced model for thin liquid films down an inclined plane

**Objective.** A reduced-order solver for falling films that is stable because it rests on a stable theoretical model (the Lavalle et al. two-equation model: conservative, hyperbolic), and accurate across the parametric regime because a DNS-trained correction removes the error of its analytical momentum closure.

**Central claim (final).** A local neural correction to the momentum closure of the Lavalle model, trained on the DNS residual of its momentum equation, gives a reduced-order solver that stays stable and reproduces held-out DNS more closely than Lavalle, at about twice Lavalle's cost. In periodic boxes the reported model is about ten times closer on linear growth (test error 0.039 vs 0.38; 5-seed mean 0.073), including near the cut-off wavenumber, and several times closer on crest height (0.023 vs 0.13) and wave profile (0.075 vs 0.17). On the monochromatic oracle its wave shape is as close to the DNS as that of the exact DNS corrections. On broadband wave statistics in open domains it is two times closer (PDF distance 0.115 vs 0.230; 5-seed mean 0.128 ± 0.046). This holds across Re 20–200 and β 6.4–90°. It needs three things: the correction is exact for the flat film, its linear growth is constrained to Orr–Sommerfeld over the whole unstable band, and it is kept inside its training distribution at run time. Without the OS constraint the learned model keeps about half of the broadband gain, and its linear growth is no better than Lavalle's. It is least reliable for the slow merging of waves at higher Re, and it is sensitive to the training seed at one held-out point.

**The story in eight steps.**

1. **Backbone and limit.** The Lavalle model is stable and conservative but loses wave amplitude at moderate Re. Depth integration without the long-wave assumption gives an exact momentum equation with four closure terms (Appendix A). Extracted from DNS, they close the budget, and imposed in the ROM they restore the waves (oracle). The closure is the limit, not the structure.

2. **Trustworthy data.** Basilisk two-phase DNS, validated briefly against Liu & Gollub (1994), Denner et al. (2018), a three-level mesh study, and temporal OS in 26 periodic boxes. A parameter space of 36 broadband runs (Re 10–200, Ca 0.001–0.1, β 6.4–90°), split into development, extra and held-out cases; a periodic set split into validation and test.

3. **What the data say about the closure.** ΔM_x and ΔT_w cancel (−0.98); ΔD_x is negligible; ΔP_x cannot be extracted reliably (one sentence); all terms move with the waves, follow the slope, and are fixed by the local state; the history adds nothing. So the closure should be local, instantaneous, and target the combined residual.

4. **The target: the lumped residual** S = RHS_Lavalle(h, q) − ∂ₜq (section 3).

5. **Physical constraints, in order:** flat-film exactness by construction; an OS penalty on the linearisation of the corrected model over the whole unstable band (ω from 0.05 to 0.95 ω_c, 30 points per case), using an OS solver validated against comb-forced DNS (Appendix B); a run-time safeguard that fades the correction outside the training distribution. Each is tied to the failure it prevents (failure-mode table). **The band is a result:** with the penalty over the forced band only (ω ≤ 2 ω_max ≈ 0.45–0.57 ω_c) the model grew 1.7–1.9× too fast near cut-off; with the full band it is within −9 to −12 % (section 5).

6. **A priori, with the ablation** (3 seeds per row, seeds 0–2; held-out NRMSE with the old and the full OS band; median linear-growth error vs OS on the old band):

   | Row | NRMSE, old band | NRMSE, full band | Linear error (old band) |
   | --- | --- | --- | --- |
   | **Final** (2 × 64, all local inputs, flat + OS) | 0.275 | 0.278 | 0.07 |
   | Inputs (h, h_x) | 0.405 | 0.417 | 0.24 |
   | No h_xx | 0.323 | 0.319 | 0.20 |
   | + q_xx | 0.283 | 0.282 | 0.04 |
   | + q_xx + neighbourhood ("both") | 0.231 | 0.233 | 0.03 |
   | 1 × 16 / 2 × 32 / 3 × 128 | 0.351 / 0.286 / 0.274 | 0.341 / 0.281 / 0.276 | 0.07 / 0.06 / 0.06 |
   | No constraints / flat-exact only | 0.406 / 0.308 | (no OS penalty) | 0.47 / 0.37 |

   Reading: h_xx and the constraints matter; capacity beyond 2 × 64 buys nothing; the OS penalty is what fixes the linear growth. The band changes no row by more than 0.012 and leaves the ranking unchanged. Linear errors are measured on each model's own band, so full-band values cannot be compared with these; the full-band effect on linear growth is shown a posteriori. Rows on separate targets (ΔM_x, ΔT_w, ΔC) have their own NRMSE scale and are reported separately.

7. **A posteriori, in order of increasing difficulty** (seed 0, with the 5-seed spread):
   - **linear:** comb growth vs OS, median over modes 0.11–0.12 at Re120 and 0.15–0.16 at Re200 (max 0.22–0.31), against Lavalle's 0.27 / 0.36 (max 0.41 / 0.53). The old band had a better median (0.06–0.09) but a worse maximum (0.31–0.38); report this trade-off. Periodic linear growth near cut-off: −9 % at Re120 and −12 % at Re200 β6.4, against +75 % and +94 % with the old band;
   - **periodic travelling waves** (section 5): growth error 0.044 / 0.039 (val / test; 5 seeds 0.074 / 0.073) vs Lavalle 0.37 / 0.38; crest height 0.049 / 0.023 vs 0.17 / 0.13; crest-aligned profile 0.087 / 0.075 vs 0.19 / 0.17; speed within 1–2 % for every closure; two-wave boxes for merging;
   - **the monochromatic oracle:** amplitude, shape (aligned) and phase, with the exact corrections and the L14/L15 difference as references (section 1, item 7);
   - **dense restarts;**
   - **broadband held-out statistics:** 0.115 (seed 0) and 0.128 ± 0.046 (5 seeds) vs Lavalle 0.230; noise floor sd 0.006. The 5-seed spread comes almost entirely from Re120 β90 (0.14–0.17 in seeds 0–2, 0.54–0.71 in seeds 3–4); without that case the mean is 0.093 ± 0.018;
   - **cost:** 0.76–0.83 h per broadband case on 4 cores, against 0.36–0.39 h for Lavalle and 336–1225 CPU hours of DNS (median DNS/ROM CPU-time ratio 150; Lavalle 322).

   A posteriori ablation (broadband / periodic growth val, test; all rows full band unless marked):

   | Row | Broadband | Periodic growth |
   | --- | --- | --- |
   | **Final, seed 0** | 0.115 | 0.044 / 0.039 |
   | **Final, 5 seeds** | 0.128 ± 0.046 (0.076–0.178); seeds 0–2: 0.096 ± 0.020 | 0.074 ± 0.024 / 0.073 ± 0.029 |
   | Old band (forced band only, 5 seeds) | 0.104 ± 0.034 (0.062–0.148) | 0.114 ± 0.036 / 0.163 ± 0.040 |
   | ΔC target | 0.126 ± 0.029 | not run (old band 0.131 ± 0.017 / 0.171 ± 0.084) |
   | + q_xx | 0.151 ± 0.053 | 0.083 ± 0.040 / 0.103 ± 0.023 |
   | "both" | 0.156 ± 0.038 | 0.064 ± 0.025 / 0.159 ± 0.083 |
   | Flat-exact only (λ0) | 0.174 (0.106–0.245) | 0.323 ± 0.131 / 0.437 ± 0.204 |
   | Lavalle | 0.230 | 0.37 / 0.38 |

   Reading:
   - Over the same seeds 0–2, the final model beats every full-band ablation row on broadband, and it beats every row that was run on periodic test growth.
   - λ0 and Lavalle separate clearly from the final model.
   - The old band is better on the broadband mean but within one seed sd (paired +0.024 ± 0.028), equal on six of seven cases (0.094 vs 0.093), and clearly worse on periodic growth and near cut-off.

8. **Discussion:**
   - a priori and a posteriori rankings disagree twice (the unconstrained sum model; the wider inputs), which is why closed-loop tests decide;
   - the remaining error sits on the fronts and ripples and travels with the waves;
   - uncertainty is dominated by the training seed, not by inlet noise (broadband sd 0.046 vs 0.006);
   - the OS band is a trade-off: the full band fixes linear growth near cut-off and improves the periodic waves; the comb median and the broadband mean are slightly worse;
   - phase: the oracle drift is of the size of the DNS's own mesh-to-mesh phase difference, while the periodic boxes show correct speeds for every closure; long-time pointwise errors are not a fair metric for wave trains;
   - cost: about 2× Lavalle and two orders of magnitude below DNS;
   - **Limitations** (subsection; section 10).

## 3. Where the lumped model fits

The lumped residual is the target of the final closure and sits between "what the data say" (step 3) and "the constraints" (step 5):

1. The four extracted terms are the physics (oracle, correlations) and stay as diagnostics.
2. Modelling them separately is fragile: ΔM_x and ΔT_w cancel, so their errors must cancel too; ΔP_x cannot be extracted reliably in about half the cases; ΔD_x is negligible.
3. The ROM needs one number per cell. S = RHS_Lavalle(h, q) − ∂ₜq is that number, from DNS h and q without extracting any term; it correlates with the four-term sum at 0.92–0.99 in 18 of 22 cases and is 10–40 % smaller in rms.
4. Against the four-term (ΔC) closure with the same constraints: broadband 0.126 ± 0.029 (full band, 3 seeds) against 0.096 ± 0.020 for the final model's seeds 0–2 (old band: 0.124 vs 0.104); earlier, ΔC failed seed 3 (Re40 0.80, Re200 1.14) and was poor at Re200 β6.4 in every seed (0.26–0.32 vs 0.14); lumped is better on the dense restarts; periodic growth comparable on the old band (0.131 vs 0.114 on validation). **Lumped is chosen for robustness**, with ΔC as the ablation.
5. Its one-step ∂ₜq carries noise; averaging the target over time windows removes little of the model error, which is systematic and travels with the waves. One sentence or a short appendix.

## 4. JFM structure

| § | Section | Content | State in `main_v2.tex` |
| --- | --- | --- | --- |
| 1 | Introduction | kept; revise contributions (section 6); grouping by method | keep |
| 2 | Formulation | Lavalle model; exact depth-integrated equation; closure terms; lumped residual | partly; rewrite |
| 3 | DNS | method (inlet noise, 28 Hz cutoff); brief validation (Liu & Gollub, Denner C3, mesh, periodic vs OS); parameter space; periodic set; data roles (section 1, item 3) | methods exist; validation placeholder |
| 4 | Structure of the closure | budget; oracle; cancellation; ΔP_x in one sentence; space-time correlations | new (oracle exists) |
| 5 | The constrained learned closure | target, inputs, architecture; flat exactness; OS penalty and its band (as a result); safeguard; failure-mode table; training protocol, seeds, **selection rule** | rewrite |
| 6 | A priori results | held-out NRMSE; ablation | replace |
| 7 | A posteriori results | linear (comb, periodic near cut-off); periodic (growth, saturated wave, merging); oracle (shape and phase); dense; broadband with noise floor and seed spread; ablations; cost | rewrite |
| 8 | Discussion | a priori vs a posteriori; remaining error; uncertainty sources; phase; cost; **8.x Limitations** | new |
| 9 | Conclusions | | rewrite |
| App. A | Depth-integrated momentum equation | kept | keep |
| App. B | Orr–Sommerfeld constraint and solver validation | kept; add OS–DNS (comb and periodic) | keep |
| App. C | Safeguard details (with the activity fractions); window-target study; single-precision network evaluation (`fast_mlp`, one paragraph) | short | new |

## 5. Periodic DNS: what was run and what it shows

**Set (26 boxes; 11 validation, 15 test).**

| Group | Points | k/k_c | Split |
| --- | --- | --- | --- |
| P1 wavenumber sweeps | Re20 Ca0.01 β45, Re120 Ca0.01 β45, Re200 Ca0.01 β6.4 | 0.15, 0.3, 0.5, 0.75 | Re120 validation; Re20, Re200 test |
| P2 most-unstable k | Re40 Ca0.04 β45, Re80 Ca0.005 β6.4, Re80 Ca0.01 β90, Re120 Ca0.02 β90, Re80 β45 at Ca 0.005 / 0.02 / 0.04 | k_max | validation |
| P3 shallow incline | Denner fluid C: Re45 Ca0.025 β20, Re77 Ca0.036 β20 | k_max | test |
| P4 extrapolation | Re250 Ca0.01 β45; Re40 Ca0.002 β45 | k_max | test |
| P5 two wavelengths | the three P1 points, box = 2λ | 0.5 | test |

**DNS vs OS.** All 26 finished (no NaN, mass drift ≤ 3.3e-4). Speed 0.99–1.01 of OS in 24/26; growth 0.92–0.975 of OS in 20/26. Low ratios at k/k_c 0.15 and 0.75 (0.88–0.91) are partly windowing (slow growth, long fit window). Two outliers diagnosed: Re40 Ca0.002 is a fit artefact (clean window t 20–35 gives 0.948); the Re20 two-wave box with an odd block count (AR 7) was defective and is replaced by the AR 8 rerun (0.972).

**Saturated waves.** No box ends linear; the k/k_c 0.75 boxes are nearest sinusoidal. One clean solitary wave (Re20 k/k_c 0.15: one hump on a flat substrate at h ≈ 0.67); Re120 k/k_c 0.15 solitary-like but unsteady; Re200 β6.4 k/k_c 0.15 not solitary.

**ROM vs DNS** (same box, initial state and fitting rules; mean |relative error|, validation / test):

| Closure | Linear growth | Crest height | Trough height | Profile e_h |
| --- | --- | --- | --- | --- |
| Lavalle | 0.37 / 0.38 | 0.17 / 0.13 | 0.33 / 0.24 | 0.19 / 0.17 |
| Old band (5 seeds) | 0.11 / 0.16 | 0.05 / 0.04 | 0.20 / 0.13 | 0.11 / 0.11 |
| Final, 5 seeds | 0.074 / 0.073 | 0.047 / 0.032 | 0.15 / 0.10 | 0.085 / 0.087 |
| **Final, seed 0** | **0.044 / 0.039** | **0.049 / 0.023** | **0.10 / 0.07** | **0.087 / 0.075** |

Wave speed within 1–2 % for every closure: speed does not discriminate closures; growth and shape do. Seed-paired, the full band has lower growth error than the old band in 4 of 5 seeds on validation and 5 of 5 on test.

**Near cut-off** (k/k_c 0.75; growth rate, mean over 5 seeds): Re120 DNS 0.0137, old band 0.0240, final 0.0125; Re200 β6.4 DNS 0.0078, old 0.0151, final 0.0068; Re20 DNS 0.0280, old 0.0334, final 0.0303.

**Two-wave boxes (merging).** In the DNS, grid noise seeds the box mode at ~1e-5; the ROM is seeded at the same level (`init_sub_amp` 1e-5). Merging is the growth of the box mode (mode 1, k/2; amplitude A₁ of h). `scripts/periodic/merging.py` (14 Dec, late) gives the merge time (first A₁ ≥ 0.3) and the box-mode growth rate in two windows: the linear stage (forced wave still small, A₂ < 0.1), against temporal OS at k/2 about the flat film; and the saturated stage (forced wave at ≥ 0.8 of its peak, until A₁ = 0.02):

| Box | OS at k/2 | | DNS | Lavalle | Old band (5 seeds) | **Final (5 seeds)** | Flat-exact only (3 seeds) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Re20 β45 | 0.055 | merge t | 406 | 475 | 408–536 | 423–531 | 245–471 |
| | | linear rate / OS | 1.12 | 1.09 | 1.04 | 1.06 | 0.64 |
| | | saturated rate | 0.020 | 0.014 | 0.013–0.016 | 0.013–0.023 | 0.017–0.070 |
| Re120 β45 | 0.033 | merge t | none to 600 (A₁ ≈ 0.03–0.06) | 358 | 197–245 | 221–248 | 210–268 |
| | | linear rate / OS | 0.96 | 0.68 | 0.64 | 0.80 | 0.74 |
| | | saturated rate | 0.013 | 0.039 | 0.034–0.055 | 0.034–0.043 | 0.035–0.045 |
| Re200 β6.4 | 0.020 | merge t | not by 700 (A₁ 0.26 at t = 700) | none (0.08) | 316–408 | 398–512 | 326–403 |
| | | linear rate / OS | 0.96 | 0.71 | 0.83 | 0.87 | 0.87 |
| | | saturated rate | 0.013 | 0.014 | 0.024–0.037 | 0.022–0.026 | 0.027–0.059 |

(Linear rate / OS: median over seeds. The saturated rates are robust to the window: over forced-wave thresholds 0.7–0.9 and end levels A₁ = 0.01–0.05, the DNS stays at 0.012–0.015 (Re120) and 0.011–0.014 (Re200), and the final model at ≥ 0.027 and ≥ 0.019.)

Reading: the linear stage is roughly right (DNS 0.96–1.12 of OS; final model 0.80–1.06). On the saturated wave the DNS box mode slows to 0.40 (Re120) and 0.65 (Re200) of its flat-film OS rate, while the learned models keep growing at about the flat-film rate (final 1.05–1.3 × OS), 2–3 times the DNS. At Re20 the saturated rates and merge times match. The full band, the old band and the model without the OS penalty behave alike, so the OS penalty neither causes nor cures it. Lavalle's saturated rate at Re200 looks right only because its forced wave saturates too low (A₂ 0.23 against 0.37).

**Caveat.** Periodic waves are not open-domain dynamics; they complement the broadband test. If later used as training data they can no longer serve as validation.

## 6. Contributions (for the end of the introduction)

1. A stable ML-augmented reduced-order solver for falling films: the Lavalle model with a local, DNS-trained correction to its momentum closure, keeping the backbone's conservation form and flux, at about twice the cost of the backbone.
2. The closure target, from an exact depth-integrated momentum equation without the long-wave assumption, and the evidence for its form: the exact-correction oracle; the cancellation of momentum flux and wall shear corrections; space-time analysis showing that the closure is set by the local wave shape, with no memory.
3. Physical constraints for the learned correction: flat-film exactness, an Orr–Sommerfeld penalty over the whole unstable band from a DNS-validated OS solver, and a run-time safeguard. Without the OS penalty the learned model keeps only about half of its closed-loop gain and its linear growth is no better than Lavalle's; restricting the penalty to the forced band leaves near-cut-off growth up to 2× too fast.
4. A posteriori evaluation on held-out DNS across Re 20–200 and β 6.4–90°: linear growth, periodic travelling waves (growth, saturated shape, merging) with a validation/test split, a monochromatic oracle split into shape and phase against the DNS's own mesh-to-mesh difference, and broadband statistics over 1000 time units, with seed spread and noise floor. It includes two documented cases where a priori gains do not carry over to the closed loop, and identifies where the learned model still fails.

## 7. Figures

| \# | Figure | Point | Status |
| --- | --- | --- | --- |
| 1 | Schematic and workflow | the method | schematic exists; workflow panel to make |
| 2 | Parameter space and data roles | coverage, split | `param_space.png` exists; add periodic points |
| 3 | DNS validation: Liu & Gollub, Denner C3, mesh, periodic growth/speed vs OS | DNS trustworthy (brief) | panels exist; periodic panel from `periodic_os_table.txt` to make |
| 4 | OS solver vs comb DNS | OS solver trustworthy | exists; refresh |
| 5 | Oracle: Lavalle vs exact corrections | closure is the limit | done |
| 6 | Space-time correlations | local, memoryless closure | `docs/meetings/2026-12-11/xt_fig1/4/5` |
| 7 | Failure modes without constraints | why each constraint | to make |
| 8 | Linear growth vs OS: Lavalle, no OS, old band, full band (comb and periodic vs k/k_c, both bands marked) | OS penalty and its band | `comb_growth_mlp.png`; periodic panel to make |
| 9 | A priori ablation | a priori picture | data exist (ablation22); to make |
| 10 | Periodic travelling waves: crest-aligned h, q profiles; growth, h_max across k and parameters | controlled nonlinear validation | `a8_profiles.png` draft (`periodic_compare.py --fig`) |
| 11 | Oracle: pointwise vs per-wavelength aligned error over time; L14/L15 band | shape right, phase drifts like the DNS's own | data exist (`oracle_phase.py`); to make |
| 12 | Broadband: snapshots and x–t diagrams | what the film looks like | refresh with seed 0 |
| 13 | Broadband metrics per case: seed 0, seed spread, noise floor, ablations | headline and ablations | data complete (`broadband_table.py`) |
| 14 | Remaining error: crest-conditioned error on fronts and ripples | what is left | to make |
| 15 | Limitations: box-mode history A₁(t) in the two-wave boxes; Re120 β90 seed 3/4 profiles and safeguard activity | where it still fails | merging panel drafted (`scripts/periodic/merging.py --fig` → `figures/merging.png`); Re120 β90 panel from `bb_case_profile.py`, `sg_activity.py`, to make |
| 16 | Cost | ROM value | **made:** `cost_fig.py` → `structured_closure/figures/cost.png` |

## 8. Still to do

Done since v3: decisions closed; seed rule; oracle phase/shape split and L14/L15 floor; Re120 β90 diagnosis and safeguard activity; inlet cutoff check; ROM speed-up and cost figure; merging analysis (14 Dec, late: section 5, limitation 2).

1. ~~**Merging analysis**~~ done (section 5).
2. **Figures 3, 8, 9, 10, 11, 15** from existing data; refresh 12 and 13 with seed 0.
3. **Re ≤ 200 justification:** literature, with verified citations.
4. **DNS wave-speed offset:** one sentence in the DNS section (3–7 % slow in open domains; inlet flux ~1 %; periodic boxes match OS to 1 %).
5. **Optional, not needed for the argument:** noise floor with the final seed 0 (it barely depends on the closure: sd 0.005 Lavalle, 0.006 old band); full-band ΔC on the periodic set; seed 4 with `_sg` at Re120 β90 to separate cause and effect.

Dropped: ΔP_x extraction fix (one sentence instead); Denner C6 second amplitude (report as is or leave out); Level 15 oracle restart (the L14/L15 difference is used as the floor instead).

## 9. Decisions (condensed)

- **Final model:** lumped target, 2 × 64 tanh on (h, q, h_x, q_x, h_xx; Re, Ca, β), flat-film exact, OS penalty over the full unstable band (0.05–0.95 ω_c), `_sg2` at run time, 22-case training split (`mlp_lumped_s0.5_L10_ext22_osfull_seed*`). Chosen on the periodic validation subset, confirmed on test, comb and oracle; broadband trade-off reported.
- **Reported model:** seed 0 by the validation rule; every table also gives the 5-seed mean ± sd. Error bars are the training-seed spread; the noise floor is one sentence.
- **Ablation rows only:** old band, ΔC target, + q_xx, "both", narrower or wider networks, fewer inputs, flat-exact only, no constraints.
- **Periodic set:** AR 8 Re20 two-wave box replaces AR 7; two-wave ROM runs seeded at 1e-5.
- **Reporting:** limitations in a Discussion subsection; merging as a limitation; oracle as shape plus phase; Denner C6 as is or left out; ΔP_x one sentence; DNS validation brief; flux-matched inlet one sentence in the DNS methods.
- **Runs:** results in double precision; the default binary is now `fast_mlp` (same broadband statistics; used for the cost figure). Figures stay out of git; scripts rebuild them.

## 10. Limitations (Discussion subsection)

Each is written as a result: what fails, by how much, the likely cause, and what would fix it.

1. **The OS band trade-off (one sentence; the band itself is a result in section 5 of the paper).** The full band removes the near-cut-off over-prediction (1.7–1.9× → −9 to −12 %) and lowers the periodic growth error, but the comb median error at Re 120–200 roughly doubles (0.06–0.09 → 0.11–0.16) while the maximum falls, and the broadband mean is slightly worse and more seed-sensitive (item 3). A penalty weighted towards ω_max or a larger λ_lin might recover both; not tested.

2. **Waves merge too fast at higher Re.** In two-wave boxes the final model merges the waves at Re120 (t ≈ 220–250) where the DNS does not merge by t = 600 (the box mode levels off at 0.03–0.06), and at Re200 at t ≈ 400–510 where the DNS has not merged by t = 700 (A₁ 0.26). At Re20 it matches the DNS (423–531 against 406). Lavalle merges at t ≈ 360 at Re120 and not at all at Re200, where its forced wave saturates too low. *Cause, measured* (section 5, `merging.py`): the box mode grows at about the right rate about the flat film (0.80–1.06 of OS; DNS 0.96–1.12), but on the saturated wave the DNS slows it to 0.40–0.65 of the flat-film OS rate while the learned model keeps growing at 1.05–1.3 × OS, 2–3 times the DNS. Merging is decided by this secondary instability of the nonlinear wave, which neither the OS penalty (linear, about the flat film) nor the training data constrain: the old band and the model without the OS penalty show the same too-fast saturated rate. *Consequence:* in open domains, coarsening statistics may be biased at Re ≳ 100 (broadband wavelength ratio, seed 0: 0.77–1.19 of DNS per case; check for a trend before claiming more). *Fix:* not obvious; periodic two-wave states as training data would cost the validation set.

   **Update 26 Dec 2026: the numbers above are for the lumped model.** The final model (linqxx, seeds 0–4, seed 0 in brackets) still merges too early: Re120 at 246–316 (316), DNS none by 600; Re200 at 376–605 (514), DNS none by 700 but close (A₁ 0.26 and rising); Re20 at 401–522 (474), DNS 406. Saturated growth rate at Re120: 0.022–0.032 (0.023) against 0.013 in the DNS. Details: `06-discussion-conclusions.md` §6.5, item 2.

3. **Sensitivity to the training seed, concentrated at one held-out point.** Broadband case-mean 0.076–0.178 across 5 seeds, sd 0.046, about 8× the inlet-noise floor. Re120 β90 (Re 120, Ca 0.02, vertical) scores 0.14–0.17 in seeds 0–2 and 0.54–0.71 in seeds 3–4; without it the 5 seeds give 0.093 ± 0.018. The two bad seeds fail in opposite ways, and each settles early into its own steady wrong state:
   - seed 3 overgrows: solitary-like waves about 40 % too tall (mean crest 2.41 vs 1.57), with the mean film thinned to 0.87;
   - seed 4 forms thick, slow, too-sinusoidal humps (mean h 1.08, skew 0.36 vs 1.12, wavelength 42 vs 37) with near-dry troughs (0.04–0.05).

   Neither the a priori metrics at this case (NRMSE 0.149–0.151, inside the good seeds' range) nor the periodic validation box at the same point (mild versions of the same tendencies) flags them; the broadband waves coarsen into longer, larger waves where the errors grow. With the old band the same two seeds were also the worst there (0.264, 0.199). *Cause:* nothing in training pins down the large-amplitude behaviour at this point; the OS penalty constrains only infinitesimal waves. Periodic growth sd is 0.024 / 0.029 (val / test). In the oracle (no safeguard) one seed of five crashes. *Fix:* report the seed rule and the 5-seed mean ± sd (done); a 5-member ensemble average of S at run time is a possible improvement (5× the network cost); a long periodic box at Re120 Ca0.02 β90 might catch this before broadband does.

4. **Extrapolation.** Re250 has a growth error of 0.14 averaged over seeds (0.01–0.34), against a test mean of 0.07, and a profile e_h of 0.17. β 6.4° gives some of the weakest held-out broadband cases (Re200 β6.4: 0.07–0.14 across seeds). At Re80 Ca0.04 the back of the wave has the wrong shape. The β 20° periodic boxes (outside the training inclinations): Re45 sits below the test mean (growth 0.04, profile 0.05), Re77 above it (growth 0.17, profile 0.13). State the trained envelope (Re 10–200, Ca 0.001–0.1, β 6.4–90°) and that use outside it needs new data.

5. **Reliance on the run-time safeguard.** Without `_sg2` the ROM crashes when a trough drains to a near-dry state outside the training range; with it every run finishes. Where it fades the correction, the ROM is effectively Lavalle. **Measured activity** (`sg_activity.py`, cell-time with weight below 0.99, t ≥ 1000): 0.1–0.2 % for seeds 0–2 on broadband; at Re120 β90, 1.9 % for seed 3 (tall crests) and 24 % for seed 4 (9 % with the correction mostly off), driven by q falling below the training envelope on thick parts of the film, not by the thin-film taper. So for the reported model the safeguard is a rarely used backstop, but for a bad seed at a hard point it can hold the film in an unphysical state rather than crash. The oracle (raw closure) crash of seed 4 is a crest overshoot, not a drain, so the safeguard covers more than one failure mode.

6. **Cost.** With single-precision blocked evaluation of the network (`fast_mlp`) the learned ROM costs about 2× Lavalle (0.76–0.83 h vs 0.36–0.39 h per broadband case on 4 cores; median DNS/ROM CPU-time ratio 150 vs 322). In double precision it was about 10× (median 31); the broadband statistics are unchanged by the switch (seed 0 case mean 0.115 in both, per case within 0.001). The remaining overhead is the network (about 57 % of run time) and the Gaussian derivative filters (about 14 %). Results in the paper were computed in double precision; the cost figure uses `fast_mlp`.

7. **Scope.** 2D, passive gas, Re ≤ 200 (justification to add); DNS waves 3–7 % slow against experiments in open domains (inlet flux explains ~1 %; periodic boxes match OS speed to 1 %); ΔP_x cannot be extracted reliably and is modelled only inside the lumped target. Model selection: the split and the target were chosen on broadband results before the periodic validation set existed (section 1, item 9).

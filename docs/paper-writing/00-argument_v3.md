# Paper 1: argument, v3

*14 Dec 2026. Target: J. Fluid Mech. Manuscript:* `papers/thinfilm-paper-01/main_v2.tex`*. v2 (12 Dec) is* `00-argument_v2.md`*, kept for reference; v1 is* `00-argument.md`*. What changed since v2 is listed in section 0. Sources:* `docs/plans/structured-closure-progress.md` *(to 14 Dec),* `docs/explainers/2026-12-14-periodic-runs-and-noise-floor-explainer.md`*,* `docs/explainers/2026-12-11-closure-spacetime-correlations-explainer.md`*,* `docs/explainers/2026-12-12-using-the-correlations-explainer.md`*,* `docs/results/*.md`*, plan* `docs/paper-writing/01-plan.md`*. Check every number against those files before drafting.*

## 0. What changed since v2

1. **The periodic set is run and analysed.** 26 DNS boxes agree with temporal Orr–Sommerfeld (OS): wave speed within 1 % in 24/26, growth 0.92–0.975 of OS in most. The final model beats Lavalle on linear growth, crest height and wave profile, on validation and test (section 5).
2. **The claim "without the OS penalty the learned model is no better than Lavalle" is corrected.** On the 22-case split the flat-exact-only row (λ0) scores 0.174 broadband, between the final model (0.104) and Lavalle (0.230). Its linear growth is as poor as Lavalle's. New wording in section 1, item 2.
3. **q_xx was ported to the ROM and tested a posteriori. Not adopted** (item 6).
4. **The ablation is redone** on the final target and architecture, a priori and a posteriori (items 2, 4; section 2, step 6).
5. **The broadband noise floor is measured:** sd 0.006 against a training-seed sd of 0.034. Error bars come from training seeds.
6. **Model selection on the periodic validation subset** confirms the final model (item 9).
7. **Limitations are now results:** growth over-predicted near cut-off (outside the band the OS penalty constrains), wave merging too fast at higher Re, seed sensitivity, extrapolation. They go in a Discussion subsection (section 2, step 8; section 10).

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
- **The broadband PDFs are reproduced.** Lumped + OS + `_sg2`, 22-case split: 0.104 ± 0.034 (5 seeds) against Lavalle 0.230. Holds with the flux-matched inlet (0.105 ± 0.031 vs 0.220). **New:** the inlet-noise floor is sd 0.006 (5 realisations); paired by noise seed, Lavalle minus final is 0.163 ± 0.010 and never below 0.149.

### What needs correcting

1. **The constraints come in order, and they are nested.** Flat-film exactness comes first. The OS penalty linearises the corrected model about the Nusselt film, which only makes sense if the Nusselt film is a steady state of that model. Without the flat-film subtraction, unconstrained MLPs had S(1, 1, 0, 0) ≠ 0 and spurious uniform equilibria at h ≈ 2–3 (`structured-closure.md` A.1). Flat-film exactness is a prerequisite for the OS constraint, so the ablation cell "OS without flat exactness" is an argument, not a run.

2. **The OS penalty is what makes the closed loop work, but "no better than Lavalle without it" is too strong.** The evidence now:

   | Without the OS penalty (flat-exact only) | With it (final) | Lavalle | Source |
   | --- | --- | --- | --- |
   | Broadband 0.232 (5 seeds, earlier split) | 0.121 | 0.230 | paper runs A, 12 Dec §4.8 |
   | Broadband 0.174 (3 seeds, 0.106–0.245, 22-case split) | 0.104 (5 seeds) | 0.230 | ablation22, 13 Dec |
   | Periodic growth error 0.32 / 0.44 (val / test) | 0.11 / 0.16 | 0.37 / 0.38 | A8 |
   | A priori: held-out NRMSE 0.308, linear error 0.37 | 0.275, 0.07 | | ablation22 |

   Wording: *without the OS penalty the learned closure keeps less than half of its broadband gain over Lavalle, and its linear growth is no better than Lavalle's.* The OS penalty fixes the linear dynamics; the closed-loop gain follows.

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

4. **The a priori claims, with the final target.** A small unconstrained network fits ΔM_x and ΔT_w separately well (held-out NRMSE 0.10–0.13), their sum less well (0.24–0.29; 0.56–0.67 at β 6.4°), and fails in the ROM in identifiable ways (`ml_sum_hhx`: linear growth 20–28 % off, twice OS at Re 120–200; shifted base state and spurious equilibria; net power of the wrong sign). The final model is a 2 × 64 tanh network on (h, q, h_x, q_x, h_xx; Re, Ca, β), lumped target, held-out NRMSE 0.275.

5. **The space-time correlations support a local, memoryless closure. Wider inputs gain a priori and lose in the closed loop.**
   - Correlations (11 Dec §9): patterns travel with the waves (ridge correlation 0.94–1.00 over 0.5 time units); terms follow the slope, not the height (corr with h_x ±0.6–0.7, with h ≈ 0); the local state explains R² 0.96–1.00 of ΔM_x, ΔT_w and 0.83–0.995 of S; history up to two time units adds ≤ +0.001.
   - Neighbourhood plus q_xx ("both"), redone on the final architecture (3 seeds): a priori best of all rows (0.231 vs 0.275, linear error 0.03 vs 0.07); broadband worse (0.152 vs 0.104); periodic growth better on validation (0.072 ± 0.006 vs 0.114 ± 0.036), overlapping on test (0.137 ± 0.054 vs 0.163 ± 0.040). Earlier runs: Re200 β6.4 error doubled, crest overshoot in the Re120 dense restarts. **Not adopted.**
   - This is the second case where a priori and a posteriori rankings disagree (the first is the unconstrained sum model).

6. **q_xx is now tested in the closed loop and not adopted.** Ported to the ROM (same zero-sum Gaussian derivative as h_xx; C++ vs torch 6–7e-9). A priori: NRMSE 0.282 (unchanged), linear error 0.04 (better). A posteriori: broadband 0.161 vs 0.104; periodic growth 0.099 ± 0.018 / 0.195 ± 0.024 (val / test), within the final model's seed spread. Under the stopping rule (P4) it is a one-line negative result in the ablation.

7. **"Better on the oracle case" holds for amplitude and shape, and for short times.** Three-seed oracle runs: h error relative to the wave amplitude 0.11 vs Lavalle 0.54 at t = 5, 0.40 vs 0.59 at t = 20, but 1.09 vs 1.07 at t = 100. Crest height and shape are clearly better (max h 2.1–2.2 vs DNS 2.1 vs Lavalle 1.45). The long-time pointwise error is phase drift (learned waves 3–6 % slow on the oracle). Note the periodic boxes show wave speed within 1–3 % of DNS for every closure, so the oracle's phase drift is specific to the forced open-domain wave train; the phase/shape split is still to compute.

8. **Three things the outline missed (still true):** the exact-correction oracle test; the lumped target; the cost (learned ROM ~10× slower than Lavalle: DNS/ROM CPU ratio median 30 vs 320).

9. **Selection on the test set is partly fixed.** The periodic validation subset now exists and was used: it does not prefer another configuration by more than the seed spread ("both" leads on growth by about one seed sd and loses broadband), so the final model stands. What remains: the training split (22 cases) and the target (lumped vs ΔC) were chosen on broadband results before the validation set existed. State this in the methods; the periodic test subset is untouched by any choice.

## 2. Corrected story

**Working title (kept):** A machine-learning augmented reduced model for thin liquid films down an inclined plane

**Objective.** A reduced-order solver for falling films that is stable because it rests on a stable theoretical model (the Lavalle et al. two-equation model: conservative, hyperbolic), and accurate across the parametric regime because a DNS-trained correction removes the error of its analytical momentum closure.

**Central claim (revised).** A local neural correction to the momentum closure of the Lavalle model, trained on the DNS residual of its momentum equation, gives a reduced-order solver that stays stable and reproduces held-out DNS about two to three times more closely than Lavalle: broadband wave statistics in open domains (PDF distance 0.104 ± 0.034 vs 0.230) and, in periodic boxes, linear growth (error 0.16 vs 0.38 on test), crest height (0.04 vs 0.13) and wave profile (0.11 vs 0.17), across Re 20–200 and β 6.4–90°. This holds when the correction is exact for the flat film, its linear growth is constrained to Orr–Sommerfeld, and it is kept inside its training distribution at run time. Without the OS constraint the learned model keeps less than half of the gain and its linear growth is no better than Lavalle's. The model is least reliable near the cut-off wavenumber and for the slow merging of waves at higher Re.

**The story in eight steps.**

1. **Backbone and limit.** The Lavalle model is stable and conservative but loses wave amplitude at moderate Re. Depth integration without the long-wave assumption gives an exact momentum equation with four closure terms (Appendix A). Extracted from DNS, they close the budget, and imposed in the ROM they restore the waves (oracle). The closure is the limit, not the structure.

2. **Trustworthy data.** Basilisk two-phase DNS, validated against Liu & Gollub (1994), Denner et al. (2018), a three-level mesh study, and temporal OS in 26 periodic boxes. A parameter space of 36 broadband runs (Re 10–200, Ca 0.001–0.1, β 6.4–90°), split into development, extra and held-out cases; a periodic set split into validation and test.

3. **What the data say about the closure.** ΔM_x and ΔT_w cancel (−0.98); ΔD_x is negligible; ΔP_x is hard to extract (amplifies short-wave noise by 1/We); all terms move with the waves, follow the slope, and are fixed by the local state; the history adds nothing. So the closure should be local, instantaneous, and target the combined residual.

4. **The target: the lumped residual** S = RHS_Lavalle(h, q) − ∂ₜq (section 3).

5. **Physical constraints, in order:** flat-film exactness by construction; an OS penalty on the linearisation of the corrected model over the forced band (ω up to 2 ω_max), using an OS solver validated against comb-forced DNS (Appendix B); a run-time safeguard that fades the correction outside the training distribution. Each tied to the failure it prevents (failure-mode table).

6. **A priori, with the redone ablation** (3 seeds per row; held-out NRMSE / median linear-growth error vs OS):

   | Row | NRMSE | Linear error |
   | --- | --- | --- |
   | **Final** (2 × 64, all local inputs, flat + OS) | 0.275 | 0.07 |
   | Inputs (h, h_x) | 0.405 | 0.24 |
   | No h_xx | 0.323 | 0.20 |
   | + q_xx | 0.282 | 0.04 |
   | + q_xx + neighbourhood ("both") | 0.231 | 0.03 |
   | 1 × 16 / 2 × 32 / 3 × 128 | 0.351 / 0.286 / 0.274 | 0.07 / 0.06 / 0.06 |
   | No constraints / flat-exact only | 0.406 / 0.308 | 0.47 / 0.37 |

   Reading: h_xx and the constraints matter; capacity beyond 2 × 64 buys nothing; the OS penalty is what fixes the linear growth. Rows on separate targets (ΔM_x, ΔT_w, ΔC) have their own NRMSE scale and are reported separately.

7. **A posteriori, in order of increasing difficulty:**
   - **linear:** comb growth vs OS, 1–3 % median against Lavalle's 25–44 % at Re 120–200; periodic linear growth (below);
   - **periodic travelling waves** (section 5): growth error 0.11 / 0.16 (val / test) vs Lavalle 0.37 / 0.38; crest height 0.05 / 0.04 vs 0.17 / 0.13; crest-aligned profile 0.11 / 0.11 vs 0.19 / 0.17; speed within 1–3 % for every closure; two-wave boxes for merging;
   - **the monochromatic oracle:** amplitude, shape, short-time pointwise error, with a phase/shape split;
   - **dense restarts;**
   - **broadband held-out statistics:** 0.104 ± 0.034 (5 seeds) vs Lavalle 0.230; noise floor sd 0.006.

   A posteriori ablation (broadband / periodic growth val, test):

   | Row | Broadband | Periodic growth |
   | --- | --- | --- |
   | **Final** (5 seeds) | 0.104 (0.062–0.148) | 0.114 ± 0.036 / 0.163 ± 0.040 |
   | ΔC target | 0.124 | 0.131 ± 0.017 / 0.171 ± 0.084 |
   | + q_xx | 0.161 | 0.099 ± 0.018 / 0.195 ± 0.024 |
   | "both" | 0.152 | 0.072 ± 0.006 / 0.137 ± 0.054 |
   | Flat-exact only (λ0) | 0.174 (0.106–0.245) | 0.323 ± 0.131 / 0.437 ± 0.204 |
   | Lavalle | 0.230 | 0.37 / 0.38 |

   Only λ0 and Lavalle separate clearly from the final model; the other rows are "comparable within the seed spread", each worse broadband.

8. **Discussion:**
   - a priori and a posteriori rankings disagree twice (the unconstrained sum model; the wider inputs), which is why closed-loop tests decide;
   - the remaining error sits on the fronts and ripples and travels with the waves;
   - uncertainty is dominated by the training seed, not by inlet noise (sd 0.034 vs 0.006);
   - phase drift on the oracle vs correct speeds in the periodic boxes;
   - **Limitations** (subsection; section 10): near cut-off growth, merging at higher Re, seed sensitivity, extrapolation, reliance on the safeguard, cost, scope (2D, passive gas, Re ≤ 200).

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
| Final (5 seeds) | 0.11 / 0.16 | 0.05 / 0.04 | 0.11 / 0.11 |

Wave speed 1–3 % for every closure: speed does not discriminate closures; growth and shape do.

**Two-wave boxes (merging).** In the DNS, grid noise seeds the box mode at ~1e-5; the ROM is seeded at the same level (`init_sub_amp` 1e-5). Merge times (box mode 0.3–0.5):

| Box | DNS | Lavalle | Final |
| --- | --- | --- | --- |
| Re20 β45 | t ≈ 400–500 | ≈ 500 | 400–550 (matches) |
| Re120 β45 | never (box mode levels off at 0.04) | ≈ 300–400 | ≈ 200–300 |
| Re200 β6.4 | ≈ 700 | not by 700 | ≈ 300 |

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
| 15 | **Limitations: growth vs k/k_c with the OS band marked; box-mode history in two-wave boxes** | where it fails | data exist; to make |
| 16 | Cost | ROM value | numbers exist (`cost_table.py`) |

## 8. Still to do

Done since v2: periodic DNS and ROM (A4–A8); broadband noise floor (D); redone ablation incl. q_xx port (C1–C4); model check on the validation subset (P6).

1. **Phase/shape split** of the oracle and dense-restart errors (analysis only).
2. **Near-cut-off check:** confirm the training data and the OS band (ω ≤ 2 ω_max, ≈ 0.45–0.57 ω_c) leave k/k_c ≳ 0.55 unconstrained; optionally one test run with the OS band extended to ω_c (3 seeds) to see whether the over-prediction goes. Decide whether that is in scope for Paper 1.
3. **Merging analysis:** box-mode growth rate on the saturated wave, DNS vs ROM, for the three two-wave boxes; a sentence on why OS cannot constrain it.
4. **Figures 3, 8, 9, 10, 15** from existing data.
5. **ROM speed-up** (float32 or batched MLP), or state the cost as a limitation.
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

## 10. Limitations (Discussion subsection)

Write each as a result: what fails, by how much, the likely cause, and what would fix it. One figure (Fig. 15) for the first two.

1. **Linear growth near cut-off is over-predicted.** At k/k_c ≈ 0.75 the final model grows 1.7–1.9× faster than the DNS at Re120 and Re200 (Re120 k0.701: 0.024 vs 0.014; Re200 k0.745: 0.015 vs 0.008, relative error 0.94 averaged over seeds), less so at Re20 (0.19); Lavalle is near neutral there (too slow). *Cause:* the OS penalty matches the dispersion relation over the forced band, ω up to 2 ω_max (≈ 0.45–0.57 of the cut-off frequency; k ≲ 0.5 at Re120, where k_c ≈ 0.93), so the short waves near cut-off are unconstrained; and the broadband training data carry little energy there. *Fix:* extend the OS band to ω_c (cheap, training only). Near cut-off the waves are small, so the broadband statistics are barely affected.

2. **Waves merge too fast at higher Re.** In two-wave boxes the final model merges the waves at Re120 (t ≈ 200–300) where the DNS never does (the box mode levels off at 0.04), and at Re200 about 400 time units early. At Re20 it matches the DNS. Lavalle is also wrong at Re120 (merges at ≈ 300–400) and too slow at Re200. *Cause:* merging is a secondary instability of the saturated wave; neither the OS penalty (linear, about the flat film) nor the training data constrain it directly. *Consequence:* in open domains, coarsening statistics (wavelength growth downstream) may be biased at Re ≳ 100. Check the broadband wavelength ratio (final seed 0: 0.77–1.19 of DNS per case) for a systematic trend before claiming more. *Fix:* not obvious; periodic two-wave states as training data would cost the validation set.

3. **Sensitivity to the training seed.** Broadband case-mean 0.062–0.148 across 5 seeds; periodic growth sd 0.036 (validation); Re250 growth spread ±0.012. The seed spread is 6× the inlet-noise floor, so it sets the uncertainty of every comparison. *Fix:* report seed mean ± sd (decided); a 5-member ensemble average of S at run time is a possible improvement (5× cost).

4. **Extrapolation.** Outside the training range the model is not reliable: Re250 (growth error 0.37 averaged over seeds, against a test mean of 0.16; seed spread ±0.012), β 6.4° the weakest held-out cases (Re200 β6.4 broadband 0.08–0.20 across seeds), Re80 Ca0.04 back of the wave wrong in shape. The β 20° periodic boxes (outside the training inclinations) sit near the test-set mean (growth error 0.05–0.09, profile 0.08–0.15, against means 0.16 and 0.11). State the trained envelope (Re 10–200, Ca 0.001–0.1, β 6.4–90°) and that use outside it needs new data.

5. **Reliance on the run-time safeguard.** Without `_sg2` the ROM crashes when a trough drains to a near-dry state outside the training range. With it every run finishes (70/70 broadband, 84/84 ablation, 468/468 periodic), but the correction is faded in those states, so they are effectively Lavalle there. State the fraction of cell-time the fade is active, if cheap to measure.

6. **Cost.** The learned ROM is ~10× slower than Lavalle (DNS/ROM CPU ratio median 30 vs 320). Still much cheaper than DNS; speed-up (float32, batched evaluation) not attempted.

7. **Scope.** 2D, passive gas, Re ≤ 200 (justification to add), DNS waves 3–7 % slow against experiments in open domains (inlet flux explains ~1 %; periodic boxes match OS speed to 1 %), ΔP_x extraction limited at low We. Model selection: the split and the target were chosen on broadband results before the periodic validation set existed (section 1, item 9).

# Paper 1: argument, v2

*12 Dec 2026. Target: J. Fluid Mech. Manuscript:* `papers/thinfilm-paper-01/main_v2.tex` *(introduction and appendices kept). v1 is* `00-argument.md`*, kept for reference. Sources:* `docs/plans/structured-closure-progress.md` *(to 11 Dec),* `docs/explainers/2026-12-11-closure-spacetime-correlations-explainer.md`*,* `docs/explainers/2026-12-12-using-the-correlations-explainer.md`*,* `docs/results/*.md`*. Check every number against those files before drafting.*

## 1. Review of the proposed story (12 Dec)

Your outline has the right backbone. Lavalle is the stable base, the corrections are learned from DNS, constraints come from linear theory and the flat film, the DNS and the OS solver are validated, the ΔM_x–ΔT_w cancellation is used, a safeguard follows from the crashes, and the broadband PDFs are the headline. Some steps don't match what the runs show, or what they show as of 11–12 Dec. Each item below gives what the evidence says, with its source.

### What holds

- **Lavalle as the backbone, corrected by DNS-based closures.** The oracle test supports it: the exact DNS corrections restore the wave height Lavalle loses (max h 2.10 vs DNS 2.12 vs Lavalle 1.45) (`oracle-a-posteriori.md`).
- **The OS solver and its DNS validation.** It passes the B.3 checks. Against the comb DNS at Re 80–200 the growth agrees to a median 2–3% and the phase speed to 1–1.5%, and the extracted ΔM_x, ΔT_w to 1–3% (`orr-sommerfeld.md`, gate GB).
- **DNS validation against Liu & Gollub, Denner et al. and a mesh study.** All three are done:
  - Liu & Gollub at 1.5 and 3 Hz: crests match to 0.005.
  - Denner C3: matches Denner's DNS.
  - Mesh: L14 within 0.06% of the Richardson value for flux-normalised celerity, crest L14 vs L15 0.1%.
  - Open issue: our waves are systematically 3–7% slow (Liu & Gollub, Denner C3). The \~2% inlet flux deficit explains \~1%; the rest is not resolution. C6 is worse than Dhopeshwar's run (crest u_s 12% low).
- **ΔT_w and ΔM_x are strongly anticorrelated and must be modelled together.** R(0, 0) = −0.98 on the bursts and −0.90 on the dense runs, at every lag. ΔT_w alone crashes the oracle ROM within 8 time units.
- **The safeguard follows from crashes caused by film drainage.** Every crash starts with a trough draining to a near-dry spot outside the training range. `_sg` had a clamp-corner drain-out, which `_sg2` fixes; with `_sg2`, 70 of 70 lumped broadband runs finish.
- **The broadband PDFs are reproduced.** Lumped + OS + `_sg2`, 22-case split: 0.104 ± 0.034 (5 seeds) against Lavalle 0.230. This holds with the flux-matched inlet (0.105 ± 0.031 vs 0.220).

### What needs correcting

1. **The constraints come in the other order, and they are nested.** Flat-film exactness comes first. The OS penalty linearises the corrected model about the Nusselt film, which only makes sense if the Nusselt film is a steady state of that model. Without the flat-film subtraction, the unconstrained MLPs had S(1, 1, 0, 0) ≠ 0 and spurious uniform equilibria at h ≈ 2–3 (`structured-closure.md` A.1). So flat-film exactness is a prerequisite for the OS constraint, not a parallel "physical consistency" add-on.

2. **The OS constraint is more than "correct according to linear theory". It is the ingredient that makes the closed loop work.** Five-seed ablation (12 Dec §4.8, paper runs A):

   - λ\_lin = 10 gives 0.121 against 0.232 at λ\_lin = 0, which is \~3 standard errors;
   - every OS seed beats every no-OS seed;
   - without OS the learned model is **no better than Lavalle** (0.232 vs 0.230).

   This is now a headline result, and v1's weak point 2 is settled.

3. **Which DNS were used for what.** The outline's mapping doesn't match what was done:

   | DNS set | What it is | Used for |
   | --- | --- | --- |
   | Broadband parameter space (`param_space`) | 36 open-domain runs from inlet noise, L = 800, t = 0–2000, 2D snapshots | **Training** (15, now 22, development cases; lumped target from (t, t − dt) pairs of the snapshots) and the **held-out test** (7 cases) |
   | Dense restarts | 4 restarts from broadband states, profiles every 0.01 for \~10 time units | Short a posteriori restarts; the space-time correlation study. **Not training** |
   | Bursts | 470 one-time-unit restarts from dumps of 14 training cases, profiles every 0.01 | Window-target study (no gain) and correlation study |
   | Monochromatic oracle | Re120 Ca0.01 β45, 10 Hz, restart at t = 1800 | Exact-closure oracle test; a posteriori test of learned closures (deterministic) |
   | Comb-forced DNS | 5 cases at β 45°, Re 20–200 | Validation of the OS solver and of the linear closure targets |
   | Liu & Gollub, Denner C3/C6 | Monochromatic, vs experiment | DNS validation |
   | Mesh study L13/14/15 | Oracle case, t 650–750 | DNS validation |
   | Periodic boxes | **Not run yet** | Proposed: controlled validation (section 5) |

   Only the oracle among the constant-frequency runs is an ML validation case today. The others validate the DNS or the OS solver.

4. **"A 1 × 16 tanh MLP almost perfectly predicts the two quantities" overstates it, and it predicts the wrong quantity.**

   - Separately, ΔM_x and ΔT_w reach held-out NRMSE 0.10–0.13 (R² ≈ 0.99).
   - The ROM needs their sum, which is about **twice as hard**: held-out NRMSE 0.24–0.29, with 0.56–0.67 in the β = 6.4° cases. A small residual of two large, anticorrelated terms is predicted less accurately (`mlp-heldout-eval.md`).
   - The a posteriori failures that motivate the constraints were documented with the unconstrained sum model (`ml_sum_hhx`):
     - linear growth 20–28% off where it stays linear, and twice the OS growth at Re 120–200;
     - a shifted base state and spurious equilibria;
     - net power of the wrong sign, which over-amplifies the crests.
   - The final model is also not a 1 × 16. It is a 64 × 2 tanh network on (h, q, h_x, q_x, h_xx; Re, Ca, β) with the lumped target.

   Phrase it as: "a small unconstrained network fits the individual terms well a priori and their sum less well, and when embedded in the ROM it fails in identifiable ways". The a priori ablation shown should use the final target.

5. **The space-time correlations support a local, memoryless closure. The wider stencil they suggested is an a priori gain that does not survive closed loop.**

   - What the correlations show (11 Dec §9):

     - every closure pattern travels with the waves almost unchanged (ridge correlation 0.94–1.00 over 0.5 time units);
     - the terms follow the wave slope, not the height (corr with h_x ±0.6–0.7, with h ≈ 0);
     - the local state explains R² 0.96–1.00 of ΔM_x, ΔT_w and 0.83–0.995 of S;
     - **adding the state up to two time units earlier never helps** (gain ≤ +0.001).

     That is the evidence for a non-recurrent, local closure, and the answer to "why not memory?".

   - What the neighbourhood inputs did (h, q at x ± 1, 2, 3 plus σ = 1 derivatives, "both"):

     - a priori held-out NRMSE 0.290 → 0.248, better in 7 of 7 cases;
     - but a posteriori: no gain on broadband (mean 0.156 vs 0.145, wins 8 of 18 seed–case pairs), and Re200 β6.4 roughly doubles (0.39–0.50 vs 0.09–0.18);
     - crest overshoot in the Re120 dense restarts (max h 2.3–2.9 vs DNS 1.9–2.0);
     - **not adopted** (12 Dec §4.7, §4.9).

   The final model keeps the local inputs. In the paper this is a second, independent case where a priori and a posteriori rankings disagree, which strengthens the argument for closed-loop evaluation.

6. **q_xx improves the agreement of the linear growth with OS, not "linear stability", and it is not in the final model.**

   - In the linear-coefficient analysis, a q_xx term brings the full-band OS fit from 52 to 84 of 85 cases under 10%.
   - As a network input on the base model it lowers the OS loss 2.5× and the held-out growth error by about a third, but leaves held-out NRMSE unchanged (0.290).
   - On top of "both" it is redundant and worse in 7 of 7 cases.
   - It was not ported to the ROM (12 Dec §4.6). It belongs in an ablation line or the discussion. Putting it in the final model would need a ROM port and a new round of a posteriori runs.

7. **"Way better with our oracle case" is true only for the wave amplitude and for short times.** Three-seed oracle runs (12 Dec §4.7), with h error relative to the DNS wave amplitude:

   - production 0.11 vs Lavalle 0.54 at t = 5, and 0.40 vs 0.59 at t = 20;
   - but 1.09 vs 1.07 at t = 100, and the mean over 0–100 is equal (0.69 vs 0.69).

   What is clearly better is the crest height and wave shape (max h 2.1–2.2 vs DNS 2.1 vs Lavalle 1.45). The long-time pointwise error is dominated by phase drift (learned waves 3–6% slow), which saturates any pointwise metric. The claim should be "correct amplitude and shape, accurate pointwise for \~20 time units", backed by a phase/shape split of the error.

8. **Three things are missing from the outline:**

   - The **exact-correction oracle test.** It is the strongest motivation that the closure, not the two-equation structure, limits Lavalle.
   - The **lumped target**, which is the target of the final model (section 3).
   - The **cost.** The learned ROM is \~10× slower than Lavalle (DNS/ROM CPU ratio median 30 vs 320 for Lavalle). Either speed it up (float32 or batched MLP evaluation) or state it as a limitation.

9. **The test set was used for selection.** The training split (22 cases) and the target (lumped vs ΔC) were chosen on the held-out broadband results. This remains the main methodological weakness; the periodic runs (section 5) are the natural fix.

## 2. Corrected story

**Working title (kept):** A machine-learning augmented reduced model for thin liquid films down an inclined plane

**Objective.** A reduced-order solver for falling films that is stable because it rests on a stable theoretical model (the Lavalle et al. two-equation model: conservative, hyperbolic), and accurate across the parametric regime because a DNS-trained correction removes the error of its analytical momentum closure.

**Central claim.** A local neural correction to the momentum closure of the Lavalle model, trained on the DNS residual of its momentum equation, gives a reduced-order solver that stays stable and reproduces held-out DNS statistics about twice as closely as Lavalle, across Re 20–200 and β 6.4–90°, in open domains with waves grown from inlet noise. This holds when the correction is exact for the flat film, its linear growth is constrained to Orr–Sommerfeld, and it is kept inside its training distribution at run time. Without the OS constraint the learned model is no better than Lavalle.

**The story in eight steps.**

1. **Backbone and limit.** The Lavalle model is stable and conservative but loses wave amplitude at moderate Re. Depth integration without the long-wave assumption gives an exact momentum equation with four closure terms (Appendix A). Extracted from DNS, they close the budget, and imposed in the ROM they restore the waves (oracle). The closure is the limit, not the structure.

2. **Trustworthy data.** Basilisk two-phase DNS, validated against Liu & Gollub (1994), Denner et al. (2018) and a three-level mesh study. A parameter space of 36 broadband runs (Re 10–200, Ca 0.001–0.1, β 6.4–90°), split into development, extra and held-out cases.

3. **What the data say about the closure.**

   - ΔM_x and ΔT_w cancel (−0.98), so they must be modelled together.
   - ΔD_x is negligible.
   - ΔP_x is hard to extract (it amplifies short-wave noise by 1/We).
   - All terms move with the waves, follow the wave slope, and are fixed by the local state (R² 0.96–1.00); the history adds nothing.

   So the closure should be local and instantaneous, and should target the combined residual.

4. **The target: the lumped residual** S = RHS_Lavalle(h, q) − ∂ₜq (section 3).

5. **Physical constraints, in order:**

   - flat-film exactness by construction;
   - an Orr–Sommerfeld penalty on the linearisation of the corrected model, using an OS solver validated against comb-forced DNS (Appendix B);
   - a run-time safeguard that fades the correction outside the training distribution.

   Each is tied to the failure it prevents (failure-mode table).

6. **A priori.** Held-out NRMSE about 0.27–0.29 on the lumped target, with seed spread. Ablations: inputs, the OS penalty's a priori cost, and the neighbourhood and q_xx inputs (better a priori).

7. **A posteriori, in order of increasing difficulty:**

   - linear: comb growth vs OS, 1–3% median against Lavalle's 25–44% at Re 120–200;
   - periodic travelling waves across (Re, Ca, β, k) (**new**, section 5);
   - the monochromatic oracle: amplitude, shape and short-time pointwise error, with a phase/shape split;
   - dense restarts;
   - broadband held-out statistics, with a noise floor and seed spread.

   Ablations: no OS (no better than Lavalle), ΔC vs lumped (lumped more robust), training split, neighbourhood inputs (a priori gain lost in closed loop).

8. **Discussion:**

   - a priori and a posteriori rankings disagree twice (the unconstrained sum model, the neighbourhood inputs), which is why closed-loop tests decide;
   - the remaining error sits on the fronts and ripples and travels with the waves;
   - phase drift;
   - cost;
   - limits: 2D, passive gas, Re ≤ 200 (justification to add, see v1 reply), β = 6.4° cases weakest, low-We extraction limits.

## 3. Where the lumped model fits

The lumped residual is **the target of the final closure** and sits between "what the data say" (step 3) and "the constraints" (step 5). The chain of reasoning:

1. The four extracted terms are the physics: the oracle shows which ones matter (ΔM_x + ΔT_w restores the waves), and the correlation study shows how they behave. They stay in the paper as diagnostics.

2. Modelling them separately is fragile:

   - ΔM_x and ΔT_w cancel, so their errors must also cancel;
   - ΔP_x is dominated by extraction noise in about half the cases (the in-situ four-term budget fails where S is small);
   - ΔD_x is negligible.

3. The ROM needs only one number per cell, the total correction to the q-equation. The lumped residual S = RHS_Lavalle(h, q) − ∂ₜq is exactly that number, computed from DNS h and q without extracting any term. It correlates with the four-term sum at 0.92–0.99 in 18 of 22 cases and is 10–40% smaller in rms.

4. Results against the four-term (ΔC) closure with the same constraints:

   - broadband means are similar on 4 of 5 seeds;
   - ΔC fails seed 3 (Re40 0.80, Re200 1.14) and is poor at Re200 β6.4 in every seed (0.26–0.32 vs 0.14);
   - lumped is better on the dense restarts.

   **The lumped target is chosen for robustness**, with ΔC as the ablation.

5. Its one-step ∂ₜq carries noise. Averaging the target over time windows, at fixed x (7–9 Dec) or along the waves (12 Dec gate), removes little of the model error, which is systematic and travels with the waves. One sentence or a short appendix, with the caveat that windowed models were trained at a single Δ ≈ 0.49.

## 4. Proposed JFM structure

| § | Section | Content | State in `main_v2.tex` |
| --- | --- | --- | --- |
| 1 | Introduction | kept; revise the contributions paragraph and add the grouping by method (literature notes) | keep |
| 2 | Formulation | Lavalle model; exact depth-integrated equation; closure terms; lumped residual | partly in "IBL models and closure terms"; rewrite |
| 3 | DNS | method; validation (Liu & Gollub, Denner, mesh); parameter space; data sets and roles (table of section 1, item 3) | methods exist; validation is a placeholder |
| 4 | Structure of the closure | budget; oracle; ΔM_x–ΔT_w cancellation; space-time correlations; conclusions for the model | new (oracle exists in Results) |
| 5 | The constrained learned closure | target, inputs, architecture; flat-film exactness; OS penalty and OS solver; safeguard; failure-mode table; training protocol and seeds | rewrite of "ML closure model" |
| 6 | A priori results | held-out NRMSE; input ablation; OS cost; neighbourhood, q_xx | replace current a priori section |
| 7 | A posteriori results | linear; periodic; oracle; dense; broadband; ablations | rewrite |
| 8 | Discussion | a priori vs a posteriori; remaining error; cost; limits | new |
| 9 | Conclusions |  | rewrite |
| App. A | Depth-integrated momentum equation | kept | keep |
| App. B | Orr–Sommerfeld constraint | kept; add OS–DNS validation if not in §5 | keep |
| App. C | Safeguard details; window-target study | short | new |

## 5. Periodic DNS: what to run

**Purpose.** A deterministic nonlinear test with no inlet noise and no realisation spread. The DNS and the ROM run the same periodic box from the same small perturbation to a saturated travelling wave, so the comparison is point by point. The early phase checks linear growth (temporal OS); the saturated wave checks the closure on nonlinear states. Short boxes make it cheap, and it is the standard test in the falling-film literature (travelling-wave families in Kalliadasis et al.; Martín-Linares et al. use periodic boxes). It also gives a validation set separate from the broadband test set, which fixes the selection-on-test problem (section 1, item 9).

**Quantities per run:**

- temporal growth rate before saturation (vs OS and vs the ROM);
- celerity c, h_max, h_min, wavelength-averaged q, and the profile of h and q aligned at the crest;
- the closure S along the wave (a priori on new states);
- time to saturation.

**Proposed set (\~26 runs):**

| Group | Points | Wavenumbers | Runs | Role |
| --- | --- | --- | --- | --- |
| P1: wavenumber sweeps | Re20 Ca0.01 β45; Re120 Ca0.01 β45 (oracle parameters); Re200 Ca0.01 β6.4 (weakest held-out) | k/k_c ≈ 0.15, 0.3, 0.5, 0.75 (from the OS cut-off k_c of each point): from solitary-like trains to near-sinusoidal waves | 12 | spans the travelling-wave family; near k_c the waves are weakly nonlinear and test the OS part |
| P2: parameter scan at the OS most-amplified k | the other held-out points: Re40 Ca0.04 β45, Re80 Ca0.005 β6.4, Re80 Ca0.01 β90, Re120 Ca0.02 β90; Ca at Re80 β45: 0.005, 0.02, 0.04 | k = k_max (temporal OS) | 7 | coverage of (Re, Ca, β) |
| P3: new inclination | β = 20° at Denner C3 and C6 (Re 45.1, Ca 0.025; Re 77.0, Ca 0.036) | k_max | 2 | outside the training inclinations (6.4, 45, 90); ties to the experimental validation |
| P4: extrapolation | Re 250 Ca0.01 β45; Re40 Ca0.002 β45 (low We) | k_max | 2 | labelled extrapolation |
| P5: two-wavelength boxes | Re20, Re120 β45, Re200 β6.4 at k/k_c ≈ 0.5, box = 2λ |  | 3 | secondary (subharmonic) instability and coalescence: does the ROM pick the same final state? |

**Split.** Proposal: P1 at Re 120 and P2 as **validation** (model choices made on these, with the oracle and the dense restarts); P1 at Re 20 and Re 200, P3, P4 and P5 as **test**, alongside broadband. Your call.

**Cost (estimate, to check with one smoke run).** At Re 120 β 45° the OS most-amplified wavenumber is k ≈ 0.3, so λ ≈ 21 h_N; at k/k_c = 0.15 the box is of order 50–150 h_N, against 800 for the open-domain runs. Same mesh (level 14) and a few hundred time units to saturation suggest roughly 1/10 of an open-domain run, i.e. 2–8 h on 16 cores each, \~26 runs on bala1s-b. The low-k β = 6.4° boxes are the most expensive.

**What has to be built first:**

1. A periodic Basilisk driver (none in `dns/`): periodic in x, Nusselt initial state plus one Fourier mode of amplitude \~0.01, `column_profiles.h` output every 0.1–1.
2. Periodic boundaries in `lavalle-cpp` (none yet), with the same initial state.
3. The temporal OS growth rates and k_c for the chosen points (the solver has the temporal problem, B.1).
4. A check that the saturated periodic states lie inside the safeguard envelope.

**Caveat.** Periodic waves are not the open-domain dynamics. They complement the broadband test and do not replace it. If later used as training data (12 Dec §5, idea 4), they can no longer serve as validation.

## 6. Contributions (for the end of the introduction)

1. A stable ML-augmented reduced-order solver for falling films: the Lavalle model with a local, DNS-trained correction to its momentum closure, keeping the backbone's conservation form and flux.
2. The closure target, from an exact depth-integrated momentum equation without the long-wave assumption, and the evidence for its form: the exact-correction oracle; the cancellation of momentum flux and wall shear corrections; and space-time analysis showing that the closure is set by the local wave shape, with no memory.
3. Physical constraints for the learned correction: flat-film exactness, an Orr–Sommerfeld penalty from a DNS-validated OS solver, and a run-time safeguard. The OS penalty halves the closed-loop error and is what makes the learned model better than Lavalle.
4. A posteriori evaluation on held-out DNS across Re 20–200 and β 6.4–90°: linear growth, periodic travelling waves, a monochromatic oracle, and broadband statistics over 1000 time units, with seed spread and noise floor. It includes two documented cases where a priori gains do not carry over to the closed loop.

## 7. Figures (updated)

| \# | Figure | Point | Status |
| --- | --- | --- | --- |
| 1 | Schematic and workflow | the method | schematic exists; workflow panel to make |
| 2 | Parameter space and data roles | coverage, split | `param_space.png` exists (`codes/ml-models/structured_closure/figures/`); add periodic points |
| 3 | DNS validation: Liu & Gollub, Denner C3/C6, mesh | DNS trustworthy | panels exist (`BasC/DNS/validation/*/comparison/`, `mesh_study/levels_13_14_15/`); assemble |
| 4 | OS solver vs comb DNS | OS solver trustworthy | exists in `orr-sommerfeld.md` work; refresh |
| 5 | Oracle: Lavalle vs exact corrections | closure is the limit; ΔT_w alone fails | done |
| 6 | Space-time correlations: frozen patterns, slope, memory test | local, memoryless closure | `docs/meetings/2026-12-11/xt_fig1/4/5` |
| 7 | Failure modes without constraints | why each constraint | to make |
| 8 | Linear growth vs OS: Lavalle, no OS, OS | OS penalty works | `comb_growth_mlp.png`; refresh with final model |
| 9 | A priori: held-out NRMSE per case, ablations | a priori picture | to make |
| 10 | Periodic travelling waves: c, h_max, profiles vs DNS across k and parameters | controlled nonlinear validation | **needs runs** |
| 11 | Oracle with phase/shape split | amplitude right, phase drifts | partly; split metric to compute |
| 12 | Broadband: snapshots and x–t diagrams | what the film looks like | refresh with final model |
| 13 | Broadband metrics per case: seeds, noise floor, ablations (no OS, ΔC, neighbourhood) | headline and ablations | data exist except noise floor |
| 14 | Remaining error: crest-conditioned error on fronts and ripples | what is left | to make |
| 15 | Cost | ROM value | numbers exist (`cost_table.py`) |

## 8. Still to do (goes into the gap list)

1. **Periodic DNS and ROM** (section 5): driver, ROM boundaries, \~26 runs. Longest lead time, so start first.
2. **Broadband noise floor:** Lavalle and the final model with 3–5 inlet-noise seeds per held-out case (ROM only).
3. **Phase/shape split** of the oracle and dense-restart errors (analysis only).
4. **Model selection on the validation set:** freeze the final model (lumped + OS + `_sg2`, 22-case split) from periodic, oracle and dense results, not broadband.
5. **ROM speed-up** (float32 or batched MLP), or state the cost as a limitation.
6. **Re ≤ 200 justification:** literature, with verified citations.
7. **DNS wave-speed offset (3–7% slow):** state it, give the inlet-flux part (\~1%), and decide whether to chase the rest.
8. **Denner C6:** a second forcing amplitude, or report as is.
9. **ΔP_x in-situ extraction fix:** only if ΔP_x is discussed beyond "inside the lumped target".

## 9. Decisions (12 Dec)

1. **Final model: decided.** Lumped + OS + `_sg2` on the 22-case split.
2. **Periodic runs: approved** (set and validation/test split of section 5).
3. **Neighbourhood inputs and q_xx: keep only if they improve a posteriori results.**
   > **Claude:** By that rule the neighbourhood inputs are already answered. They were tested a posteriori and lost: broadband 0.156 vs 0.145 (wins 8 of 18 seed–case pairs), Re200 β6.4 error roughly doubled, crest overshoot in the Re120 dense restarts (12 Dec §4.7, §4.9). The 3 broadband runs still open cannot change that. They go in the paper as an a priori-only gain.
   > q_xx has **not** been tested a posteriori (never ported to the ROM). A priori it changes only the linear growth (OS loss 2.5× lower), not the held-out NRMSE, so a large closed-loop gain is unlikely, but it is untested. Proposal: include base + q_xx as one row of the redone ablation (item 5). That needs the ROM port (q_xx with the same zero-sum Gaussian derivative as h_xx) plus oracle, comb, periodic and broadband runs for 3 seeds. If it does not help, it becomes a one-line negative result.
4. **Flux-matched inlet: on the back burner, no fix.**
   > **Claude:** Agreed that nothing needs fixing. The `_qin` runs show it does not change the learned-closure results (each seed's mean moves by −0.007 to +0.009, within the seed spread) or the ranking. Lavalle moves by −0.010. The case for one **sentence** in the DNS methods (not a fix) is the validation: our waves are 3–7% slow against Liu & Gollub and Denner, and a referee will ask why. The answer is partly that the level-14 inlet carries 1.7–2% less flux than nominal, so the effective Re is ~2% low; that explains ~1% of the speed gap. Stating it, and that a flux-matched ROM changes the broadband results by < 0.01, closes the question before it is asked. Headline numbers stay at q = 1.
5. **A priori ablation: redo on the final target and architecture.**
   > **Claude:** Proposed design (for your OK; GPU training is minutes per run, 3 seeds each, `%2` array):
   > - target: ΔM_x and ΔT_w separately / their sum ΔC / lumped S;
   > - inputs (lumped): (h, h_x) / (h, q, h_x, q_x) / + h_xx (final) / + q_xx / + neighbourhood ("both", from 12 Dec);
   > - architecture (lumped, final inputs): 1 × 16 / 2 × 32 / 2 × 64 (final) / 3 × 128;
   > - constraints (lumped, final inputs): none / flat-exact only / flat-exact + OS (final).
   >
   > Report held-out NRMSE and OS loss for every row. Run a posteriori only for the rows that motivate the paper's choices: constraints, target, and q_xx if ported. Several of those cells already exist (no OS, ΔC, neighbourhood, with 3–5 seeds). The missing cell flagged by the literature notes, **OS penalty without flat-film exactness**, is not well defined: OS linearises about the flat film, which is not an equilibrium without the subtraction. It should appear as an argument, not a run.

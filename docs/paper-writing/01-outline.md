# Paper 1: outline

*15 Dec 2026. Target: J. Fluid Mech. Manuscript:* `papers/thinfilm-paper-01/main_v2.tex`*. Numbers come from* `00-argument_v4.md`*; check each against its source file before drafting. Each section gets its own planning document (see the end of this file).*

**Working title:** A machine-learning augmented reduced model for thin liquid films down an inclined plane

**Central claim.** A local neural correction to the momentum closure of the Lavalle model, trained on the DNS residual of its momentum equation, gives a reduced-order solver that stays stable and reproduces held-out DNS more closely than Lavalle, at about twice Lavalle's cost. It needs three things: exactness for the flat film, linear growth constrained to Orr–Sommerfeld over the whole unstable band, and a run-time safeguard that keeps the correction inside its training distribution.

---

## 1. Introduction *(existing; revise last)*

- **Key message:** Two-equation models are stable and cheap but lose wave amplitude at moderate Re. Black-box ML models of falling films are not tested for stability or for long-time statistics in open domains. We keep the stable backbone and learn only the error of its momentum closure, under physical constraints.
- **To revise later:** group the literature by method; contributions paragraph (v4 §6); add Mohammadi et al. (2026); Re ≤ 200 justification with verified citations.
- **Figure 1:** film schematic and workflow (DNS → closure residual → constrained network → ROM → a posteriori tests).

## 2. Formulation

### 2.1 Depth-integrated two-equation model and its closure terms

- **Key message:** Depth integration of the 2D Navier–Stokes equations gives an exact mass equation and a momentum equation with four unclosed terms: momentum flux M_x, pressure P_x, wall shear T_w and streamwise diffusion D_x. Any two-equation model is a choice of closures for these four.
- **Content:** assumptions (2D, incompressible, passive gas, no long-wave truncation; interfacial shear dropped at O(ε²); Re ≤ 200 justification); the generic equation; the four terms; derivation in Appendix A.

### 2.2 The Lavalle et al. model

- **Key message:** The Lavalle model is first-order consistent, Galilean invariant, conservative and hyperbolic, with a good neutral curve. Its weakness is nonlinear wave amplitude, which comes from its closures.
- **Content:** why this backbone (Richard et al. 2019); the closures named in one paragraph (derivations in Appendix A); final equations; its known amplitude deficit.

### 2.3 The ML-augmented model

- **Key message:** The correction enters as a single source term S in the momentum equation. The mass equation, the conservative flux and the hyperbolic structure of Lavalle are unchanged.
- **Content:** augmented equations, ∂ₜq = RHS_Lav + S; the two possible targets, the four-term correction ΔC and the lumped residual S = ∂ₜq − RHS_Lav(h, q) (choice made in §4.1; continuous definition, evaluated with the discrete ROM operator in §4.2); S as a function of the local state and (Re, Ca, β); why we correct the closure rather than learn the whole operator.

### 2.4 Linear stability of the Lavalle and augmented models

- **Key message:** Linearised about the Nusselt film, the augmented model has a dispersion relation set by the derivatives of S at the flat state. It can be compared directly with Orr–Sommerfeld, but only if the flat film is an exact steady state of the corrected model.
- **Content:** Lavalle dispersion relation; linearised augmented model; long-wave limit; flat-film exactness as a precondition; Lavalle's growth error against OS; the comparison with OS made over the whole unstable band (0.05–0.95 ω_c). Theory only: trained-model results are in §5.2.1.
- **Figure 2:** temporal growth rate and phase speed vs k, Lavalle and OS, at Re 20, 120, 200 (Ca 0.01, β 45°); inset: Lavalle/OS maximum growth vs δ_lin over all 85 points.

## 3. Numerical methods

### 3.1 DNS with CLS-VOF in Basilisk C

- **Key message:** The DNS are resolved, agree with experiment, and cover Re 10–200, Ca 0.001–0.1, β 6.4–90° with physically realisable fluids.
- **Content:** governing equations, CLS-VOF, surface tension; domain (800 × 6 h_N) and boundaries; broadband inlet forcing (Chang et al.; 28 Hz cut-off, M = 1000, 2.5 % rms); parameter space from glycerol–water realisability.

#### 3.1.1 Mesh convergence

- **Key message:** Level 14 is converged: flux-normalised celerity within 0.06 % of the Richardson value; crest L14 vs L15 within 0.1 %.
- **Content:** oracle-case L13/14/15 study; L = 800 L14/L15 study. The L14/L15 phase difference is reused in §5.2.3 as the DNS's own phase floor.

#### 3.1.2 Experimental validation

- **Key message:** The solver reproduces Liu & Gollub (1994) and Denner et al. (2018). Open-domain waves are 3–7 % slow; about 1 % is the inlet flux deficit, and the periodic boxes (no inlet) match OS speed to 1 %.
- **Content:** Liu & Gollub at 1.5, 3 and 4.5 Hz (crests within 0.005 at 1.5 and 3 Hz; 1–3 % in λ and c at 4.5 Hz); Denner C3 (C6 left out); wave-speed sentence. Brief.
- **Figure 3:** DNS validation (Liu & Gollub, Denner C3, mesh).

#### 3.1.3 DNS sets and their roles

- **Key message:** Each DNS set has one job: broadband runs train and test, periodic boxes validate and test, comb runs check the OS solver, the monochromatic run is the oracle test, dense restarts and bursts serve the closure analysis.
- **Content:** one table: broadband parameter space (36 runs: 22 development, 7 held-out test, rest extra); periodic boxes (26: 11 validation, 15 test); dense restarts (4); bursts (470); monochromatic oracle (Re120 Ca0.01 β45, 10 Hz); comb-forced (5); validation and mesh runs.
- **Figure 4:** parameter space with training, held-out and periodic points; x–t panel of one broadband DNS run (inlet noise growing into waves).

### 3.2 Orr–Sommerfeld solver

- **Key message:** The OS solver is accurate enough to be a training constraint: growth within a median 2–3 % and phase speed within 1–1.5 % of the comb DNS; speed within 1 % of the periodic DNS in 24 of 26 boxes.
- **Content:** formulation (details in Appendix B); comb validation; periodic validation (growth 0.92–0.975 of OS in most boxes; low ratios explained).
- **Figure 5:** OS vs comb DNS, with a panel of periodic DNS growth and speed vs OS.

### 3.3 Reduced-order solver

- **Key message:** The augmented model is solved with Lavalle's finite-volume scheme in the Noble–Vila augmented formulation; the network adds a source term evaluated per cell from filtered local derivatives.
- **Content:** Noble–Vila augmented variable for capillarity and the resulting hyperbolic system; the finite-volume scheme; how the ML source term enters (where in the update, which inputs, zero-sum Gaussian derivatives for h_x, q_x, h_xx matched to training); open (inlet noise, 28 Hz cut-off) and periodic boundaries; double precision for results, `fast_mlp` for the cost figure (one sentence).

## 4. The learned closure

### 4.1 What the DNS say about the closure

- **Key message:** The closure, not the model structure, limits Lavalle. The corrections are local, instantaneous and strongly coupled, so we learn one local, memoryless correction to their combined effect.
- **Content, in order:**
  1. Budget check: the extracted terms close the momentum equation.
  2. Exact-correction oracle: the DNS corrections, imposed in the ROM, restore the wave height (max h 2.10 vs DNS 2.12 vs Lavalle 1.45).
  3. Cancellation: ΔM_x and ΔT_w anticorrelated at R = −0.98 (bursts), −0.90 (dense runs); ΔT_w alone crashes the ROM within 8 time units. ΔD_x negligible. ΔP_x not reliably extractable (one sentence).
  4. Space-time correlations: terms travel with the waves (ridge correlation 0.94–1.00), follow the slope rather than the height; the local state explains R² 0.96–1.00 of ΔM_x, ΔT_w and 0.83–0.995 of S; two time units of history add ≤ 0.001.
  5. Consequence: a local, instantaneous model of the lumped residual S (correlates with the four-term sum at 0.92–0.99 in 18 of 22 cases). ΔC is an ablation.
- **Figures 6–8:** closure terms across a solitary wave, with panels showing why ΔP_x is left out; exact-correction oracle (including all four terms); space-time correlations.

### 4.2 Target, inputs and network

- **Key message:** A 2 × 64 tanh network maps (h, q, h_x, q_x, h_xx; Re, Ca, β) to S. The target needs only DNS h and q, no term extraction.
- **Content:** target from (t, t − dt) snapshot pairs; derivative filters (σ = 0.5) matched between training and ROM; normalisation; architecture; window-target study in one sentence (Appendix C).

### 4.3 Physical constraints

- **Key message:** Each constraint prevents a failure observed without it. They are nested: the OS penalty needs flat-film exactness, and the closed loop needs the safeguard.
- **Content:**
  1. *Flat-film exactness* by construction. Without it: spurious uniform equilibria at h ≈ 2–3.
  2. *OS penalty* on the linearised corrected model over the whole unstable band (0.05–0.95 ω\_c, 30 points per case). Penalising only the forced band left near-cut-off growth 1.7–1.9× too fast (§5.2.1).
  3. *Run-time safeguard* (`_sg2`): fades the correction outside the training range; motivated by crashes that all start with a trough draining to a near-dry spot. Details in Appendix C.
- **Figure 9:** failure modes without each constraint. **Table 1:** constraint → failure it prevents → evidence.

### 4.4 Training and model selection

- **Key message:** Choices are made on the periodic validation subset; the periodic test subset and the broadband held-out cases are reported once.
- **Content:** loss (data + λ\_lin × OS), λ\_lin = 10, optimiser, 5 seeds; seed rule (lowest periodic validation growth error → seed 0); every table also gives the 5-seed mean ± sd; choices made before the validation set existed (22-case split, lumped target).

## 5. Results

### 5.1 A priori assessment and ablation

- **Key message:** h_xx and the constraints matter, capacity beyond 2 × 64 adds nothing, and the best a priori model is not the best in the closed loop.
- **Content:** held-out NRMSE 0.276 ± 0.007; ablation over inputs, network size and constraints (3 seeds); separate-target rows on their own scale. A priori, the constraints change NRMSE little (0.31 vs 0.28); their effect shows a posteriori (§5.2.5).
- **Figure 10:** a priori ablation. **Table 2:** a priori ablation (separate from the a posteriori Table 3).

### 5.2 A posteriori comparisons *(increasing difficulty)*

#### 5.2.1 Linear growth

- **Key message:** The OS penalty fixes the linear dynamics across the band, including near cut-off, where Lavalle and the narrow-band model fail.
- **Content:** comb growth vs OS (median 0.11–0.16 vs Lavalle 0.27–0.36); periodic growth near cut-off (−9 to −12 % vs +75 to +94 % with the old band); band trade-off (old band: better comb median, worse maximum).
- **Figure 11:** growth vs k/k_c for Lavalle, no OS, old band, full band; comb and periodic.

#### 5.2.2 Periodic travelling waves

- **Key message:** In periodic boxes the learned model is about ten times closer than Lavalle on linear growth and several times closer on crest height and profile; speed does not discriminate closures.
- **Content:** validation/test table (growth 0.044/0.039 vs 0.37/0.38; crest 0.049/0.023 vs 0.17/0.13; profile 0.087/0.075 vs 0.19/0.17); 5-seed values; crest-aligned profiles; extrapolation boxes (Re250, β20°); two-wave boxes only in §6.5.
- **Figure 12:** crest-aligned h, q profiles; growth and h_max across k and parameters.

#### 5.2.3 Monochromatic oracle

- **Key message:** The learned model's wave shape is as close to the DNS as that of the exact corrections; its long-time pointwise error is mostly phase, of the size of the DNS's own L14/L15 phase difference.
- **Content:** pointwise vs per-wavelength aligned error at t = 10, 20, 50, 100 (Lavalle, exact corrections as reference, final model); crest height to t = 50; L14/L15 floor (0.85–0.92 pointwise, 0.19–0.24 aligned).
- **Figure 13:** error vs time, pointwise and aligned, with the L14/L15 band.

#### 5.2.4 Broadband held-out statistics

- **Key message:** On seven held-out open-domain cases the learned model halves Lavalle's error in wave statistics (PDF distance 0.115 vs 0.230), far above the inlet-noise floor.
- **Content:** per-case PDF distance, seed 0 and 5-seed spread (0.128 ± 0.046; 0.093 ± 0.018 without Re120 β90); noise floor (sd 0.006); snapshots and x–t diagrams; dense restarts as a short-time check (one paragraph).
- **Figures 14–15, Table 3b:** snapshots and x–t diagrams; per-case PDF distance with seed spread and noise floor, plus Chang-style downstream crest height, substrate, spacing and speed; per-case wave-statistics table.

#### 5.2.5 A posteriori ablation

- **Key message:** Without the OS penalty the model keeps about half its broadband gain and its linear growth is no better than Lavalle's; wider inputs that win a priori lose in the closed loop.
- **Content:** final, old band, ΔC, + q_xx, "both", flat-exact only, Lavalle; broadband and periodic growth.
- **Table 3:** a posteriori ablation.

## 6. Discussion

- **Key message:** Closed-loop tests, not a priori scores, decide the model. The remaining error sits on fronts and ripples, the main uncertainty is the training seed, and the model costs about twice Lavalle and two orders of magnitude less than DNS.
- 6.1 A priori vs a posteriori: the two disagreements (unconstrained sum model; wider inputs).
- 6.2 Remaining error: crest-conditioned error on fronts and ripples (Figure 16: (a) a priori closure error, (b) a posteriori broadband h error).
- 6.3 Uncertainty: seed spread (sd 0.046) vs noise floor (sd 0.006); phase as a metric for wave trains.
- 6.4 Cost: 0.76–0.83 h per broadband case vs 0.36–0.39 h Lavalle vs 336–1225 CPU h DNS (Figure 17).
- 6.5 Limitations: OS band trade-off; merging too fast at higher Re; seed sensitivity at Re120 β90; extrapolation; reliance on the safeguard (activity 0.1–0.2 % of cell-time for seeds 0–2); scope (2D, passive gas, Re ≤ 200). Figure 18: two-wave box-mode history; Re120 β90 seed 3/4 profiles.

## 7. Conclusions

- **Key message:** the central claim, the three constraints, and what is still open (merging, seed robustness, 3D).

## Appendices

- **A.** Depth-integrated momentum equation without the long-wave assumption *(exists)*.
- **B.** Orr–Sommerfeld problem, linearised augmented model and the penalty *(exists; add OS–DNS details)*.
- **C.** Safeguard details and activity; window-target study; single-precision network evaluation *(new, short)*.

---

## Figures

| \# | Figure | Section | Status |
| --- | --- | --- | --- |
| 1 | Schematic and workflow | 1 | schematic exists; workflow to make |
| 2 | Lavalle vs OS dispersion | 2.4 | to make |
| 3 | DNS validation (Liu & Gollub, Denner C3, mesh) | 3.1.2 | panels exist |
| 4 | Parameter space and data roles | 3.1.3 | exists; add periodic points |
| 5 | OS vs comb and periodic DNS | 3.2 | comb exists (refresh); periodic panel to make |
| 6 | Closure terms across a solitary wave; ΔP_x unreliability panels | 4.1 | redo (+ convention, S); ΔP_x panels to make |
| 7 | Exact-correction oracle | 4.1 | done |
| 8 | Space-time correlations | 4.1 | meeting figures exist |
| 9 | Failure modes without constraints | 4.3 | to make |
| 10 | A priori ablation | 5.1 | to make |
| 11 | Linear growth vs k/k_c | 5.2.1 | comb exists; periodic to make |
| 12 | Periodic travelling waves | 5.2.2 | draft |
| 13 | Oracle shape and phase | 5.2.3 | to make |
| 14 | Broadband snapshots and x–t | 5.2.4 | refresh with seed 0 |
| 15 | Broadband per-case metrics; downstream evolution (Chang-style) | 5.2.4 | PDF panel data complete; x-binned analysis to add |
| 16 | Remaining error on fronts and ripples: (a) a priori e_Sθ, (b) a posteriori h error, crest-conditioned | 6.2 | (a) exists, (b) to make |
| 17 | Cost | 6.4 | made |
| 18 | Limitations: merging and Re120 β90 | 6.5 | to make |

## Decisions (15 Dec)

1. Denner C6 is left out of the paper; validation uses Liu & Gollub and Denner C3.
2. Two ablation tables: a priori (Table 2) and a posteriori (Table 3).
3. All 18 figures are kept; no merging.
4. The 12 Dec run plan is renamed `periodic-sims-plan.md` (may move to `docs/plans/`).

## Section planning documents (next)

Each lists paragraphs, the claim of each, its numbers with source file, and its figures:

- `02-formulation.md` (§2)
- `03-numerical-methods.md` (§3)
- `04-learned-closure.md` (§4)
- `05-results.md` (§5)
- `06-discussion-conclusions.md` (§6–7)

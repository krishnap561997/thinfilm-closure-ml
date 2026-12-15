# §2 Formulation: section plan

*15 Dec 2026. Follows `01-outline.md` §2. For each subsection: key message, paragraphs (claim of each), equations, numbers with source, figures, and what to change in `main_v2.tex` (§"Integral Boundary Layer models...", lines 447–711; Appendices A, B). Decisions are listed at the end; none open.*

**Role of §2 in the paper.** It defines the object we correct (the exact depth-integrated momentum equation and its four closures), the backbone (Lavalle), where the correction enters (one source term S), and the linear theory that makes the OS constraint over the whole unstable band possible. It contains no DNS or ML results; every claim is either derived or cited.

**Notation (decided).** ∂ₜq = RHS_Lav(h, q) + S, with S = −ΔM_x − ΔT_w + ΔP_x + ΔD_x = ∂ₜq − RHS_Lav: S is what Lavalle is missing. The code uses the opposite sign (ROM adds −S); the mapping goes in the repo docs, not the paper.

---

## 2.1 Depth-integrated two-equation model and its closure terms

**Key message.** Depth integration of the 2D Navier–Stokes equations gives an exact mass equation and a momentum equation with four unclosed terms (M_x, P_x, T_w, D_x). Any two-equation model is a choice of closures for these four.

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | Two variables, h and q, carry the film. | Nusselt scaling (h_N, u_N); Re, Ca, β, We = Re Ca, Λ = 3 (passive gas). Define h, q = ∫u dz. |
| 2 | Assumptions. | 2D, incompressible, Newtonian liquid, passive gas (uniform gas pressure, no gas shear), no long-wave truncation. The interfacial shear rate ∂_z u\|_h is O(ε²) and dropped; it is the only term not kept. **Re ≤ 200:** why 2D and laminar hold in this range (onset of 3D instabilities of solitary waves and of turbulent structures at higher Re), with verified citations to find. |
| 3 | The exact equations. | Mass equation; momentum equation with M_x, P_x, T_w, D_x labelled (the colour-boxed Eq. in the draft). |
| 4 | What each term needs. | M_x: the profile shape (O(ε)); T_w: the wall shear (O(1)); P_x: capillary and hydrostatic parts known in h, plus interfacial normal stress and non-hydrostatic pressure (O(ε²)–O(ε⁴)); D_x: the interfacial velocity (O(ε²)). Derivation and the order table in Appendix A. |
| 5 | Closing = choosing a profile. | Semi-parabolic profile → Shkadov; first-order expansion about it → Lavalle (bridge to 2.2). |

- **Table (optional):** the four terms, their formal order, Lavalle's closure, and what the present work does with each (the draft's Appendix A table, referenced). Update its last column: the lumped target corrects all four together (it currently says "learned in Σ_ML" for M_x, T_w only).
- **Changes to the draft:** mostly kept. Drop "Let's start with"; gather the assumptions into one paragraph; add the Re ≤ 200 sentences.

## 2.2 The Lavalle et al. model

**Key message.** The Lavalle model is first-order consistent, Galilean invariant, conservative and hyperbolic, and exact at threshold and in the long-wave limit. Its weakness is the amplitude of nonlinear waves, which comes from its closures.

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | Why this backbone. | Richard et al. (2019): MIME family, Galilean invariant, energy equation, good neutral curve; nonlinear amplitude limited. |
| 2 | The closures, in one paragraph. | One sentence per term naming Lavalle's closure (Shkadov flux with q⁽⁰⁾ = Λh³/3; capillary + hydrostatic pressure with the q_xx/Re dissipative part; first-order wall shear; q_xx/Re diffusion). **Equations and term-by-term derivation in Appendix A (decided).** |
| 3 | The final model. | Lavalle equations in conservative form: flux q²/h + 2Λ²h⁵/225 + cosβ h²/(2Fr²); source (Λh − 3q/h²)/Re + h h_xxx/We + 2q_xx/Re. Define RHS_Lav(h, q). |
| 4 | Structure we keep. | Hyperbolic flux with eigenvalues q/h ± √P′(h); capillarity in Noble–Vila form (numerics in §3.3). |
| 5 | Its known limit. | Under-predicts wave amplitude at moderate Re (Richard et al. 2019; Kalliadasis et al. book). Our own evidence comes later: oracle max h 1.45 vs DNS 2.12 (§4.1). |

- **Changes to the draft:** move the numbered list of closures (draft lines 493–565) and the flux-combination step into Appendix A ("Reduction to existing models" already has most of it). Remove the "FURTHER TEXT ON AUGMENTED VARIABLE" placeholder (goes to §3.3).

## 2.3 The ML-augmented model

**Key message.** The correction enters as one source term S in the momentum equation. The mass equation, the conservative flux and the hyperbolic structure of Lavalle are unchanged.

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | Decomposition. | C_DNS = C_Lav + ΔC for each of the four terms (draft Eqs. delta_M ... delta_D). |
| 2 | The augmented model. | ∂ₜh + ∂ₓq = 0; ∂ₜq = RHS_Lav(h, q) + S, with S = −ΔM_x − ΔT_w + ΔP_x + ΔD_x. Mass is conserved exactly; S is a source, so the flux and characteristic speeds are Lavalle's. |
| 3 | Two ways to obtain S from DNS. | (a) Four-term: extract each ΔC from the 2D fields and sum (ΔC target). (b) Lumped: S = ∂ₜq − RHS_Lav(h, q) evaluated on DNS h, q (only h, q and ∂ₜq needed); it also absorbs the interfacial shear and anything else the four terms miss. The choice is made from the data in §4.1. S is defined here with the continuous RHS_Lav; how it is evaluated in practice (with the solver's discrete operator) is stated in §4.2 (see "Continuous definition, discrete evaluation" below). |
| 4 | What S depends on. | S = S_θ(local state; Re, Ca, β). The local state (h, q, h_x, q_x, h_xx) is chosen in §4.1–4.2; here we state only that S depends on local quantities, not on history. |
| 5 | Why correct the closure, not learn the operator. | Keeps conservation, flux, hyperbolicity and the exact long-wave limit of the backbone; the network only learns a residual that vanishes for the Nusselt film (link to 2.4). Contrast with learned evolution operators (Martin-Linares et al. 2023): one sentence, details in the introduction. |

- **Changes to the draft:** "Evaluation of closure terms from DNS" (draft lines 579–683) splits: the *definitions* (ΔC, S) stay here; the *extraction procedure* (Savitzky–Golay, wall-shear stencil, interfacial velocity) moves to §4.1. The "Learned quantity" paragraph (Σ_ML = ΔM_x + ΔT_w, line 716 on) is out of date and is replaced by the lumped S. All of S_ML, Σ_ML in the draft become S with the sign above.
- **Figure:** none (Figure 1 covers the workflow).

### Continuous definition, discrete evaluation (decided; reasoning for §4.2)

**What we do.** S is defined in §2.3 with the continuous RHS_Lav. In training, the lumped target is evaluated with the ROM's own discrete operator (MUSCL–minmod reconstruction, Rusanov flux, Noble–Vila capillarity, dx = 0.2), so S = ∂ₜq_DNS − RHS_ROM(h_DNS, q_DNS) on the ROM grid.

**Why.**
1. *The target is what the closed loop needs.* The ROM advances q with RHS_ROM + S. A network that matched the discrete target exactly would make the ROM's ∂ₜq equal the DNS's on DNS states at the ROM resolution. With the continuous RHS it would leave the scheme's truncation error and numerical diffusion uncorrected.
2. *Training and use are consistent.* A closure trained against one operator and run with another sees a different residual in use than in training. This train/use inconsistency is a known source of a priori/a posteriori disagreement in learned turbulence closures.
3. *The physics is still continuous.* §2 and the linear theory use the continuous model. In the linear regime the discrete and continuous models agree closely: the ROM reproduces analytic linearised Lavalle mode by mode to about 1 % in the middle of the band (`docs/results/orr-sommerfeld.md`), and the augmented model's comb growth matches its continuous dispersion relation to 3–5 % (median, Re 120 and 200). So the continuous OS penalty and the discrete target do not conflict where the penalty acts.
4. *The discretisation part is small, not zero.* State that we do not separate it from the physical closure error. (Optional check, not needed for the argument: run the final model at dx = 0.1 on one held-out case.)

**Consequence (limitation, §6.5).** The closure is tied to the ROM grid and scheme. A different dx or flux needs retraining, or at least a check.

**Precedents (existence, title, first author and year verified 15 Dec with the reference-lookup tool; the claim each supports is from memory and must be checked against the paper before it enters `ref.bib`).**

| Paper | DOI | What it supports |
| --- | --- | --- |
| Beck, Flad & Munz (2019), *Deep neural networks for data-driven LES closure models*, J. Comput. Phys. | 10.1016/j.jcp.2019.108910 | "Perfect LES": the closure target is defined with the LES discretisation operator, so it includes the discretisation effects; training targets consistent with the solver. Closest precedent. |
| Bar-Sinai, Hoyer, Hickey & Brenner (2019), *Learning data-driven discretizations for PDEs*, PNAS | 10.1073/pnas.1814058116 | Learned coefficients that make a coarse discretisation reproduce fine solutions: the learned part absorbs discretisation error by design. |
| Kochkov, Smith, Alieva, Wang, Brenner & Hoyer (2021), *Machine learning–accelerated computational fluid dynamics*, PNAS | 10.1073/pnas.2101784118 | Learned correction of a coarse-grid solver, trained with that solver; correction tied to the grid and scheme. |
| Um, Brand, Fei, Holl & Thuerey (2020), *Solver-in-the-Loop*, NeurIPS (arXiv 2007.00016) | 10.48550/arxiv.2007.00016 | Corrections learned together with the specific numerical solver they run in outperform corrections learned without it. |
| List, Chen & Thuerey (2022), *Learned turbulence modelling with differentiable fluid solvers*, J. Fluid Mech. | 10.1017/jfm.2022.738 | JFM precedent: learned closure trained inside the discrete solver, compensating its numerical errors. |
| Sirignano, MacArt & Freund (2020), *DPM: A deep learning PDE augmentation method with application to LES*, J. Comput. Phys. | 10.1016/j.jcp.2020.109811 | Closure trained embedded in the discretised PDE. |
| Duraisamy (2021), *Perspectives on ML-augmented RANS and LES models of turbulence*, Phys. Rev. Fluids | 10.1103/physrevfluids.6.050504 | Consistency between the training environment and the solver in which the model is used. |
| Taghizadeh, Witherden & Girimaji (2020), *Turbulence closure modeling with data-driven techniques: physical compatibility and consistency considerations*, New J. Phys. | 10.1088/1367-2630/abadb3 | Same consistency argument; a closure must be compatible with the numerical setting it is used in. |

Difference to state honestly: most of these train *through* the solver (differentiable, a posteriori). We train a priori on a target computed with the solver's operator, which gives the same consistency for the one-step residual but not for trajectories.

## 2.4 Linear stability of the Lavalle and augmented models

**Key message.** Linearised about the Nusselt film, the augmented model has a dispersion relation F_Lav + F_S = 0, where F_S is set by four derivatives of S at the flat state. It can be compared directly with Orr–Sommerfeld over the whole unstable band, but only if the flat film is an exact steady state of the corrected model.

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | Normal modes. | h = 1 + η, q = 1 + ξ, ∝ exp[i(kx − ωt)]; mass gives ξ = (ω/k)η. |
| 2 | Lavalle's dispersion relation. | F_Lav(k, ω) (quartic in k, quadratic in ω; draft Eq. disp_lavalle). |
| 3 | How Lavalle compares with OS across the band. | Exact at threshold and as k → 0 (D = 1.2 Re − cot β, Benney). Away from k → 0 it errs, and the sign depends on δ_lin: maximum growth 7–18 % too high for δ_lin < 5, too low at large δ_lin (39 % low at the OS k_max for the oracle case), crossover near δ_lin ≈ 10; k_max up to 2.4× too small (median 1.35); cut-off close to OS (0.96–1.27); phase speed within 3 %. Source: `docs/results/orr-sommerfeld.md`. |
| 4 | Flat-film exactness is a precondition. | If S(h, h³, 0, 0, 0) ≠ 0, the Nusselt film is not a steady state; the linearisation has a constant term and a slope e along the uniform films that shifts the kinematic speed to 3 − e/(3/Re + a). Linearising about the Nusselt film only makes sense if S vanishes on it (construction in §4.3). |
| 5 | The augmented relation. | With flat exactness, ∂S/∂h = −3 ∂S/∂q at the flat state, so S linearises to four coefficients (a, b, c, d), the derivatives with respect to (q, h_x, q_x, h_xx). F_S = a(ω − 3k) + G_f(k)(ibk² + icωk − dk³), with G_f the Gaussian filter transfer function. No constant term, no η-only term: kinematic speed unchanged for any weights. (Signs of a–d to be rewritten for the +S convention.) |
| 6 | Long-wave limit. | D_aug = (18/5 − 3 cot β/Re − b − 3c)/(3/Re + a); equals the OS/Benney value when a = b = c = 0. The correction must not spoil Lavalle's exact long-wave limit, so the penalty includes r_D. |
| 7 | What this enables: a constraint over the whole unstable band. | The coefficients are derivatives of the network at one state per parameter point (automatic differentiation), so the mismatch between F = 0 and the OS branch is a differentiable penalty. It is imposed **over the whole unstable band, ω from 0.05 to 0.95 ω_c, 30 points per parameter point**, plus the long-wave coefficient. Details of the residual and its scaling in Appendix B; the penalty in the loss in §4.3. |
| 8 | Why the whole band, and what four coefficients can do. | Four coefficients cannot match OS exactly everywhere: a direct fit of (a, b, c, d) gets the growth error below 10 % at all 85 parameter points over the forced band, but at only 52 of 85 over the whole band (draft App. B, from the earlier analysis; re-check). The penalty therefore balances the band. We still penalise the whole band, because the growth near cut-off matters: penalised over the forced band only (ω ≤ min(2 ω_max, 0.95 ω_c)), the trained model grew 1.7–1.9× too fast near cut-off; over the whole band it is within −9 to −12 % (result in §5.2.1). One sentence here, pointing forward. |

- **Main text vs appendix:** main text gives ¶1–8 with F_Lav, F_S, D_aug and the band; the OS problem, the Newton residual δk_j, its scaling and the full form of the penalty stay in Appendix B.
- **Figure 2 (decided):** temporal growth rate ω_i(k) and phase speed c_r(k), Lavalle vs OS, at Re 20, 120 and 200 (Ca 0.01, β 45°; δ_lin 4.4, 36.7, 64.5). Inset: Lavalle/OS maximum-growth ratio against δ_lin over all 85 parameter points. Same cases as the comb DNS and ROM linear tests, so Figures 5 and 11 reuse them. Data: OS solver and analytic Lavalle; script to write under `scripts/figures/paper1/`.
- **Changes to the draft:**
  - The empty subsection "Linear stability analysis of the ML-augmented model" (line 1553) is replaced by this.
  - Appendix B "Linearised augmented reduced-order model": Σ_ML → S with the + sign; **delete** the structured-closure (κ, Φ) coefficients (decided).
  - Appendix B "The penalty": change to the whole band, **J = 30 points over 0.05 ω_c ≤ ω ≤ 0.95 ω_c** (`os_dispersion_full.json`). Rewrite the last paragraph, which currently argues *for* restricting the band ("The penalty is therefore restricted to the band above, and growth-rate errors of up to 30 % remain at the high-frequency end"), into ¶8 above: the four-coefficient limit, why we use the whole band anyway, and the result. Update the high-frequency comb numbers to the full-band model.
  - Appendix B "Hyperbolicity of the structured closure" and the paragraph "Additional structure: a hyperbolic closure and an energy penalty" (line 1440): **delete** (decided).
  - Search the draft for every other mention of the band (e.g. §"Orr–Sommerfeld constraint", line 1351, and the comb-growth figure caption) and make them say "whole unstable band".

---

## Numbers used in §2 and their sources

| Number | Value | Source |
| --- | --- | --- |
| Lavalle vs OS max growth, δ_lin < 5 | 1.07–1.18 | `docs/results/orr-sommerfeld.md` |
| Lavalle growth at OS k_max, oracle case | 39 % low | same |
| Lavalle over/under crossover | δ_lin ≈ 10 | same |
| Lavalle k_max vs OS | up to 2.4× smaller, median 1.35 | same |
| Lavalle k_c vs OS | 0.96–1.27 | same |
| Lavalle c_r vs OS (k 0.04–0.5) | within 3 % | same |
| ROM vs analytic linearised Lavalle | ~1 % mode by mode, mid-band | same |
| Augmented ROM vs its continuous dispersion (comb) | 3–5 % median, Re 120, 200 | draft App. B |
| Four-coefficient fit, < 10 % growth error | 85/85 forced band; 52/85 whole band | draft App. B (re-check) |
| OS band | 0.05–0.95 ω_c, 30 points | `00-argument_v4.md` §2 step 5 |
| Near-cut-off growth, forced band / whole band | 1.7–1.9× / −9 to −12 % | `00-argument_v4.md` §2 step 5 |
| Oracle max h, Lavalle / DNS | 1.45 / 2.12 | `docs/results/oracle-a-posteriori.md` |

## Decisions (15 Dec)

1. **Q1:** +S convention (∂ₜq = RHS_Lav + S).
2. **Q2:** S defined continuous in §2.3, evaluated with the discrete ROM operator (§4.2); grid and scheme dependence is a limitation. Reasoning and precedents above.
3. **Q3:** all Lavalle derivations in Appendix A; main text gives the final model.
4. **Q4:** structured closure, its hyperbolicity subsection and the energy-penalty paragraph are deleted.
5. **Q6:** Re ≤ 200 justification in the §2.1 assumptions paragraph.
6. **Q5:** Figure 2 shows Re 20, 120, 200 (Ca 0.01, β 45°) with the 85-point inset.

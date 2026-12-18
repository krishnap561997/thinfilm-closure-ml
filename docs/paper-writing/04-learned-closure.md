# §4 The learned closure: section plan

*15 Dec 2026. Follows* `01-outline.md` *§4. For each subsection: key message, paragraphs (claim of each), numbers with source, figures, and what to change in* `main_v2.tex` *(§"Evaluation of closure terms from DNS", lines 579–711; §"Machine-learning closure model", lines 713–846; the constraint paragraphs at lines 1250–1460). Open questions are at the end.*

**Role of §4 in the paper.** It defines the model completely before any result: what the DNS say the closure should look like (4.1), what is learned from what (4.2), the three constraints and the failure each prevents (4.3), and how the model and seed are chosen (4.4). §5 then only reports.

**Notation (from §2).** ∂ₜq = RHS_Lav + S, S = −ΔM_x − ΔT_w + ΔP_x + ΔD_x = ∂ₜq − RHS_Lav.

**Sources.** `docs/results/budget-check.md`, `docs/results/oracle-a-posteriori.md`, `docs/results/mesh-sensitivity.md`, `docs/explainers/2026-12-11-closure-spacetime-correlations-explainer.md` §9, `docs/explainers/2026-12-12-using-the-correlations-explainer.md` §3, `docs/explainers/2026-12-07-lumped-residual-burst-explainer.md` §1–3, §7.1, §8.4–8.8, `docs/results/structured-closure.md` A.1, `docs/explainers/2026-12-14-full-band-os-constraint-explainer.md`, `ml/structured_closure/train.py`, `00-argument_v4.md` §1, §3.

---

## 4.1 What the DNS say about the closure

**Key message.** The closure, not the model structure, limits Lavalle. The corrections are local, instantaneous and strongly coupled, so we learn one local, memoryless model of their combined effect, the lumped residual S.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Extraction (moved here from draft §"Evaluation of closure terms"). | h, q, ∫u² dz, ∫∂ₓp dz by column integration of α-weighted cell values; x-derivatives by Savitzky–Golay; wall shear by a one-sided four-point stencil; interfacial velocity by interpolation across the interface cell. ∂ₜq from the (t, t − dt) pair stored with each snapshot. Keep short; stencil coefficients can go to Appendix A or C. |
| 2 | The budget closes. | C_Lav + ΔC = C_DNS to machine precision. On the ROM grid, at 1 h_N smoothing, the remainder after the four terms is ≤ 4.5 % of ∂ₜq in 19 of 22 cases (oracle case 0.04 of the Lavalle misfit, correlation 0.999). Three low-We cases do not close (Re10 Ca0.01 β45 16 %, Re80 Ca0.005 β6.4 9 %, Re20 Ca0.01 β45 7 %), at the snapshots where the mass equation also fails: the one-step ∂ₜ is noisy there, not the closure. **State openly (decided):** two of these, Re80 Ca0.005 β6.4 and Re20 Ca0.01 β45, are held-out test cases, so their a priori scores (§5.1) are measured against a noisy target; repeat this in §5.1. |
| 3 | Exact-correction oracle: the closure is the limit. | Monochromatic Re120 Ca0.01 β45 restart, ROM driven by the DNS corrections ΔC(x, t) (open loop). Lavalle loses the wave within 5 time units (h error 0.54 of std h_DNS; max h 1.45 vs DNS 2.12). ΔM_x + ΔT_w restores it (max h 2.10) and stays stable for 100 time units (error 0.15–0.20 from 5 to 50). So the backbone can carry the right waves if its momentum closure is right. **All four terms (reported, decided):** most accurate early (0.014 at t = 1 vs 0.060), but its error grows faster (0.33 at 10, 0.56 at 20, against 0.17 and 0.20) and the run stops at t = 30 with h = 0 in the outlet cell; ΔP_x has far more high-frequency content in time than the other terms. Read with ¶5: adding the extracted ΔP_x does not help beyond the first few time units. |
| 4 | ΔM_x and ΔT_w cancel and must be modelled together. | R(0, 0) = −0.98 on the bursts, −0.90 on the dense runs, at every lag; ΔT_w is the mirror image of ΔM_x about the crest. In the oracle ΔT_w alone crashes within 8 time units (h → 0 ahead of every crest). Two separately learned terms do not keep the cancellation once the ROM drifts from the DNS. |
| 5 | ΔD_x is negligible; ΔP_x cannot be extracted reliably (three sentences plus figure panels, decided). | ΔD_x rms 0.001–0.04 against 0.02–3 for the others. (i) ΔP_x is dominated by grid-scale spikes where the interface crosses a cell face, at different places on different meshes: L14/L15 relative L2 0.87 raw, 0.44 smoothed, against 0.10/0.07 for ΔM_x, ΔT_w. (ii) Where S is small its error exceeds the closure itself: in the β 6.4° and Re10 cases ΔP_x rms is 0.6–3 against S rms 0.02–0.16, and the four-term sum correlates with S at only 0.35–0.6 (0.89–0.96 where ΔP_x is small). (iii) In the oracle, adding it helps only for the first few time units (¶3). This is why ΔP_x is not modelled as a separate term and why the lumped target, which never extracts it, is used. |
| 6 | The terms move with the waves and follow the slope. | Ridge correlation 0.94–1.00 up to τ = 0.5 on the bursts; ridge speed equals the wave speed (S 2.01, h 1.91); on the dense runs ΔM_x, ΔT_w decorrelate along the ridge as h does (0.79–0.80 vs 0.77 at τ = 2). Zero-lag correlation with h ≈ 0, with h_x ±0.6–0.7: odd about the crest, positive on the steep front ≈ 2 h_N ahead of the crest. |
| 7 | The local state fixes them; history adds nothing. | Cross-fitted R² of a local model on (h, q, h_x, q_x, h_xx; Re, Ca, β): ΔM_x 0.96–1.00, ΔT_w 0.97–1.00, S 0.83–0.995 (lower from ∂ₜq noise). Adding the state at t − τ for 0.02 ≤ τ ≤ 2: gain ≤ +0.001 for every target (within ±0.01 fitting noise). Neighbours at x ± cτ help S slightly (+0.005 bursts, +0.016–0.024 dense), the separate terms not at all. This answers "why not memory?". |
| 8 | Consequence: a local, instantaneous model of the lumped residual. | One number per cell is all the ROM needs, and the coupled, partly unextractable terms argue against modelling them separately. The lumped residual S = ∂ₜq − RHS_Lav(h, q) needs only DNS h, q and ∂ₜq; it correlates with the four-term sum at 0.92–0.99 in 18 of 22 cases and has 10–40 % smaller rms (less extraction noise). The four-term (ΔC) model is kept as an ablation (§5.2.5). The wider-neighbourhood hint (¶7) is tested in the ablation and not adopted. |

- **Figure 6 (decided):** the closure terms and why ΔP_x is left out. (a) −ΔM_x, −ΔT_w, ΔP_x, ΔD_x and S across a solitary wave and its capillary ripples at one snapshot, + convention (redo of `closures_Re120_Ca0_010_beta45_t1800.png`); (b) crest-aligned ΔP_x at L14 and L15, showing interface spikes that are not reproduced between meshes, against ΔM_x, which is (`docs/results/figures/mesh-sensitivity/fig02_dPx_grid_scale_noise.png` as a starting point); (c) per case, correlation of the four-term sum with S against rms ΔP_x / rms S (data: correlations explainer §9.1 table), showing the sum stops tracking S where ΔP_x dominates. The PDF figures of the closure terms are dropped (decided).
- **Figure 7:** exact-correction oracle: h at a few times and error vs time for Lavalle, ΔT_w alone, ΔM_x + ΔT_w and all four terms (exists: `aposteriori_oracle_exact_closures.png`; check that the all-four curve is in it).
- **Figure 8:** space-time correlations: R(ξ, τ) of h, S, ΔM_x, ΔT_w for one case with the ridge ξ = c τ marked, and the memory test (gain_hist, gain_nbr vs τ) (`docs/meetings/2026-12-11/xt_fig1_*.png`, `xt_fig4_memory.png`; combine into one figure).
- **Changes to the draft:** the extraction text (draft lines 655–683) moves here, shortened; the "Learned quantity" paragraph (Σ\_ML = ΔM_x + ΔT_w, −0.975 correlation, line 716 on) is replaced by ¶4–8; the ΔP_x TODO block is resolved by ¶5. The three PDF figures of the closure terms (`PDFs_varying_*`) are removed from the paper.

## 4.2 Target, inputs and network

**Key message.** A 2 × 64 tanh network maps the local state (h, q, h_x, q_x, h_xx; Re, Ca, β) to S. The target is computed from DNS h and q with the solver's own discrete operator, so the network learns what the closed loop needs.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | The target, evaluated discretely. | S¹(x_i, t) = G_w ∗ \[½(RHS_ROM(t) + RHS_ROM(t − dt)) − (q(t) − q(t − dt))/dt\], with DNS h, q restricted to the ROM grid (dx = 0.2) by cell averages, RHS_ROM the Python replica of the solver's q right-hand side (MUSCL–minmod, Rusanov, Noble–Vila capillarity), and G_w a Gaussian of width w = 0.5 h_N. The two RHS evaluations centre the difference quotient (second order in dt). |
| 2 | Why the discrete operator (decided in §2). | The target is the residual the ROM actually has; training and use are consistent; the linear regime of the scheme matches the continuous model to \~1 %, so the continuous OS penalty does not conflict. Precedents: perfect LES (Beck et al. 2019), learned discretisations and solver-in-the-loop corrections (Bar-Sinai et al. 2019; Um et al. 2020; Kochkov et al. 2021; List et al. 2022). Consequence: the closure is tied to the grid and scheme (limitation §6.5). Reasoning in `02-formulation.md`. |
| 3 | Training data. | 22 training cases, x > 50 (past the inlet region), t ≥ 300, every 8th point in x; equal weight per case. |
| 4 | Inputs. | h, q and Gaussian-derivative inputs h_x, q_x, h_xx at σ = 0.5 h_N, the same zero-sum discrete operator in training and in the ROM (the truncated scipy kernel returns h_xx ≠ 0 on h = 1; the constant is removed); plus Re, Ca, β. Why these: the correlations (4.1 ¶6–7) and the a priori ablation (§5.1: h_xx matters; q_xx and neighbours do not pay a posteriori). |
| 5 | Network. | MLP, 2 hidden layers × 64, tanh; input and output normalisation as in `model.py` (to check when writing). Capacity beyond 2 × 64 buys nothing a priori (§5.1). In the closed loop 3 × 128 is a trade, not a gain: better linear growth, worse saturated waves (§5.2.5 ¶5), so 2 × 64 is kept. |
| 6 | Window targets (one sentence). | Averaging the target over burst time windows removes mostly noise and fast ripple structure (a ±0.49 window keeps 76 % of S but 43 % of its leftover) and did not improve the model; details in Appendix C. |

- **Figure:** none.
- **Changes to the draft:** "Inputs", "Data" and "Network and training" paragraphs (lines 759–832) are rewritten for the lumped target and the final inputs.

## 4.3 Physical constraints

**Key message.** Each constraint prevents a failure we observed without it. They are nested: the OS penalty needs flat-film exactness, and the closed loop needs the safeguard.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Flat-film exactness, by construction. | S\_θ(h, q, h_x, q_x, h_xx) = N\_θ(h, q, h_x, q_x, h_xx) − N\_θ(h, h³, 0, 0, 0): S vanishes on every Nusselt film for any weights. **Failure without it:** unconstrained MLPs had S(1, 1, 0, 0, 0) ≠ 0 (offset −0.16 to +0.49 of the friction scale 3/Re), a uniform-film slope that shifted the kinematic speed by an O(1) amount (−1.7 to +1.1), and spurious uniform equilibria at h ≈ 2–3. Cause in the data: the nearly flat film is rare in training, so the uniform state is extrapolated. |
| 2 | OS penalty over the whole unstable band. | For every parameter point of the OS table except those of held-out cases, J = 30 frequencies over 0.05 ω\_c ≤ ω ≤ 0.95 ω\_c; the Newton estimate δk_j of the distance between the augmented model's root and the OS root, scaled by Re k_j and the band's maximum spatial growth; plus the long-wave coefficient error r_D (§2.4, Appendix B). The coefficients (a, b, c, d) are network derivatives at the Nusselt state, so the penalty costs one forward and backward pass per point. **Failure without it:** linear growth uncontrolled, from removing the instability to 1.4–2.4× OS (unconstrained models); with flat exactness but no OS penalty (λ\_lin = 0) periodic growth error 0.32 / 0.44 (val / test), no better than Lavalle (§5.2.5). **Band:** penalising only the forced band left near-cut-off growth 1.7–1.9× too fast (§5.2.1). |
| 3 | Run-time safeguard. | **Failure without it:** every crash starts with a trough draining to a near-dry spot outside the training range (DNS never below h ≈ 0.2), or with fluid piling up behind such a spot. **Design:** clamp each input to its training range; taper S to zero between h = 0.25 and 0.15; and multiply S by a smooth weight that is 1 inside the joint (h, q) training envelope (0.1/99.9 percentiles of q in h bins) and fades to 0 outside it, and fades from h = 2.73 to 2.98. Where the weight is below 1 the ROM runs plain Lavalle. A per-input clamp alone fails because the training data tie q to h; a state outside the joint band is moved inside the per-input box but still outside the data. **Activity:** the weight is below 1 in 0.09 % of training and 0.08 % of held-out DNS cells, and 0.1–0.2 % of ROM cell-time for the good seeds (§6.5). Full details in Appendix C. |
| 4 | Order and nesting. | Flat exactness makes the Nusselt film a steady state, which the OS penalty needs (§2.4); the OS penalty fixes the linear dynamics but says nothing about large amplitude; the safeguard covers the large-amplitude states the data do not. "OS without flat exactness" is therefore an argument, not an ablation row. |

- **Figure 9:** failure modes without each constraint: (a) uniform-film offset and kinematic-speed shift of unconstrained MLPs across the 22 cases (A.1 table); (b) linear growth vs k for unconstrained, flat-exact only and final model against OS at the oracle case; (c) a drain-out crash sequence without the safeguard (h snapshots approaching the crash, trough marked against the training minimum). Data exist (`a1_uniform_state.csv`, OS/model dispersion, crash snapshots from §8.4–8.5 runs); to make. Panels agreed.
- **Table 1:** constraint → failure it prevents → evidence (numbers from ¶1–3).
- **Changes to the draft:** the paragraphs "The uniform film is not a steady state", "The linear growth rate is not controlled", "Exactness on a uniform film", "Orr–Sommerfeld constraint", "Runtime safeguard" (lines 1250–1440) move here from the old results section and are rewritten for the final model and the whole band; "The energy exchanged with the waves is a small residual" (line 1284) is cut (decided); "Additional structure: a hyperbolic closure and an energy penalty" is deleted (decided in §2).

## 4.4 Training and model selection

**Key message.** All choices are made on the periodic validation subset; the periodic test subset and the broadband held-out cases are reported once, for one model chosen by a stated rule.

| ¶ | Claim | Content and numbers |
| --- | --- | --- |
| 1 | Loss. | L = Σ\_c mean(S\_θ − S)²/rms_c(S)² (equal weight per case) + λ\_lin L_lin, λ\_lin = 10. |
| 2 | Optimisation. | Adam with a one-cycle learning-rate schedule, peak 1e-2, 100 epochs, batch 2¹⁵; 1.5–2 min per model on one GPU. Five seeds (0–4), same data and settings. |
| 3 | Selection protocol. | Periodic validation subset (11 boxes) selects the configuration and the seed; it confirmed the final model (the full band beats the old band on validation alone: growth 0.074 vs 0.114, better in 4 of 5 seed pairs). Choices made before the validation set existed: the 22-case split and the lumped target (chosen on broadband results). The periodic test subset is untouched by any choice. |
| 4 | Seed rule. | The reported model is the seed with the lowest periodic validation growth error: seed 0 (0.044; seeds 0.044–0.108). Every table also gives the 5-seed mean ± sd. Seed 2 has the best broadband score but is not chosen, as that would be selecting on test. |
| 5 | Export. | Weights exported to the C++ solver; inference matches PyTorch to 6–7e-9. |

- **Figure:** none.
- **Changes to the draft:** "Constrained and unconstrained variants" (line 833) is replaced by ¶1–4.

---

## Numbers used in §4 and their sources

| Number | Value | Source |
| --- | --- | --- |
| Budget remainder ≤ 4.5 % of ∂ₜq | 19 of 22 cases | `budget-check.md` |
| Non-closing cases | Re10 Ca0.01 β45 16 %, Re80 Ca0.005 β6.4 9 %, Re20 Ca0.01 β45 7 % | same |
| Oracle h error, Lavalle at 5 / ΔM+ΔT at 5–50 | 0.54 / 0.15–0.20 | `oracle-a-posteriori.md` |
| Oracle max h, Lavalle / ΔM+ΔT / DNS | 1.45 / 2.10 / 2.12 | same |
| ΔT_w alone crashes | elapsed 7.9 | same |
| R(0, 0) ΔM_x × ΔT_w | −0.98 bursts, −0.90 dense | correlations explainer §9.3 |
| ΔD_x rms | 0.001–0.04 | §9.1 |
| ΔP_x L14/L15 rel. L2 | 0.87 raw, 0.44 smoothed (ΔM_x, ΔT_w 0.10 / 0.07) | `mesh-sensitivity.md` |
| Ridge correlation at τ = 0.5 (bursts) | 0.94–1.00 | §9.2 |
| Correlation with h_x | ΔM_x −0.59, ΔT_w +0.68 (bursts) | §9.3 |
| Local R² | ΔM_x 0.96–1.00, ΔT_w 0.97–1.00, S 0.83–0.995 | §9.4 |
| History gain | ≤ +0.001, 0.02 ≤ τ ≤ 2 | §9.6 |
| Lumped vs four-term sum | corr 0.92–0.99 in 18/22; rms 10–40 % smaller | lumped explainer §7.1 |
| Window ±0.49: S / leftover kept | 76 % / 43 % | §9.5 |
| Unconstrained MLP offset, speed shift | −0.16 to +0.49 (×3/Re); −1.7 to +1.1 | `structured-closure.md` A.1 |
| Unconstrained max growth / OS | up to 1.4 (sum model), 1.0–2.4 (separate) | same |
| λ\_lin = 0 periodic growth error | 0.32 / 0.44 | `00-argument_v4.md` item 2 |
| Forced-band near-cut-off growth | 1.7–1.9× | `00-argument_v4.md` §2 step 5 |
| Safeguard weight < 1, DNS training / held-out | 0.09 % / 0.08 % | lumped explainer §8.8 |
| Safeguard activity, seeds 0–2 | 0.1–0.2 % of cell-time | full-band explainer |
| Validation growth, full vs old band | 0.074 vs 0.114; 4 of 5 seed pairs | `00-argument_v4.md` item 9 |
| Seed 0 validation growth; range | 0.044; 0.044–0.108 | same |
| C++ vs PyTorch | 6–7e-9 | same, item 6 |

## Decisions (15 Dec)

1. **Q1:** Figure 6 redone with the + convention and S, with panels showing that ΔP_x is unreliable; the closure-term PDF figures are dropped.
2. **Q2:** ΔP_x gets three sentences (mesh, small-S cases, oracle) and the Figure 6 panels.
3. **Q3:** the all-four-terms oracle run is reported.
4. **Q4:** the budget failures in two held-out cases are stated in §4.1 and again in §5.1.
5. **Q5:** Figure 9 panels as proposed.
6. **Q6:** the "energy exchanged with the waves" paragraph is cut.

## To check when writing

- The network's input and output normalisation (`model.py`).
- Whether `aposteriori_oracle_exact_closures.png` includes the all-four-terms run.

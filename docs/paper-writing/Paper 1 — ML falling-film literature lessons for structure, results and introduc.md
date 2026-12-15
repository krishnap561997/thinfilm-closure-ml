# Paper 1 — ML falling-film literature: lessons for structure, results and introduction

Dec 5, 2026 · @Krishnaprasad

Three ML papers on falling films suggest restructuring Paper 1 around named failure modes and their remedies. They also suggest testing memory inputs against the remaining shape error, and turning the introduction's literature review into a grouping by method.

## Scope

| Paper | Venue | What the ML does |
| --- | --- | --- |
| Martin-Linares, Psarellis, Karapetsas, Koronaki & Kevrekidis (2023) | J. Fluid Mech. 975, A41 | Learns the evolution operator of a single amplitude equation, or a correction to Kuramoto–Sivashinsky (KS), from Navier–Stokes (NS) data |
| Han, Sun, Zhang, Shao & Ma (2025) | Fluid Dyn. Res. 57, 015505 | Uses a PINN to solve, or identify coefficients of, a known lubrication equation |
| Mohammadi, Ejtehadi & Vakilipour (2026) | Int. J. Multiphase Flow 205, 105989 | Uses a PINN to reconstruct h(x,t) from 0.125% of DNS points, constrained by the kinematic condition |

Citation notes:

- Mohammadi et al. is dated 2026 (published online 12 Nov 2026) and is not yet in `ref.bib`.
- The folder file name says Nakamura 2020, while Mohammadi cite Nakamura et al. (2022). Check which is correct.

## Questions to ask of each paper

1. **What problem does it solve?** Martin-Linares predict the amplitude with a learned right-hand side. Han solve or calibrate an equation they already have. Mohammadi reconstruct h(x,t) between data points rather than predict it. None of them corrects the closures of a two-equation model.
2. **Is the test regime as hard as ours?** Martin-Linares use a periodic domain that settles to a steady travelling wave, mostly at R ≤ 5. Han use a contact-line film on a precursor layer. Mohammadi use one Re (12.4, vertical wall) with periodic inlet forcing. Paper 1 has an open domain, waves grown from inlet noise, and Re up to 200.
3. **Does the test check generalisation?** Han and Mohammadi pick training points at random across the whole space–time domain, so their test points sit between training points. Mohammadi train one model per forcing frequency. Martin-Linares do not say whether the R values shown were held out.
4. **What does it never test?** None of the three checks linear stability, conservation, or long-time statistics in an open domain. None tests a held-out time window inside a predictive solver.
5. **What would these authors ask as referees?** Likely: why not learn the whole operator, why not memory or delay inputs, and where are the hyperparameter and robustness tests.
6. **Is any of their parameter space the same as ours?** Martin-Linares's R = 20, θ = 6.4°, Ca = 0.00952 case uses the same Re = q/ν as Paper 1, so it corresponds to Re = 20 among our β = 6.4° cases and not to the Re = 200 held-out case. Check whether a DNS case near Re = 20 exists at that angle, and whether Ca is defined the same way.

## Key findings for Paper 1

### Martin-Linares et al. (2023): the closest precedent

- **Black-box model.** A 2×15 tanh MLP maps (η, η\_x … η\_xxxx, R) to η\_t. It is trained on 20 NS cases with 75k points each and integrated with Runge–Kutta. Its long-time solutions match NS well, including an R = 20 solitary wave with capillary ripples.
- **Additive grey box.** The network learns the NS − KS residual of η\_t, framed as a residual network. The size of the correction shows where the low-fidelity model stops being valid. This is the same idea as our ΔM\_x + ΔT\_w, applied to a single amplitude equation.
- **Functional grey box.** The network takes the KS right-hand side at neighbouring points or at earlier times, justified by the Takens embedding theorem. This memory or non-local input bears directly on our shared shape error on wave backs and ripples.
- **Why their unconstrained network works in closed loop and ours does not.** They train and test on the same steady travelling wave in a periodic box. Ours must stay accurate across a convective, inlet-driven, broadband regime. This argument belongs in our discussion.

### Han et al. (2025): low relevance

- A PINN solves or calibrates a lubrication equation for a contact-line film.
- The inverse problem recovers the three coefficients to within a few percent at 1–5% noise. At 10% noise the error reaches tens of percent at 60°, and the gravity coefficient is not recovered at 90°.
- They start from ten candidate terms and find that only three matter.
- In the forward problem the PINN takes about 2,100 s against about 185 s for FEM, roughly 11× slower.
- A PINN cannot know more than the equation it is given.

### Mohammadi et al. (2026)

- The network maps (x,t) to h. It is trained on 0.125% of the ALE-DNS points, with the kinematic condition as a penalty that uses the DNS interface velocities u and v.
- Fourier features plus sine activations take the high-frequency L2 error from 13.4% to 1.2%.
- When the kinematic constraint is removed from the extrapolation window, the reconstruction fails, with oscillations and negative h.
- Their conclusion matches ours: data fit alone is not enough, and physics must be built in to prevent phase drift over long times.

## Paper structure and the logic behind the ML choices

Mohammadi et al. give the best model for Paper 1: each ML ingredient is tied to a named failure mode, and every variant shares one backbone.

| Paper | Structure | How the ML choices are justified |
| --- | --- | --- |
| Martin-Linares | Governing equations → bifurcation diagram showing where KS departs from NS → three models with increasing physics → manifold learning → discussion | Physics only: inputs are η and its derivatives because KS depends on them; the residual model follows the ResNet idea; the functional model rests on Takens. No ablations or hyperparameter tests. |
| Han | Long generic PINN review → model equation → PINN basics → inverse problem → forward problem | Mostly ad hoc: networks tuned by trial, loss weights set empirically, no sensitivity tests. |
| Mohammadi | Introduction with a methods comparison table → model → CFD validation with grid convergence → ML setup (data, architecture, loss, variants, training protocol) → results from simplest to most constrained model → long-time accuracy → cost → loss ablation → hyperparameter sensitivity → noise and initial-condition robustness → extrapolation → transfer to a second case → bullet conclusions | Each ingredient fixes a named failure mode: Fourier features and sine activations fix spectral bias; the kinematic constraint fixes phase drift. One shared backbone isolates each ingredient's effect. |

### Implications for the structure of Paper 1

- **Name the failure modes in a table.** Place it in Sec. 4 or 5.2.4.

  | Failure of the plain MLP | Remedy |
  | --- | --- |
  | Flat film is not a steady state | Flat-film exactness built into the architecture |
  | Linear growth is unconstrained | Orr–Sommerfeld (OS) penalty |
  | States outside the training range | Runtime safeguard |
- **Add a 2×2 ablation table.** Runs exist for the plain MLP, flat-exact with λ\_lin = 0, and flat-exact with λ\_lin = 10. One oracle run of the OS penalty without flat-film exactness completes it.
- **Show where Lavalle fails before the ML, in Sec. 3.** Lavalle's growth rate is about 40% low near the OS peak, and its oracle error is 1.07 at t = 100.
- **Cover what referees in these journals expect.** These are hyperparameter sensitivity, noise robustness and a cost comparison. The planned width × depth and seed runs cover the first. The DNS validation section (`sec:validation`) is still a one-line placeholder, while Mohammadi include a full grid-convergence study.

## Ideas to improve the current results

Memory inputs are the idea most likely to move the numbers, because they target the shape error of about 0.3 that every learned closure shares.

1. **Memory or neighbour inputs** (Martin-Linares, functional grey box). Add lagged states (h, q at t − Δt and t − 2Δt), or the Lavalle right-hand side at neighbouring points. An a priori check is cheap. The OS linearisation still works, since each lag adds a factor e^{−iωΔt}.
2. **Lavalle's own terms as inputs** (their f₁ variant). Examples are Lavalle's τ\_w and ∂\_x M\_x at the local state. These inputs carry physical scaling, which may help extrapolation.
3. **Errors by region, then gradient-weighted training** (from Han's adaptive sampling). Global NRMSE hides errors at fronts and ripples, so first report NRMSE separately for fronts, backs and ripples. If that shows the problem, weight samples by |h\_x| or |S|. The net power is a small difference of large front and back contributions, so check the power diagnostic too.
4. **Better a posteriori metrics** (from Mohammadi). Add a cumulative error ε\_cum(t) beside E\_h(t). Split the error into a phase part (from the cross-correlation shift) and a shape part, matching the two remaining failures: waves 3–6% slow and the shape error on the backs.
5. **Third derivatives for the ripples.** Martin-Linares use derivatives up to fourth order; our ablation stops at second order and changes little globally. A ripple-only check could still show that h\_xxx or q\_xx helps there.
6. **Coefficient identification for the functional form** (from Han). Start from a library of candidate terms and prune to those that matter, as Han went from ten terms to three. This fits the functional-form route for ΔM\_x + ΔT\_w.

Not worth doing: Fourier features or sine activations. Spectral bias limits networks that take coordinates as input. Our network maps a local state to S, and the a priori fit is not the limit.

## Additions to the introduction

The introduction should group ML work on falling films by method and end on a sharper gap statement.

1. **Group existing work by method**, replacing the current paper-by-paper description:
   - learning the whole evolution operator (Martin-Linares, black box);
   - solving or calibrating a known thin-film equation with a PINN (Han; Nakamura);
   - PINN reconstruction from sparse data (Mohammadi 2026);
   - learned corrections to a low-fidelity model (Martin-Linares, grey box).

   Paper 1 extends the last group to the closures of a two-equation conservation-law model, with constraints.
2. **More detail on Martin-Linares:** the additive correction as a measure of where the low-fidelity model stops being valid; the R = 20, θ = 6.4° solitary-wave result; and the limits (one equation, a periodic domain, tests on the training attractor only, no stability analysis).
3. **Mohammadi 2026 (new):** it reconstructs rather than predicts and needs interface velocity data; without its physics constraint, extrapolation fails. Their preliminary heat-transfer estimate under-predicts at Pr = 3.5 because it misses convection inside the crests. That supports models carrying information about the flow inside the film, and links to the heated cases.
4. **Han, one line on cost:** their PINN was about 11× slower than FEM, so a PINN solver does not replace a ROM.
5. **A sharper gap statement:** none of these papers embeds a learned model in an open-domain ROM driven by inlet noise, imposes consistency with linear stability, or addresses the gap between a priori and a posteriori accuracy.
6. **A methods comparison table**, modelled on Mohammadi's Table 1. Columns: target, physics built in vs penalised, data needed, generalisation across parameters, and whether the model was tested inside a solver.
7. **Citations from Mohammadi's literature review to check:**
   - Cundy et al. (2024): a physics-informed subgrid closure rather than a full-field solver, which supports our framing directly;
   - Pirnstill et al. (2025): a PINN that infers interfacial shear in separated two-phase flow;
   - Nakamura et al.: 2020 or 2022 (see the citation notes above);
   - Wang et al. (2020): chaotic film-thickness prediction.

## Next steps

- [ ] Draft a revised section outline for `main.tex`: failure-mode table, 2×2 ablation, grouping in the introduction
- [ ] Run the missing ablation cell: OS penalty without flat-film exactness (oracle case)
- [ ] A priori test of memory and neighbour inputs (idea 1)
- [ ] Add Mohammadi et al. (2026) to `ref.bib` and confirm the Nakamura year

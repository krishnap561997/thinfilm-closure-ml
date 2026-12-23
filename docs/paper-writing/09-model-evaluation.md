# Model evaluation: plan for choosing and reporting the final closure

*Drafted 18 Dec 2026; revised the same day after Krishna's comments (decisions in §8). Nothing in the paper plans
changes until this revision is agreed. Replaces the
selection rule of* `08-evaluation-metrics.md` *§4 ("target, inputs, band and seed chosen on the periodic validation
subset only") if accepted. Context: decision of 18 Dec to make the ΔM_x + ΔT_w model (*`abl22_tgt_mxtw_osfull`*) the
final model, with the choice argued in the manner of Richard et al. (2019).*

---

## 1. Why the selection rule changes

The 17 Dec rule picks the model with the best periodic-validation scores. On that rule, with five seeds each
(rescored 18 Dec), the lumped target wins on growth (0.064 ± 0.025 vs 0.103 ± 0.068) and profile (e_h 0.068 vs 0.093),
while ΔM_x + ΔT_w wins on crest height (0.038 vs 0.046), trough height (0.114 vs 0.124) and the early oracle (aligned
error 0.165 vs 0.225 at t − t₀ = 10; lumped is better by t − t₀ = 100, 0.324 vs 0.365), and it keeps the closure in
physically identifiable terms to which ΔP_x can be added later. No candidate is best on every
metric. The two papers below face the same situation and resolve it by fixing the criteria first, testing each
property against an exact or DNS reference, and stating a compromise.

## 2. How the reference papers choose

**Richard, Gisclon, Ruyer-Quil & Vila (2019),** *Optimization of consistent two-equation models for thin film flows*,
Eur. J. Mech. B/Fluids 76, 7–25.

1. *Admissibility (theory):* consistency, Galilean invariance, an energy equation with a capillary energy (needed for
   the Noble–Vila extended system and a provably stable scheme). Models failing these are discarded before any
   comparison.
2. *Nonlinear property:* speed of solitary waves in the high-Re limit, against the DNS of Chakraborty et al. (2014)
   at Fr′⁻² = 0, 0.1, 0.2, 0.3, 0.4 (vertical wall to instability threshold); their Table 1. The model speeds are
   derived analytically from the hyperbolic (first-order, κ = 0) part of each model, not from time-dependent runs,
   and only the speed is compared, not the hump height. The DNS values are Chakraborty's c∞ (below).
3. *Linear properties:* neutral stability curves and the kinematic-wave speed along them, against Orr–Sommerfeld, for
   several fluids and slopes. This fixes the form of the viscous terms.
4. *Compromise:* "no two-equation model is better than all others in every respect". Three models are presented with
   their trade-offs; the equivalent MIME model is named the best compromise (right solitary speed on a vertical wall,
   acceptable linear properties, good mathematical structure).
5. *Validation, not selection:* time-dependent runs against the experiments of Liu & Gollub and Dietze et al. and
   against DNS.

**Chakraborty, Nguyen, Ruyer-Quil & Bontozoglou (2014),** *Extreme solitary waves on falling liquid films*, J. Fluid
Mech. 745, 564–591, doi:10.1017/jfm.2014.91.

- Stated goal of their §5: "to assess the performance of currently available models and to select the most accurate
  among them", using DNS of stationary solitary waves (travelling-frame, periodic domain long enough, L = 3000, that
  speed and height no longer depend on L).
- Parameters: reduced Reynolds number δ = (3Re)^{11/9} Γ^{-1/3}, Kapitza number Γ, and Fr⁻² ∈ \[0, 0.4).
- The DNS are steady travelling-wave solutions of the Navier–Stokes equations in the wave frame (finite elements,
  periodic domain, crest pinned at mid-domain, h = 1 far from the hump), not time-dependent runs.
- Criteria, in order: (i) phase speed c and height h_m against δ for Γ = 193, 3400, 10 000 (their figure 3), and h_m
  against c; (ii) the high-δ asymptotic speed c∞ (DNS 2.560; four-equation model 2.564; one- and two-equation models
  1.5–3.0), tabulated against Fr⁻² in their Table 2 (DNS, ±10⁻³): 2.560, 2.235, 1.860, 1.438 at Fr⁻² = 0, 0.1, 0.2,
  0.3, and 1 at the threshold 0.4; (iii) tail shapes, i.e. the real eigenvalue of the upstream (back) tail and the complex pair of the
  downstream tail, which sets the number and decay of the front-running capillary ripples; (iv) local flow reversal
  ahead of the hump; (v) the Froude-number dependence.
- Findings that matter here: in the drag–inertia regime (δ ≳ 1.5) all one- and two-equation models get the δ-trends
  wrong (monotonic instead of non-monotonic); even the four-equation model misses the capillary-ripple decay at high
  δ, which they attribute to the boundary-layer equations themselves; the vertical wall is the most demanding case.

## 3. Where our cases sit in Chakraborty's parameter space

With our Nusselt scaling (Re = g sinβ h³/3ν², Ca = μU/σ) the Kapitza number is Γ = (3Re)^{2/3}/(3Ca), so
δ = 3Re (3Ca)^{1/3}, and Fr⁻² = cotβ/(3Re) (equal to 2/5 at Re_c = (5/6)cotβ). Checked against Chakraborty's (2.3)–(2.6): their Re = g sinβ h³/3ν² is ours,
Γ = (3Re)^{5/3}/We, Fr² = 3Re tanβ, and the threshold Fr⁻²\_c = 2/5 is reproduced. Their speeds are scaled by the
kinematic-wave speed 3⟨u⟩, so c_Chakraborty = c_ours / 3.

| case | Γ | δ | Fr⁻² |
| --- | --- | --- | --- |
| Re10 Ca0.01 β45 | 322 | 9 | 0.033 |
| Re20 Ca0.01 β45 | 511 | 19 | 0.017 |
| Re40 Ca0.002 β45 | 4055 | 22 | 0.008 |
| Re40 Ca0.04 β45 | 203 | 59 | 0.008 |
| Re80 Ca0.005 β6.4 | 2575 | 59 | 0.037 |
| Re80 Ca0.01 β90 | 1287 | 75 | 0 |
| Re120 Ca0.01 β45 | 1687 | 112 | 0.003 |
| Re120 Ca0.02 β90 | 843 | 141 | 0 |
| Re200 Ca0.01 β6.4 | 2371 | 186 | 0.015 |
| Re250 Ca0.01 β45 | 2752 | 233 | 0.001 |

Every case is deep in the drag–inertia regime (δ ≈ 9–230, Fr⁻² ≤ 0.04, i.e. close to the vertical-wall limit),
beyond the δ ≤ 10 range of Chakraborty's figures. This is the regime where they find two-equation models least
reliable, which is the motivation for correcting Lavalle's closure at all, and it says the nonlinear (solitary-wave)
criterion should carry real weight. Caveat: our training and validation waves are not isolated solitary waves (periodic
boxes 22–45 h_N long; broadband spacing ≈ 40 h_N), so a like-for-like comparison with Chakraborty needs the ROM's own
steady solitary waves (C2 below).

What the published data can and cannot supply at our parameters:

- *Speed: usable directly.* At high δ the speed reaches the plateau c∞, which does not depend on Γ (their figures 3a
  and 11a). The approach to it is c − c∞ ≈ A/(3Re)² + Bδ⁻³ (their 3.22 and 5.1), below 10⁻³ in relative terms for
  Re ≥ 20, so c∞(Fr⁻²) from their Table 2 is a DNS reference for every case in the table above.
- *Hump height: not usable at our δ.* h_m is given only in figures, for δ ≤ 10, and at high δ it depends on Γ (their
  figure 3b). The only overlap is their δ = 10 points on a vertical wall: Γ = 193 corresponds to Re ≈ 9, Ca ≈ 0.016
  and Γ = 3400 to Re ≈ 20, Ca ≈ 0.0015 (below our Ca range), both read off figures by digitising.
- *Tails: computable ourselves.* Chakraborty obtain the tail eigenvalues from the Orr–Sommerfeld problem at the wave's
  speed, so the reference at our parameters comes from our own OS solver, not from their figures.

## 4. Proposed evaluation procedure

Candidates: lumped (final until now) and ΔM_x + ΔT_w, both 22-case split, whole-band OS penalty, 2 × 64, `_sg2`,
5 seeds each; Lavalle as reference; the other ablation rows reported as now. Added 19–20 Dec: ΔM_x + ΔT_w with a
linear-only q_xx term (linqxx, `abl22_tgt_mxtw_osfull_linqxx_seed0–4`; explainer
`docs/explainers/2026-12-20-linqxx-closure-explainer.md`), same settings otherwise.

**Role of the safeguard in the evaluation (decided 20 Dec).** Every ML candidate is evaluated as it would be published,
with the `_sg2` safeguard, wherever the safeguard leaves the closure on; where it switches the closure off, the result
measures Lavalle and is not used to rank models or seeds. Concretely:

1. Rows that rank models and seeds (Stages B and C) use the safeguarded model only where the safeguard is shown to be
   mostly inactive. For each such row we report the safeguard activity: the fraction of cell-time with weight w < 1,
   and the closure-weighted fraction ∑|S_raw|(1 − w)/∑|S_raw|. Stage B is a linearisation about the flat film, where
   w = 1, so it is safeguard-independent by construction. For the periodic boxes, the 20 Dec growth diagnostic found the
   raw and sg2 runs identical; the activity is still to be measured for broadband and the other periodic boxes
   (post-processing of saved h, q with the run's safeguard config; w depends on h and q only).
   **Measured 21 Dec (`scripts/paper/sg2_activity.py`).** On 20 saved states per run in the scoring window (periodic:
   last quarter; broadband: t ≥ 1000, 20 < x < 760) the closure is evaluated with and without the safeguard
   (`solitary.Closure`, now with the linqxx term). The measure used is act = ‖S_raw − S_sg2‖₂ / ‖S_raw‖₂, which
   includes the clamps as well as w (instead of the w-only fraction proposed above), plus the fraction of cells with
   w < 0.99; a run is active if act > 0.05. In-range runs active:

   | model | periodic (of 110) | broadband (of 35) |
   | --- | --- | --- |
   | lumped | 4 | 21 |
   | ΔM_x + ΔT_w | 3 | 11 |
   | linqxx | 6 | 13 |

   Periodic: median act 0 for every seed, so the periodic rows rank as they are. The three runs where the safeguard
   nearly replaces the closure (act 0.93–0.94: ΔM_x + ΔT_w seed 4 on Re 80 Ca 0.04 and Re 120 β 90°, linqxx seed 1 on
   Re 80 Ca 0.02 β 45°) are the A3 failures, where the film nearly dries out; those seeds are already excluded.
   Broadband: active by case more than by model: Re 40 Ca 0.04 in 14 of 15 seeds, Re 120 β 45° in 11, Re 120 β 90° in
   8; Re 80 Ca 0.005 β 6.4° never. On active runs the safeguard acts on 0.1–5 % of cells, near the crests, which carry
   10–45 % of the closure. Lumped's broadband result depends on the safeguard most, ΔM_x + ΔT_w's least. Broadband is a
   validation set, not a ranking row, so this does not change the ranking, but the broadband results must be reported
   with this activity. Extrapolation runs: 8 of 60 active. Caveat: the measure is taken on the safeguarded runs' own
   states; it says how much the safeguard changes the source along those trajectories, not how far an unsafeguarded run
   would have diverged.
2. Behaviour without the safeguard becomes an admissibility row, A4 (below), reported as a blow-up rate per seed, not an
   accuracy row.
3. Safeguarded C2/C5 (solitary waves) are not used to rank. On a solitary hump the safeguard switches the closure off
   (crest above the h fade at 2.73–2.98; rest of the hump outside the (h, q) envelope because q = c h + 1 − c with
   c ≈ 7.5–8.3). `scripts/paper/crest_closure_check.py` on three sg2 runs: S_sg2 = 0 at the crest and < 5 % of the raw
   closure on 94–99 % of the hump cells, so every sg2 model gives Lavalle's speed (C2 errors 0.093–0.104 for all models
   and seeds). The paper states that outside the training envelope the model falls back to Lavalle, so its
   solitary-wave speed is Lavalle's by construction.
4. Not adopted (20 Dec): a lighter safeguard (clamps and thin-film taper only) for the solitary cases.

### Stage A: admissibility (pass / fail, per model and per seed)

| Criterion | Test | Exists? |
| --- | --- | --- |
| A1 Flat film exact | uniform film, 100 time units, max \|h − 1\| = 0 | yes (both) |
| (A2) Physical structure | *not a criterion* (decided 18 Dec): the closure-term MLPs are more explainable, which is argued in the discussion in support of ΔM_x + ΔT_w if it also performs better | n/a |
| A3 No unphysical state | every periodic box and broadband case completes with finite h, h > 0, and mean flux of the right sign (q̄ within a stated band of the DNS) | partly: completion counted; the flux-sign check is new (seed 0 ΔM_x + ΔT_w reverses q̄ at Re250) |
| A4 Closed-loop stability without safeguard | (a) oracle runs to t − t₀ = 100 without the `_sg2` safeguard (pass/fail); (b) blow-up rate of the unsafeguarded solitary marches (C2 + C5 cases, 18 per seed), reported per seed, not pass/fail | (a) yes (lumped seed 4 stops at 13); (b) runs done or running (§4, Stage C) |

Decided 18 Dec: a failed A1, A3 or A4 excludes that seed from the model (it cannot be the reported seed, and it is
listed as a failure in the Stage D table); the model stays in the comparison with its remaining seeds. This is the
seed-level analogue of Richard discarding inadmissible models. Refined 20 Dec: only A4(a) excludes a seed. A4(b) is
reported as a rate, because every ML seed of every model blows up on some solitary cases without the safeguard (at
Re ≥ 120 all of them), so a pass/fail rule would exclude every seed; the rate is listed in the Stage D table and
discussed.

**Oracle results (A4(a) and C4; `oracle_errors.py` then `c4_oracle.py`, Re 120 Ca 0.01 β 45°, 10 Hz, restarted from
the DNS at t = 1800, no safeguard; 20 Dec, completed 21 Dec with ΔM_x + ΔT_w seeds 3–4).** A4(a): all five linqxx
seeds and all five ΔM_x + ΔT_w seeds reach t − t₀ = 100, so all pass; lumped seed 4 stops at 13 and is excluded.
C4 (08 §2): aligned h error / std h_DNS (time mean over 0–100, value at 100), crest ratio max h_ROM / max h_DNS at
t − t₀ = 50 and 100, and the predictability horizon (first time after which the aligned error stays above 0.24, the top
of the DNS L14 vs L15 band, for 5 time units):

| model | seeds | e_al mean | e_al at 100 | crest 50 | crest 100 | horizon |
| --- | --- | --- | --- | --- | --- | --- |
| Lavalle | – | 0.498 | 0.545 | 0.69 | 0.69 | 2.5 |
| exact ΔM_x + ΔT_w | – | 0.213 | 0.381 | 0.99 | 0.98 | 70 |
| lumped | 0–3 | 0.251–0.300 | 0.275–0.389 | 0.93–1.01 | 1.00–1.15 | 15–40 |
| ΔM_x + ΔT_w | 0–4 | 0.253–0.345 | 0.297–0.443 | 1.13–1.19 | 1.05–1.19 | 16–37 |
| linqxx | 0–4 | 0.292–0.359 | 0.302–0.472 | 1.07–1.22 | 1.07–1.27 | 16–26 |

Every ML seed keeps the phase 6–16 times longer than Lavalle, whose crests are 31 % low. Lumped gets the crest height
right; both ΔM_x + ΔT_w variants overshoot it by 5–27 %. Linqxx has the lowest early error of the ML models (0.13–0.18
at t − t₀ = 10, against 0.16–0.18) but drifts more afterwards: over the whole window it is no better than the base
models, and its horizon (16–26) is no longer (ΔM_x + ΔT_w seeds 1 and 4 reach about 36, lumped seed 2 reaches 40).
Linqxx seed 3 is its worst (0.359, horizon 17). The best linqxx seed on the oracle is 4 (time mean 0.292, tied with
seed 0, but 0.302 at t − t₀ = 100 against 0.362), shown in figure 13 (`fig07_fig13_oracle.py --linqxx`, `--linq_seed`
to change); its pointwise error at 100 is 0.92 (phase drift), higher than lumped seed 0 (0.82). So C4 does not favour
linqxx.

**A3 result (19 Dec,** `scripts/paper/a3_admissibility.py`**, band |q̄\_ROM/q̄\_DNS − 1| ≤ 0.2).** Decided 19 Dec: only
in-range cases count for A3; failures on extrapolation cases (Re 250, β 20°, Ca 0.002) are reported with the
validation results. In range (22 periodic boxes + 7 broadband cases per seed): Lavalle and lumped seeds 0–4 pass
(largest flux error 4.7–13.5 %); ΔM_x + ΔT_w seeds 0–2 pass (8.1–11.4 %); seed 4 fails (Re 120 β 90° ratio 0.62,
Re 80 Ca 0.04 ratio 0.28, both with h_min ≈ 0.03–0.04). Seeds 3–4 rechecked 19 Dec after their broadband runs
finished: seed 3 passes (7.1 %), seed 4 still fails on the two periodic boxes. So ΔM_x + ΔT_w seed 4 is excluded. Extrapolation failures, all ΔM_x + ΔT_w: seed 0 reverses the flux at Re 250 (ratio −0.40), seed 2 at Re 77 β 20°
(−0.37), seeds 3 and 4 are out of band at Re 77 β 20° (0.33, 0.34). Every flux failure sits at h_min ≈ 0.02–0.04: the
film nearly dries out between crests.

**A3 for linqxx (20 Dec, same script and band).** Seeds 0, 2, 3, 4 pass (largest in-range flux error 6.8 %, 12.6 %,
9.4 %, 7.0 %). Seed 1 fails: it reverses the flux on the periodic box Re 80 Ca 0.02 β 45° (ratio −0.34,
h_min 0.019), and nearly so on the extrapolation box Re 45 β 20° (−0.002, h_min 0.029; not counted). So linqxx
seed 1 is excluded (rule 2), leaving four admissible seeds, as for ΔM_x + ΔT_w. Seed 1 is also the broadband
outlier (0.580 at Re 200 β 6.4°), with the same near-dry-out pattern as the other flux failures.

### Stage B: linear properties (against Orr–Sommerfeld; Richard's linear criterion)

| Criterion | Test | Exists? |
| --- | --- | --- |
| B1 Temporal growth | periodic boxes, linear stage, error vs DNS (and OS) | yes |
| B2 Spatial growth over the band | comb test at Re 20, 120, 200, median and max error vs OS | yes |
| B3 Neutral curve and phase speed along it | linearise each trained model about the Nusselt film (the OS penalty already does this) and compute k_c(Re) and c(k) on the neutral curve for the training β and Ca, against OS; Richard's figures 3–4 | new, analysis only (minutes) |

**B2 result (rescored 21 Dec, `ml/structured_closure/rom_tests.py analyse`, comb at Ca 0.01 β 45°).** Spatial growth
error against OS over the coherent comb modes, median (max) per Re, range over seeds. The fit uses only the linear part
of the domain: it starts at 0.1 L and ends where max_t |h − 1| first exceeds 5 × 10⁻³ (`run_modes(..., lin_max)` in
`analysis/orr_sommerfeld/b6_rom/analyse.py`), which is 0.56–0.71 L here. The first scoring (20 Dec) fitted up to
0.8 L, and for ΔM_x + ΔT_w seeds 0–1 the downstream waves had gone nonlinear, which spoilt the fit; the runs themselves
are complete and set up like the others.

| model | Re 20 | Re 120 | Re 200 | modes per case |
| --- | --- | --- | --- | --- |
| Lavalle | 0.027–0.043 (0.097) | 0.27–0.31 (0.41) | 0.36–0.39 (0.53) | |
| lumped seeds 0–4 | 0.029–0.032 (0.045–0.051) | 0.106–0.116 (0.17–0.18) | 0.144–0.146 (0.22) | 11–23 |
| ΔM_x + ΔT_w seeds 0–4 | 0.029–0.035 (0.044–0.075) | 0.084–0.113 (0.16–0.24) | 0.143–0.147 (0.22–0.28), seeds 1–4 | 10–23 |
| linqxx seeds 0–4 | 0.011–0.019 (0.031–0.034) | 0.021–0.036 (0.068–0.092) | 0.043–0.050 (0.098–0.149) | 11–23 |

Linqxx is about 3 times closer to OS than either base model at Re 120 and 200, on every seed (best: seed 4 at Re 120,
0.021; seed 0 at Re 200, 0.043), and about twice as close at Re 20. This is the same improvement as B3: the q_xx term
fixes growth across the band, not only at the cut-off. With the linear window, ΔM_x + ΔT_w seed 1 is like seeds 2–4.

Separate finding (not a B2 number): ΔM_x + ΔT_w seed 0 runs away in the comb. At Re 120 its upstream growth matches
the other seeds, but once |h − 1| passes about 1 % it grows about 7 times per eighth of the domain instead of about 2,
reaching |h − 1| ≈ 0.7 at the outlet (other seeds 0.02–0.08). At Re 200 the whole domain is disturbed
(|h − 1| ≈ 0.02 already near the inlet), so there is no linear window and no B2 value. Its cut-off overshoot is no
larger than the other seeds' (k_c +32 % at Re 114, against +30–38 %), so this is a nonlinear weakness of seed 0,
not a linear one, and it belongs with A4 and C rather than B2.

**B3 result (19 Dec,** `scripts/paper/b3_neutral.py`**).** Neutral curves for Ca 0.005, 0.01, 0.02 × β 6.4°, 45°, 90°,
Re 10–300 (19 Re values in the training range 10–200 per curve, 171 points per model). The model side uses the OS
penalty's augmented dispersion relation (quadratic in ω, so exact temporal roots; Lavalle checked against
`os_solver.lavalle_temporal`). The `_sg2` safeguard does not act on the flat film, so there is one curve per network.
B3b (added 19 Dec) is the peak temporal growth rate ω\_i,max and its wavenumber k_max on the same grid, so that growth
inside the band and the cut-off are separate rows. Medians over the training range (max in brackets):

| model | k_c | c_c | ω\_i,max | k_max |
| --- | --- | --- | --- | --- |
| Lavalle | 4.5 % (18 %) | 1.0 % (2.6 %) | 10 % (51 %) | 16 % |
| ΔM_x + ΔT_w seeds 0–4 | 8.4–11.8 % (36–154 %) | 5.2–7.1 % | 0.7–0.95 % | 7–9 % |
| lumped seeds 0–4 | 9.8–11.5 % (47–66 %) | 5.2–6.3 % | 0.65–0.8 % | 8–9 % |

The ML models are better than Lavalle by more than 10× on growth but worse on the cut-off: they stay unstable past the OS
cut-off, so k_c is about 30 % too high at Re ≳ 50 (Re 120 β 45°: 1.23 against 0.93) and c_c is too high with it. At
Re 20 all three are within 3 %. Above Re 200 the ML curves scatter widely (extrapolation). The cause is structural, not
the training: the best linear closure with the current inputs (a, b, c, d of `linear_targets_ext.py`), fitted to the
whole OS band, also overshoots k_c (median +8.7 %, 34 % at Re 80–150); adding q_xx (term e) brings that to 2.8 %, and the
existing lumped + q_xx ablation (`abl22_in_qxx_osfull`, seeds 0–2) gets k_c 3.2–3.4 %, c_c 0.9–1.1 %, ω\_i,max 0.7–1.0 %.
But that ablation is worse nonlinearly than the final lumped model (periodic validation, seeds 0–2: growth 0.083 vs
0.067, trough 0.187 vs 0.130, speed 0.055 vs 0.043, e_h 0.099 vs 0.081; broadband 0.151 vs 0.096), as found in v4. Proposed (not yet decided):
report B3 as a known limit of the current inputs, a criterion on which both ML models lose to Lavalle, with the q_xx
evidence as the explanation.

**Linear-only q_xx (linqxx), trained 19–20 Dec.** S = MLP(current inputs) + e(Re, Ca, β) q_xx with e quadratic in the
normalised parameters (10 coefficients, trained jointly). The learned e agrees between seeds to about 5 %
(≈ −0.26 + 0.06 ln(Re/60)). B3 medians in range, seeds 0–4: k_c 2.4–3.6 %, ω\_i,max 0.65–1.6 %, k_max 1.5–2.2 %
(count of |k_c error| > 10 %: 6 / 0 / 1 / 16 / 24); at Re ≥ 50 every seed is 4–6 % low, like Lavalle. Fixed-Ca neutral
curves: ω\_c 1.4–2.4 % and c_c 1.1–1.6 % (Lavalle 5.6 % and 1.0 %, both base ML models 17 % and 6.2 %). Above Re 200 all
seeds break down. So the cut-off overshoot is fixed without a nonlinear q_xx input; the nonlinear results are in the
explainer (periodic crest and trough best of all models, growth metric worst, broadband 0.112 ± 0.037).

### Stage C: nonlinear properties (solitary-like waves; Richard's and Chakraborty's nonlinear criterion)

| Criterion | Test | Exists? |
| --- | --- | --- |
| C1 Saturated wave in periodic boxes | crest, trough, profile e_h, e_q, speed vs DNS | yes |
| C2 Solitary-wave speed (headline nonlinear test; Richard's Table 1 for our models) | steady one-hump solitary waves of each ROM, computed as Chakraborty do: travelling-wave equations in the frame ξ = x − ct (mass gives q = 1 + c(h − 1); momentum becomes an ODE in h, since every closure input is a local function of h, q and their x-derivatives), periodic domain, crest pinned at L/2, h = 1 far away, Newton iteration with c as the eigenvalue, L increased until c and h_m change by < 10⁻³. Compare c/3 with Chakraborty's c∞(Fr⁻²) for the ten cases of §3 (two vertical cases compare with 2.560 directly; the others interpolate Table 2 between Fr⁻² = 0 and 0.1, uncertainty taken as the spread of linear and cubic interpolation). Lavalle, lumped and ΔM_x + ΔT_w, all seeds | new, ROM only, no DNS |
| C3 Tails and capillary ripples (Chakraborty's eigenvalue criterion) | at each case and at the DNS speed c∞(Fr⁻²): the real back-tail eigenvalue λ₁ and the complex front-ripple pair λ₂,₃ from Orr–Sommerfeld (reference) and from the linearised ROM (dispersion relation at ω = λc, from `os_dispersion.py`); report errors in 1/λ₁ (tail length), λ₂ᵣ (ripple decay) and λ₂ᵢ (ripple wavelength). Check against the tails of the C2 solitary waves | new, analysis only, no DNS |
| C4 Long-time shape and phase in the oracle | aligned error, crest ratio, predictability horizon (08 §2) | yes |
| C5 Hump height and speed at Chakraborty's parameters | ROM solitary waves (C2 solver) at the (Re, Ca, β) of Chakraborty's δ = 10 DNS points, digitised 18 Dec (table below); compare c and h_m. Our own steady-wave DNS at our δ stays in reserve (back tail ≈ 3Re h_N long, so domains of \~1000 h_N or more for Re ≥ 120) | reference digitised; ROM solves need the C2 solver |

**C5 reference points (digitised 18 Dec).** Read from the vector paths of the PDF, not from pixels
(`scripts/paper/digitize_chakraborty2014.py`; data in `datasets/reference/chakraborty2014_digitized.csv`; check
figure `docs/results/figures/chakraborty2014_digitized.png` from `plot_chakraborty2014_digitized.py`). Calibration
checks: the same DNS appears in figures 3 and 12 and agrees to 0.001 in c and h_m; c at δ = 10 is within 0.004 of
Table 2's c∞ for Fr⁻² ≤ 0.2 (0.016 at 0.3, where the plateau is not yet reached). All values are DNS at δ = 10;
c is scaled by 3⟨u⟩ (c_ours = 3c).

| Γ\* | Fr⁻² | c | h_m | Re | Ca | β (°) | in training range? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 193 | 0 | 2.563 | 3.306 | 9.2 | 0.0158 | 90 | yes (Re slightly below 10) |
| 193 | 0.02 | 2.501 | 3.238 | 9.3 | 0.0152 | 60.8 | yes |
| 193 | 0.05 | 2.405 | 3.152 | 9.7 | 0.0135 | 34.5 | yes, next to the Re10 Ca0.01 β45 case |
| 193 | 0.10 | 2.237 | 2.997 | 10.3 | 0.0115 | 18.0 | yes |
| 193 | 0.20 | 1.868 | 2.564 | 10.9 | 0.0094 | 8.7 | yes |
| 193 | 0.30 | 1.453 | 1.824 | 11.4 | 0.0084 | 5.6 | β just below 6.4° |
| 3400 | 0 | 2.565 | 4.441 | 20.2 | 0.0015 | 90 | no: Ca below 0.002 (extrapolation) |
| 10000 | 0 | 2.565 | 5.324 | 27.0 | 0.0006 | 90 | no: Ca far below range |

The Γ\* = 193 series is a clean test inside the training range: six DNS points across inclination at fixed δ, with
h_m falling from 3.3 to 1.8 as Fr⁻² rises. The Γ = 3400 and 10 000 points test extrapolation in Ca and are reported
separately. Figure 11 also gives the four-equation model at Γ\* = 193, which can go in the C5 table as a published
low-dimensional reference.

Checks before C2 is trusted: (i) the Newton solver recovers Lavalle's c∞, which Richard derives analytically:
Lavalle's model (momentum flux q²/h, pressure term 2Λ²h⁵/225) is Richard's "MIME, C1 = 1, F1 = 2λ²h⁵/225" row of
Table 1, c∞/(3U∞) = 2.819, 2.492, 2.117, 1.654, 1 at Fr′⁻² = 0, 0.1, 0.2, 0.3, 0.4 (not the EIM value 2.738 given in
an earlier draft); (ii) the solution is unchanged under grid refinement and doubling L.

Status 18 Dec (`ml/structured_closure/solitary.py`, Lavalle): (i) on a vertical wall (Re 80, Ca 0.01 and Re 120,
Ca 0.02) the solver's c/3 settles at 2.818 from δ ≈ 5 on, against Richard's 2.819 (0.04 %), with h_m ≈ 3.45; at
Re 20, Ca 0.01, β = 45° (Fr′⁻² = 0.0167) it gives c/3 = 2.7665 (+10.3 % against the DNS 2.509), h_m = 3.40;
(ii) dx 0.2 → 0.1 changes c by 0.002 % and h_m by 0.4 % (a grid-scale wiggle on the flat crest at dx 0.2; take h_m
from a lightly smoothed profile), and c is converged in L to 0.1 %. Caveat for the MLP models: the `_sg2` safeguard
fades the closure out above h ≈ 2.73–2.98, so at these crests (h_m ≈ 3.4) the closure is off at the crest and the
sg2 model's solitary speed will sit near Lavalle's; C2 is run with and without the safeguard. (Confirmed 20 Dec; sg2
C2/C5 are not used to rank, see "Role of the safeguard" at the top of §4.)
Fallback if Newton does not converge for an MLP model: march one hump in time in a long box, damping the flat film
far from the hump so that the instability of the substrate does not grow new waves.

**C2/C5 method change (18–19 Dec): Newton for Lavalle only, time-marching for everything.** Closure homotopy from
the Lavalle solution (s = 0 → 1) at Re 20, β 45° stalls for ΔM_x + ΔT_w seed 0 at s = 0.31 without the safeguard (c
falling, smallest singular value 4 × 10⁻⁵ with the null mode at the crest: a turning point, so no steady wave with the
full unsafeguarded closure) and at s = 0.81 with sg2 (c = 8.296, essentially Lavalle's 8.295; Newton residual floor set
by the non-smooth safeguard). Vertical Lavalle cases stall at δ ≈ 24 independent of L and dx. Hence C2 and C5 speeds
come from the C++ ROM marched in time (`scripts/paper/solitary_march.py`, `rom/lavalle-cpp` SOLITARY options): one
Gaussian hump (amplitude 2, width 5 Re) in a periodic box of 100 Re, a damping band of 0.25 L centred half a box from
the crest relaxing (h, q, r) to (1, 1, 0), t_end = min(3000, max(1500, 150 Re)), c from a linear fit of the crest
position over the last 100 time units, drift against the 100 before. Explicit RK4 time-step limit set by the capillary
term, ω ≈ k²(h/We)^½, hence dt = min(0.01, 0.0066 We^½) (blow-up at 1.5–2× this in the tests; stable to t = 3 at the
four lowest-We cases at 1× and 1.5×). The closure in the C++ ROM matches the Python replica to 10⁻⁸
(`scripts/paper/check_closure_replica.py`). First Lavalle march at Re 20, β 45° (60 Re box, small hump): c/3 = 2.700
at t = 1500 against Newton's 2.7665, still rising 0.6 %/100; the steady wave carries a back plateau ≈ 400 units long,
which is why the box went to 100 Re. Production: 378 runs (18 cases × Lavalle + 10 MLP models × {none, sg2}), jobs
55975096 (bala1s) and 55975097 (bala1s-b), 19 Dec.

**First C2/C5 results (19 Dec, partial).** Lavalle, time-marched: Re 20 β 45° c/3 = 2.7663 against Newton's 2.7665,
h_m 3.39 against 3.40; vertical Re 80 and 120 at 2.781 and 2.755, still rising (< 0.1 % per 100 time units) towards
Richard's 2.819; against the DNS c∞ Lavalle is 6–15 % fast everywhere. C5: h_m 3–4 % high at the Γ = 193 points (13 % at
β 5.6°); at the two lowest-Ca points (Γ = 3400, 10 000) h_m is 23 % and 36 % low, with the capillary ripples reaching
far ahead of the crest. Without the safeguard both ML models mostly have no steady solitary wave: so far 35 of 90 lumped
and 33 of 90 ΔM_x + ΔT_w runs blew up, mostly at Re ≥ 40, after the crest ran away (h_m 5–7); a rerun at half dt blew up
later (t = 62 against 37) with the same runaway, so this is the closure, not the time step. No sg2 run and no Lavalle
run blew up. Unsafeguarded blow-ups are entered in the C2 table as "no steady wave".

**C2/C5 status 20 Dec and how they are used.** Base models (lumped and ΔM_x + ΔT_w), 354 of 378 runs finished: every sg2 model and seed gives
Lavalle's speed (C2 median error 0.093–0.104, C5 speed 0.102–0.106), as expected. Unsafeguarded: steady waves almost
only at the C5 points near Re 10; every seed blows up at Re 120, 200 and 250 and most at Re 40–80. Linqxx (job
56155841, rescored 20 Dec with 99 of 180 finished, `solitary_table.py linqxx`): the same. All 35 finished sg2 runs are
steady at Lavalle's speed (C2 0.104). Unsafeguarded: of 64 finished runs 31 blew up, 14 are unsteady and 19 steady
(26 still running); seed 0 is worst (11 of 16 finished runs blew up). Steady waves are almost only near Re 10: one C2
case each for seeds 1 and 2 (c error 0.12 and 0.16). C5 where steady, per seed 0–4: n = 4, 4, 5, 2, 2, median c error
0.29, 0.19, 0.13, 0.19, 0.23, median h_m error 0.02, 0.09, 0.02, 0.30, 0.34; no better than ΔM_x + ΔT_w
(c error 0.07–0.34). So the linear q_xx
term fixes the neutral curve but not the crest runaway. Use (decided 20 Dec): the unsafeguarded marches give A4(b);
the sg2 marches are reported once, as the Lavalle fallback, and do not enter the ranking. C2/C5 therefore no longer
separate the ML models; the C rows that rank are C1, C3 and C4.

**C3 result (22 Dec, `scripts/paper/c3_tails.py`, job 56354150).** At each of the ten §3 cases and the DNS solitary
speed c = 3 c∞(Fr⁻²), the roots of D(k, k c) = 0 (k = −iλ): the back-tail eigenvalue λ₁ (real, > 0) and the front-ripple
pair λ₂ (Re < 0). OS by Newton on the shooting determinant from the Lavalle root (tail) and by continuation in Ca from
Ca/10⁴ (ripples); each model by the homotopy F_lav + s (F_model − F_lav), s: 0 → 1, with the B3 linearisation.
Tail length 1/λ₁, error against OS over the 8 in-range cases, median (max) per seed:

| model | median | max |
| --- | --- | --- |
| Lavalle | 0.120 | 0.120 |
| lumped seeds 0–4 | 0.045–0.068 | 0.089–0.099 |
| ΔM_x + ΔT_w seeds 0–4 | 0.049–0.053 | 0.088–0.096 |
| linqxx seeds 0–4 | 0.036–0.053 | 0.085–0.096 |

Every model's tail is too short; the closures halve Lavalle's 12 % error. The ML models are close; linqxx leads by
about a point, most clearly at Re 120 β 45° (1–2 % against 4–5 %), Re 200 β 6.4° and Re 80 Ca 0.005. At Re 250
(extrapolation) the seeds scatter widely (up to +200 % for linqxx), reported only. Ripples: at our δ the OS ripple root
is short (at Re 120 λ₂ ≈ −9.6 ± 45i, wavelength 0.14 h_N, decay within 0.1 h_N), outside long-wave validity for every
model and below the ROM grid; decided 22 Dec to score λ₂ only where |Im λ₂^OS| ≤ 4, which is Re 10 alone
(OS −0.69 ± 3.48i). There all models, Lavalle included, miss it alike (decay 80–87 % too slow, wavenumber 43 % low), so
the ripples do not separate the models. C3 ranks on the tail length.

**Periodic growth metric (22 Dec, `scripts/paper/periodic_growth_check.py`).** The C1 "growth" of the periodic boxes is
not linear: the boxes start at 2|h_n| = 0.02 and the fit runs from t = 15 until 2|h_n| = 0.25, so it measures early
nonlinear growth at amplitudes ≈ 0.06–0.25 (the DNS itself agrees with OS within 5 % on every box). There both
ΔM_x + ΔT_w variants grow too fast (linqxx 15–30 % above OS at Re 80–120; mean |growth/DNS − 1| 0.12–0.37 per seed,
ΔM_x + ΔT_w seed 0 0.19) while lumped tracks the DNS (0.04–0.10); at strictly linear amplitude (comb, B2) linqxx is
the best. This is the same finite-amplitude over-amplification as the crest overshoot in C4 and the crest runaway in
the solitary and comb runs. Figure 11 panel (d), which plotted this metric as linear growth, was removed (22 Dec);
the metric stays in C1 as early nonlinear growth. So the choice between lumped and linqxx is a trade-off: linqxx has
the right linear growth, cut-off and tails (B2, B3, C3); lumped has the right finite-amplitude growth and crest height
(C1 growth, C4 crest ratio); broadband is level.

### Stage D: compromise and reporting

- One table with every criterion of B and C for Lavalle, lumped and ΔM_x + ΔT_w (seed rule model and 5-seed
  mean ± sd), marking the better model per row; Stage A as a pass/fail column.
- The choice is stated as a compromise in Richard's words: no target is best on every criterion; ΔM_x + ΔT_w is
  chosen if it is better on the nonlinear criteria that matter in the drag–inertia regime (solitary-wave speed,
  tails and ripples, crest height, oracle horizon), with linear errors that remain far below Lavalle's. The lumped
  model is reported as the alternative that is better on linear growth and profile shape. *With five seeds, C1 and
  C4 alone no longer clearly favour ΔM_x + ΔT_w (§1); the decision waits on C2–C3. If they do not favour it, the text
  must say so plainly.* (20 Dec: C2 is no longer a ranking row, see "Role of the safeguard"; the nonlinear rows that
  rank are C1, C3 and C4, and the decision now rests on them, Stage B and A4(b).)
- Physical structure (A2) enters only in the discussion: the closure-term MLPs are more explainable, which supports
  them if they also perform better; it is not used to break a tie.
- Validation only (reported once, never used to choose): periodic test and extrapolation subsets, broadband held-out
  statistics (including the crest height–speed distribution of tracked humps, DNS vs ROM, shared with Table 3b),
  dense restarts, two-wave merging.

**Stage D result (23 Dec, `scripts/paper/rank_table.py`; `paper/scores/stage_d.csv`, `seed_rank.csv`).** Each model shows its
seed by the rule below. Relative errors, lower is better except the horizon; C1 is the median over the 11 validation boxes.

| row | Lavalle | lumped s1 | ΔM_x + ΔT_w s1 | linqxx s0 | five-seed mean ± sd: lumped / ΔM_x + ΔT_w / linqxx |
| --- | --- | --- | --- | --- | --- |
| B2 comb growth, Re 120 / 200 | 0.273 / 0.362 | 0.111 / 0.146 | 0.090 / 0.147 | **0.027 / 0.043** | Re 120: 0.110 ± 0.004 / 0.098 ± 0.011 / 0.031 ± 0.007 |
| B3 cut-off k_c | 0.045 | 0.098 | 0.095 | **0.027** | 0.107 ± 0.008 / 0.099 ± 0.014 / 0.028 ± 0.005 |
| B3 peak growth | 0.101 | 0.0066 | 0.0079 | **0.0065** | 0.007 ± 0.001 / 0.008 ± 0.001 / 0.009 ± 0.004 |
| C1 growth (early nonlinear) | 0.360 | **0.055** | 0.158 | 0.173 | 0.064 ± 0.025 / 0.103 ± 0.068 / 0.239 ± 0.170 |
| C1 crest | 0.186 | 0.062 | 0.040 | **0.010** | 0.046 ± 0.015 / 0.038 ± 0.011 / 0.028 ± 0.011 |
| C1 trough | 0.223 | 0.142 | 0.084 | **0.066** | 0.124 ± 0.034 / 0.114 ± 0.037 / 0.080 ± 0.020 |
| C1 profile e_h | 0.174 | **0.070** | 0.085 | 0.079 | 0.068 ± 0.008 / 0.093 ± 0.014 / 0.079 ± 0.011 |
| C3 tail length | 0.120 | 0.045 | 0.052 | **0.036** | 0.053 ± 0.009 / 0.052 ± 0.001 / 0.046 ± 0.007 |
| C4 oracle aligned error | 0.498 | **0.262** | 0.288 | 0.292 | 0.271 ± 0.021 / 0.295 ± 0.041 / 0.313 ± 0.027 |
| C4 oracle crest ratio error | 0.313 | **0.050** | 0.103 | 0.122 | 0.050 ± 0.018 / 0.134 ± 0.036 / 0.145 ± 0.051 |
| C4 horizon | 2.5 | 20.3 | **36.7** | 25.6 | 23 ± 11 / 27 ± 9 / 20 ± 4 |
| mean rank of the three models | | 2.00 | 2.47 | **1.53** | admissible-seed means: 1.93 / 2.37 / 1.70 |

Linqxx has the lowest mean rank through B2, B3 and C3, which are all linear properties. On the two finite-amplitude criteria
lumped ranks first or level (C1: 1.67 / 2.33 / 2.00; C4: 1.67 / 1.67 / 2.67). The paper must state it as this trade-off.

### Seed rule

Decided 18 Dec: rule (a), the best seed on the Stage B + C criteria among the seeds that pass Stage A, combined by mean
rank (accepted 18 Dec): rank the seeds on each B and C row (validation cases only) and take the lowest mean rank;
ties go to the C rows. The same rule is applied to both models. From 20 Dec the C rows in the mean rank are C1, C3 and
C4; C2 and C5 are left out (safeguarded: Lavalle by construction; unsafeguarded: mostly no steady wave).

## 5. Status of the runs

ΔM_x + ΔT_w seeds 3–4 (trained 17 Dec), evaluation submitted 18 Dec, same settings as seeds 0–2 (double precision):

| job | runs | status at drafting |
| --- | --- | --- |
| 55950815 | oracle, uniform, comb ×3 (10) | oracle done and scored; comb Re120/Re200 for seeds 3–4 running at last check |
| 55950817 | periodic boxes, 26 per seed (52) | all but seed 4 Re20 k 0.085 done; rescored 18 Dec (five seeds, §1) |
| 55950818 | broadband held-out (14) | running at last check |

Seeds 5–9 also exist (only the Re250 box has been run for them); not used unless requested.

## 6. Work and cost

| Item | Cost |
| --- | --- |
| Rescore seeds 0–4 with `score_controlled.py` | minutes, after the runs |
| B3 neutral curves from the trained networks | analysis, about an hour to write |
| C2 steady solitary-wave solver for the ROM, Lavalle check, 10 cases × (Lavalle + 2 models × 5 seeds) | about a day to write and check; each solve seconds to minutes (1D), CPU |
| C3 tail eigenvalues, OS and linearised ROM | a few hours; reuses the OS solver and `os_dispersion.py` |
| A3 flux-sign check | minutes |
| Broadband crest tracking (validation) | a few hours to write, shared with Table 3b |
| C5 hump height and speed | reference digitised (done); 8 ROM solves per model and seed once the C2 solver exists; own DNS in reserve |

## 7. Changes to the paper plans once agreed

- New `00-argument_v5.md` (v4 untouched): final model ΔM_x + ΔT_w; selection by the procedure above.
- `08-evaluation-metrics.md` §4 replaced by a pointer to this document.
- §2 formulation: target definition (ΔM_x + ΔT_w), lumped residual as the alternative.
- §4 learned closure: target choice argued by Stages A–D; ΔP_x paragraph (not reliably extractable yet; the
  extraction work of `docs/results/dpx-closure.md` is the route to adding it).
- §5 results: headline numbers for ΔM_x + ΔT_w seed (rule) and 5 seeds; Tables 2–3 swap the roles of lumped and
  ΔM_x + ΔT_w; new table for Stage D; a table of solitary-wave speeds in the form of Richard's Table 1 (C2); figures
  for B3 and C3.
- §6 discussion: the compromise, the drag–inertia regime argument, physical structure of the closure-term MLPs (A2),
  seed robustness, Re250 behaviour.

## 8. Decisions (Krishna, 18 Dec) and open points

 1. Stages A–D and the split between selection (B, C) and validation (broadband, test subsets): accepted, subject to
    the revisions above.

 2. A Stage A failure excludes the seed, not the whole model.

 3. Solitary waves: use published data first (Chakraborty's c∞ for speed, OS for tails); new DNS only if needed. Hence
    C2 and C3 are ROM-only and C5 is in reserve.

 4. Seed rule (a).

 5. Physical structure (A2) is a discussion point, not a criterion.

 6. Seed rule combines the B and C rows by mean rank.

 7. Chakraborty's δ = 10 points digitised now (C5 table, §4).

 8. (18 Dec) C2/C5 by time-marching the ROM for every model; the Newton solver is kept for Lavalle as a check.

 9. (19 Dec) A3 counts in-range cases only; extrapolation failures are reported with the validation results.

10. (20 Dec) Safeguard in the evaluation: rank on the safeguarded model only where the safeguard is mostly inactive,
    and report its activity per row; behaviour without the safeguard is A4, with A4(b) the unsafeguarded solitary
    blow-up rate per seed (reported, not excluding); safeguarded C2/C5 are reported as the Lavalle fallback and
    left out of the ranking and the seed rule. No lighter-safeguard solitary test.
11. (20 Dec) linqxx is the provisional final model: it leads so far, but the choice is confirmed only after the
    remaining tests below are complete for all three candidates. Until then ΔM_x + ΔT_w stays in every comparison.

12. (23 Dec) **linqxx is the final model** (user), after the step-burst models were compared at five seeds. This closes the
    open point below, kept for the record. The Stage D table and the seed followed the same day (decision 13).

13. (23 Dec) **Reported seed: linqxx seed 0**, by rule (a). Admissible seeds 0, 2, 3, 4 (seed 1 fails A3); mean rank 1.70, 2.80,
    3.02, 2.48. Each criterion counts once, its sub-metrics averaged; growth is inside C1 only. Seed 0 also wins under all 11
    other weightings tried. The comparison models use seed 1 each (lumped 2.23 against 2.27 for seed 3; ΔM_x + ΔT_w 2.27
    against 2.45 for seed 0): these two are close calls, kept in 6 of 11 weightings.

Open until 23 Dec: whether linqxx (five seeds trained and evaluated, 19–20 Dec) replaces ΔM_x + ΔT_w as the reported model. If it
does, B3 is no longer a limit of the model; if not, B3 is reported as a limit of the current inputs with the linqxx
result as the evidence. Still to do for the ranking: the A4(b) rescore when the solitary runs finish, then the Stage D table
(A3, A4(a), B2, C3, C4 and the safeguard activity done 20–22 Dec). The periodic growth finding (22 Dec) makes this a
trade-off between linqxx (linear) and lumped (finite amplitude), not a clear win for linqxx. Per decision 11, linqxx is provisional until these are done.

Remaining before the final choice (status 20 Dec):

| item | what | status |
| --- | --- | --- |
| A3 linqxx | flux band on the 22 periodic + 7 broadband in-range cases, seeds 0–4 (`a3_admissibility.py`) | done 20 Dec: seed 1 fails, excluded |
| A4(a) linqxx | oracle pass/fail, seeds 0–4 | done 20 Dec: all five pass |
| A4(b) | unsafeguarded solitary blow-up rate, all models | partial: base 354 of 378, linqxx 99 of 180 (31 of 64 unsafeguarded blew up); runs in 55975096 and 56155841 |
| B2 linqxx | comb test vs OS | done 21 Dec (linear fit window): about 3× closer to OS than base models at Re 120/200; ΔM_x + ΔT_w seed 0 runs away (no Re 200 value) |
| C3 | tail and ripple eigenvalues, all candidates | done 22 Dec: tail length ranks (linqxx by about 1 point); ripples only at Re 10, where all models miss alike |
| C4 | oracle shape, crest ratio, horizon, all candidates | done 21 Dec: linqxx no better than base models; lumped best crest ratio |
| Rule 10 | sg2 activity on broadband and periodic, all candidates | done 21 Dec: periodic inactive (3–6 of 110 runs, the active ones are A3 failures); broadband active in 11–21 of 35 |
| Stage D | rank table (B2, B3, C1, C3, C4) and seed choice | done 23 Dec: linqxx seed 0 |

# The new evaluation procedure: what we did on 18–19 Dec 2026, and why

_Written for Krishna, to understand the move to a Richard/Chakraborty-style evaluation of the closure models, the solitary-wave machinery built for it, and the first Stage A result. Plan, criteria, reference tables and decisions: `docs/paper-writing/09-model-evaluation.md`. Scripts: `ml/structured_closure/solitary.py` (Newton), `scripts/paper/solitary_march.py` and `run_solitary_march.sh` (time-march), `scripts/paper/a3_admissibility.py` (A3), `scripts/paper/check_closure_replica.py`; ROM options: `rom/lavalle-cpp` (SOLITARY). Reference data: `datasets/reference/chakraborty2014_digitized.csv`._

---

## Part 1. The short version

- **The problem.** With five seeds each, no candidate wins on every periodic-validation metric: lumped is better on growth and profile shape, ΔM_x + ΔT_w on crest and trough height and the early oracle. Preferring ΔM_x + ΔT_w for Paper 1 needs a procedure a referee would accept.
- **The procedure** (from Richard et al. 2019 and Chakraborty et al. 2014): Stage A admissibility (pass/fail per seed), Stage B linear properties against Orr–Sommerfeld, Stage C nonlinear properties (above all the speed of the model's own solitary waves against Chakraborty's DNS), Stage D a stated compromise. Seed chosen by mean rank over the B and C rows among seeds that pass Stage A.
- **References.** Chakraborty's c∞(Fr⁻²) is a DNS speed reference for all ten of our cases (C2). Their δ = 10 DNS points, digitised from the PDF's vector paths, give eight (c, h_m) points (C5). Lavalle's model is Richard's "MIME, C1 = 1" row: c∞/3 = 2.819 on a vertical wall, 10 % above the DNS 2.560.
- **Solitary waves by Newton iteration:** works for Lavalle (vertical c/3 = 2.818 against Richard's 2.819; Re 20 β 45° 2.7665). For the ML closures the closure homotopy hits a turning point at s = 0.31 without the safeguard, and with sg2 the speed stays at Lavalle's. So C2/C5 come from **time-marching one hump in the C++ ROM** for every model; Newton stays as the Lavalle check.
- **Time-march settings.** Box 100 Re (the steady wave has a back plateau about 22 Re long), starting hump amplitude 2 and width 5 Re, damping band moving with the crest, t_end up to 3000. The explicit capillary time-step limit scales as √We: dt = min(0.01, 0.0066 √We), tested stable to 1.5× at the lowest We.
- **B3 (neutral curve).** The ML models get peak growth within 1 % of OS (Lavalle 10 %) but overshoot the cut-off by about 10 % median, 30 % at Re ≳ 50 (Lavalle 4.5 %). The current inputs cannot do better; adding q_xx fixes it but costs nonlinear accuracy.
- **No steady wave without the safeguard.** About 70 of the 180 unsafeguarded ML marches blew up so far (crest runaway, not the time step); none with sg2 and none for Lavalle, whose marched speed matches Newton to 0.01 %.
- **Production.** 378 runs (18 cases × Lavalle + 10 ML models with and without sg2), submitted 19 Dec as jobs 55975096 and 55975097; about two days of running.
- **First result, A3 (mean-flux check, in-range cases only):** Lavalle, lumped seeds 0–4 and ΔM_x + ΔT_w seeds 0–3 pass; ΔM_x + ΔT_w seed 4 fails and is excluded. Every flux failure, in range or not, is ΔM_x + ΔT_w with the film nearly drying out (h_min ≈ 0.02–0.04). First evidence that ΔM_x + ΔT_w is less robust than the lumped model.

---

## Part 2. Why the evaluation changed

Until 17 Dec the final model was the one with the best periodic-validation scores. With five seeds of each candidate
that rule no longer gives a clear answer. The lumped target (`mlp_lumped_s0.5_L10_ext22_osfull`) is better on linear
growth (error 0.064 ± 0.025 against 0.103 ± 0.068) and on profile shape (e_h 0.068 against 0.093). The ΔM_x + ΔT_w
target (`abl22_tgt_mxtw_osfull`) is better on crest and trough height and on the early oracle. Since 18 Dec, ΔM_x + ΔT_w
is the preferred model for Paper 1, because its closure terms are physically identifiable and ΔP_x can be added to
them later. A preference is not an argument, so the choice has to be made by a procedure a referee would accept.

Two papers face exactly this situation and resolve it in the same way. Richard, Gisclon, Ruyer-Quil and Vila (2019)
choose among consistent two-equation film models by first discarding inadmissible models. They then test one
nonlinear property, the speed of solitary waves in the high-Re limit, against the DNS of Chakraborty et al. (2014),
and linear properties (neutral curves and wave speed) against Orr–Sommerfeld. Finally they state a compromise, since
no model wins everywhere. Chakraborty, Nguyen, Ruyer-Quil and Bontozoglou (2014) select among film models using
steady solitary waves: speed and hump height against δ, the high-δ limiting speed c∞, and the eigenvalues that set
the tail and the front capillary ripples. We adopted their structure.

## Part 3. The procedure

Each candidate model (Lavalle, lumped, ΔM_x + ΔT_w) and each of its seeds 0–4 goes through four stages.

**Stage A, admissibility, pass or fail.** A1 is that the flat film stays exactly flat. A3 is that every in-range
periodic box and broadband case finishes with finite h, h > 0 and a mean flux q̄ within 20 % of the DNS. A4 is that the
oracle runs stably without the `_sg2` safeguard. A seed that fails Stage A is excluded from its model: it cannot be
the reported seed, and the failure is listed in the final table. The model itself stays in the comparison with its
remaining seeds. Physical structure of the closure (A2) is not a criterion; it enters the discussion.

**Stage B, linear properties, against Orr–Sommerfeld.** B1 is temporal growth in the periodic boxes, B2 spatial growth
over the band (comb tests), B3 the neutral curve and phase speed along it, as in Richard's figures 3–4.

**Stage C, nonlinear properties.** C1 is the saturated periodic waves, and C4 the long-time oracle (shape, phase,
predictability horizon). Three tests are new:

- **C2**, the speed of the ROM's own solitary waves, compared with Chakraborty's c∞ for our ten cases. This is our
  version of Richard's Table 1.
- **C3**, the tail and ripple eigenvalues against Orr–Sommerfeld.
- **C5**, solitary-wave speed and height at the parameters of Chakraborty's δ = 10 DNS points.

**Stage D, compromise and reporting.** One table with every B and C criterion, the better model marked per row,
Stage A as a pass/fail column. The ΔM_x + ΔT_w model is chosen if it is better on the nonlinear criteria that matter
in the drag–inertia regime, with linear errors still far below Lavalle's; if it is not, the text says so plainly.

**Seed rule.** Among the seeds that pass Stage A, rank the seeds on every B and C row (validation cases only); the
reported seed has the lowest mean rank, ties going to the C rows. The same rule applies to both models.

## Part 4. Where our cases sit, and what the published data can supply

With our Nusselt scaling, Chakraborty's reduced Reynolds number is δ = 3Re(3Ca)^{1/3} and their speeds are ours
divided by 3. All ten of our cases have δ ≈ 9–230 and Fr⁻² ≤ 0.04: deep in the drag–inertia regime, close to the
vertical-wall limit. This is where Chakraborty find two-equation models least reliable, which is why a closure
correction is worth having and why the nonlinear criterion should carry weight.

From the published work we can use:

- **Speed.** At high δ the solitary speed reaches a plateau c∞ that depends only on Fr⁻². Chakraborty's Table 2
  (DNS: 2.560, 2.235, 1.860, 1.438, 1 at Fr⁻² = 0, 0.1, 0.2, 0.3, 0.4) is therefore a DNS reference for all our
  cases. For non-vertical cases we interpolate between the table entries, and take the spread of linear and cubic
  interpolation as the uncertainty.
- **Hump height.** Only given in figures, at δ ≤ 10, where it depends on Γ. We digitised their δ = 10 DNS points
  (figures 3, 11, 12) from the vector paths of the PDF, which gives eight (c, h_m) reference points. Calibration: the
  same DNS appears in two figures and agrees to 0.001. Six of the points fall in or next to our training range
  (Re ≈ 9–11); two (Re 20 and 27 at Ca 0.0015 and 0.0006) are extrapolation in Ca. Data:
  `datasets/reference/chakraborty2014_digitized.csv`.
- **Tails.** Chakraborty compute them from Orr–Sommerfeld at the wave speed, so we compute the reference ourselves
  (C3, not started).

Checking Richard's Table 1 in the PDF: Lavalle's model is their "MIME, C1 = 1, F1 = 2λ²h⁵/225" row, with
c∞/3 = 2.819, 2.492, 2.117, 1.654, 1 at Fr′⁻² = 0 to 0.4. That is 10 % above the DNS on a vertical wall. It is the
baseline the ML closures have to improve on.

## Part 5. Building the C2/C5 solver

### First attempt: steady solitary waves by Newton iteration

Chakraborty compute their waves as steady travelling-wave solutions. We did the same for the ROM: in the frame
ξ = x − ct, the ROM becomes an ODE system in h with the speed c as an eigenvalue, solved by Newton iteration in a
periodic box with the crest pinned and h = 1 far away (`ml/structured_closure/solitary.py`). Getting there took
several pieces:

- A starting wave from a short time-march at a lower δ with the same Γ.
- An exact rescaling to unit substrate. A wave on substrate a at (Re, Ca) is a wave on substrate 1 at (Re a³, Ca a²),
  verified to 10⁻¹².
- Continuation in (log Re, log Ca) to the target case, with the box lengthened until the tail had decayed to 10⁻³.
- A hump counter that ignores the large front capillary ripples.

For Lavalle it works and agrees with the literature:

| Case | c/3 | Reference | h_m |
|---|---|---|---|
| Vertical wall (Re 80 and Re 120) | 2.818 | Richard's 2.819 | ≈ 3.45 |
| Re 20, Ca 0.01, β 45° | 2.7665 | DNS 2.509 (+10.3 %) | 3.40 |

Halving dx changes c by 0.002 %. The vertical cases, however, stall at δ ≈ 24 whatever the box length or grid, with
a near-singular Jacobian.

For the ML closures it fails in an informative way. We first checked that the Python copy of the closure matches the
C++ ROM to 10⁻⁸. Then we switched the closure on gradually, from Lavalle (s = 0) to the full closure (s = 1), at
Re 20, β 45°, for ΔM_x + ΔT_w seed 0:

- **Without the safeguard**, the continuation stops at s = 0.31. The speed is falling and the Jacobian's smallest
  singular value drops to 4 × 10⁻⁵, with its null vector at the crest. This is a turning point: the full
  unsafeguarded closure appears to have no steady solitary wave there.
- **With sg2**, it reaches s = 0.81 with c = 8.296, essentially Lavalle's 8.295, because the safeguard fades the
  closure out above h ≈ 2.7–3.0 and these crests are at h ≈ 3.4. The closure acts mostly in the front ripples, about
  7 units ahead of the crest.

The steady-wave route therefore cannot give C2 for the ML models. Decision of 18 Dec: **time-march every model in
the C++ ROM; keep the Newton solver for Lavalle as a check.**

### Second route: marching one hump in time

The C++ ROM (`rom/lavalle-cpp`) gained a SOLITARY option set: a Gaussian initial hump, a damping band that moves with
the crest, and a crest log (`crest.csv`: time, unwrapped crest position, h_m, the box mean h, and the largest |h − 1|
ahead of the crest). The flat film is unstable, so without damping the substrate would grow new waves. The band,
a quarter of the box wide and centred half a box from the crest, relaxes the film there back to h = 1, q = 1. Runs are
written and summarised by `scripts/paper/solitary_march.py` and run by `scripts/paper/run_solitary_march.sh`; c is the
slope of a linear fit to the crest position over the last 100 time units, and the drift is its change from the
previous 100.

A first Lavalle validation at Re 20, β 45° showed the method converging towards the Newton answer: c/3 = 2.700 at
t = 1500 against 2.7665, still rising 0.6 % per 100 time units, h_m 3.36 against 3.40. It also showed two things that
changed the settings:

1. The steady wave is long. Behind the crest is a plateau at h ≈ 3.3 that ramps down to the substrate over about 450
   units (22 Re). The damping band supplies the mass the wave gathers: the box mean rose from 1.02 to 1.385. In a box
   of 60 Re the back of the wave reached the band, so the box is now 100 Re.
2. The approach is slow from a small hump. The production runs start from a hump of amplitude 2 and width 5 Re,
   roughly 80 % of the converged wave's mass, and run to t = min(3000, max(1500, 150 Re)).

### The time step

The ROM is explicit (RK4), and the surface-tension term limits the step. A first test at the most demanding cases
showed blow-ups within the first time unit at the lowest Weber numbers, even for Lavalle at the old dt = 0.005.
Linearising the capillary term gives grid-scale waves with frequency ω ≈ k²(h/We)^½, so the limit scales as √We. The
tests fit that scaling. The production rule is dt = min(0.01, 0.0066 √We). A check at the four lowest-We cases
(We = 0.017–0.095, Lavalle) was stable at this dt and at 1.5× it; h_m agreed between the two to 0.02 % except at
Re 11.4, where it differed by 3 %, so the rule keeps the smaller step. The ML-closure version of that check is
queued. OpenMP threads barely help (2 → 8 threads, 1.4×), so each run uses one CPU.

### Production runs (submitted 19 Dec)

There are 378 runs: 18 cases (10 for C2, 8 for C5) × (Lavalle + 10 ML models with and without the `_sg2`
safeguard). The ML models are ΔM_x + ΔT_w seeds 0–4 and lumped seeds 0–4. Estimated cost per run on one CPU is
1–13 h for Lavalle and 3–49 h for ML. The longest are Re 27 (C5, We 0.017) and Re 250. The three most expensive cases
run on `bala1s` (job 55975096, 63 runs), the rest on `bala1s-b` (job 55975097, 315 runs).

## Part 6. First Stage A result: A3, the flux check

`scripts/paper/a3_admissibility.py` reads every periodic box and broadband run of Lavalle and both models, seeds 0–4.
It checks completion, finiteness, h > 0, and the late-time mean flux against the DNS. Decision of 19 Dec: only
in-range cases count for A3; failures on extrapolation cases (Re 250, β 20°, Ca 0.002) are reported with the
validation results.

| Model | In-range result (22 periodic + 7 broadband per seed) |
|---|---|
| Lavalle | pass (largest flux error 4.9 %) |
| Lumped, seeds 0–4 | all pass (4.7–13.5 %) |
| ΔM_x + ΔT_w, seeds 0–3 | pass (7.1–11.4 %; seed 3 rechecked once its broadband runs finished) |
| ΔM_x + ΔT_w, seed 4 | **fail**, excluded: flux ratio 0.62 at Re 120 β 90°, 0.28 at Re 80 Ca 0.04 |

Extrapolation failures, all ΔM_x + ΔT_w, go in the validation section:

- seed 0 reverses the mean flux at Re 250 (ratio −0.40);
- seed 2 reverses it at Re 77 β 20° (−0.37);
- seeds 3 and 4 are out of band at Re 77 β 20° (0.33 and 0.34).

Every flux failure has h_min ≈ 0.02–0.04: the film nearly dries out between crests and the mean flux collapses with
it. The lumped model never gets there. This is the first evidence that ΔM_x + ΔT_w is less robust than the lumped
model, and it belongs in the Stage D compromise whatever C2 shows.

## Part 7. Linear check B3: the neutral curve

`scripts/paper/b3_neutral.py` computes, for Ca 0.005, 0.01, 0.02 and β 6.4°, 45°, 90°, the temporal cut-off wavenumber
k_c (growth rate zero) and the phase speed c_c there, from Re 10 to 300, for Orr–Sommerfeld and for each linearised
model. This is Richard's linear criterion. The model side reuses the dispersion relation of the OS training penalty,
which is quadratic in the frequency, so the roots are exact. A companion row, B3b, records the peak growth rate and its
wavenumber on the same grid. The safeguard does not act on a flat film, so each network gives one curve.

The result splits in two. Below the cut-off the ML models are excellent: the peak growth rate is within 0.65–0.95 %
of OS (median over 171 points per model), against 10 % for Lavalle. At the cut-off they are worse than Lavalle: they
stay unstable past the OS cut-off, so k_c is about 30 % too high from Re ≈ 50 (at Re 120, β 45°: 1.23 against 0.93),
and c_c is too high with it. Medians over the training range are k_c 8–12 % and c_c 5–7 % for both ML models, against
4.5 % and 1.0 % for Lavalle. At Re 20 all three agree with OS to within 3 %. ΔM_x + ΔT_w and lumped are
indistinguishable here, except that ΔM_x + ΔT_w has the worst outliers (seeds 1 and 4).

The cause is the input set, not the training. Fitting the best possible linear closure with the current inputs to
the whole OS band gives the same overshoot (k_c +8.7 % median, 34 % at Re 80–150). Adding q_xx removes it: the best
fit is then within 2.8 %, and the existing lumped + q_xx ablation reaches k_c 3 %, c_c 1 %, with the same growth
accuracy. But that ablation is worse in the closed loop than the final lumped model:

| periodic validation, seeds 0–2 | growth | trough | speed | e_h | broadband |
|---|---|---|---|---|---|
| lumped, final | 0.067 | 0.130 | 0.043 | 0.081 | 0.096 |
| lumped + q_xx | 0.083 | 0.187 | 0.055 | 0.099 | 0.151 |

So the better cut-off does not buy better nonlinear behaviour, and the extra nonlinear input costs accuracy. The
proposal (not yet decided) is to report B3 as a limit of the current inputs, with this evidence. The option kept open
is a closure in which q_xx enters only linearly, S = MLP(current inputs) + e(Re, Ca, β) q_xx, which would fix the
cut-off without a new nonlinear input; it needs retraining and has not been started.

Figures: `docs/results/figures/b3/` (one per Ca with k_c, c_c and peak growth against Re; an error scatter). These are
not in git; rerun the script with `--plot`.

## Part 8. First solitary-wave results (19 Dec, partial)

Lavalle's time-marched waves reproduce the checks. At Re 20, β 45°, c/3 = 2.7663 against Newton's 2.7665 and h_m 3.39
against 3.40. On a vertical wall the speed reaches 2.78 at Re 80 and is still creeping towards Richard's 2.819. Against
the DNS, Lavalle is 6–15 % too fast in every case, which is the known overshoot the closures are meant to fix. At
Chakraborty's δ = 10 points with Γ = 193 its hump is 3–4 % too high. At the two lowest-Ca points the capillary ripples
reach far ahead of the crest and h_m is 23–36 % low.

Without the safeguard, both ML models mostly have no steady solitary wave. So far 35 of 90 lumped and 33 of 90
ΔM_x + ΔT_w runs have blown up, mostly at Re ≥ 40, after the crest grew to h ≈ 5–7. Halving the time step only
delayed the blow-up (t = 62 instead of 37) with the same runaway, so it is the closure, not the numerics. This matches
the Newton result (a turning point with the full unsafeguarded closure). No run with the safeguard has blown up, and
neither has Lavalle. In the C2 table, unsafeguarded blow-ups appear as "no steady wave".

## Part 9. What is next

1. Score C2 and C5 when the sg2 marches finish (about 1–2 days from 19 Dec), with c/3 and h_m against the references,
   and plot c/3 against Fr⁻² with the DNS points.
2. Decide on B3: report as a limit of the current inputs, or test the linear-only q_xx closure on one seed.
3. C3, the tail and ripple eigenvalues.
4. The Stage D table and the seed choice by mean rank (ΔM_x + ΔT_w seed 4 excluded by A3); then the paper plans are
   updated as listed in §7 of the plan.

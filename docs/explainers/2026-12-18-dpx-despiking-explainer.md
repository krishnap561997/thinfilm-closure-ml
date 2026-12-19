# Despiking the pressure correction ΔP_x: what we did on 18 Dec 2026, and why

_Updated 18 Dec (late evening): the solver fix turned out to help only where the film is flat; on the solitary waves the remaining error comes from the extraction (Part 6). The solver change is dropped and the extraction will be fixed instead. Written for Krishna, to understand the ΔP_x work of 18 Dec: two failed workarounds, then a fix in the DNS solver. Technical results: `docs/results/dpx-closure.md` (sections dated 18 Dec). Plan, stages and job IDs: `docs/plans/dpx-dns-fix-plan.md`. Scripts: `scripts/dpx_despike/`; solver variants: `dns/tests/dpx_fix/`._

---

## Part 1. The short version

- **The problem.** The extracted pressure correction ΔP_x was unusable wherever the film is nearly flat, and at low Weber number everywhere. It was dominated by sharp spikes, and those spikes did not agree between meshes. This is why Paper 1 does not model ΔP_x as its own term and keeps it inside the lumped target.
- **What we already knew (3 Dec).** Each spike sits exactly where the free surface crosses a horizontal cell face. The jump is in the DNS pressure itself, in every liquid row, so no pressure-integration formula can remove it.
- **Two workarounds tried today, both failed:**
  1. *Rebuild the pressure from the velocity field* (vertical momentum balance) instead of using the DNS pressure. It fails because ∂ₜv carries the same spike: the projection step writes the pressure error into the velocity.
  2. *Average out the spike in time*, assuming it flickers. It works at We 1.2, but at low We the spike is static in time, so averaging cannot separate it from the signal.
- **The fix, in the solver.** We changed one ingredient at a time:
  - gravity in "reduced" form (`reduced.h`): no change;
  - tighter Poisson tolerance: no change;
  - plain VOF with balanced-force surface tension and height-function curvature (`two-phase.h` + `tension.h`), instead of CLS-VOF with the integral surface-tension formulation (`two-phase-clsvof.h` + `integral.h`): **the spike shrinks about 150×, but only the flat-film part of the problem goes away** (see below).
- **Checks so far.**
  - A 10-time-unit broadband restart at We 0.2: the spike is gone (face ratio 1.26 vs 10.6). The wave statistics agree with the old solver to within 0.5 %. The run is 2.7× faster.
  - Periodic boxes (finished): the spike is gone in all three boxes (face ratio 1.0, against 6.5–9 before). Linear growth and wave speed agree with the old solver to within 1 % and with Orr–Sommerfeld to within 5 %. The saturated waves match the old solver to 1 % at We 0.2 and 1.2; at We 0.08 they are about 3 % taller and faster. Halving the cell size changes the saturated waves by less than 0.2 %.
  - Inlet-outlet runs from a flat film (running): at We 0.2 the new solver grows solitary humps with capillary ripples from the inlet noise, at the same place and rate as the old solver (checked to t = 140 of 500).
- **But it does not fix the solitary waves (found later on 18 Dec).** Looking at the raw ΔP_x profiles rather than the face-ratio metric:
  - VOF still has face-crossing spikes, about 150× smaller than before. In the near-flat film that is enough: the small real ΔP_x can be recovered by filtering.
  - On the steep parts of the solitary wave (trough and capillary region), the noise is the same for both solvers and hardly changes with the mesh. It comes from how we extract the depth-integrated pressure, not from the solver.
  - The direct formula for I_p (∫∂ₓp dy) is off by 11 % on the steep parts, because its stencil reaches across the interface. The three liquid-only formulas agree to better than 0.5 %, so the low-passed signal is consistent; what remains is cell-scale noise above k ≈ 8 and the CLS spikes in the flat film.
- **What it means.** The flat-film spike is an artefact of the CLS-VOF surface tension, but the error that matters for the solitary waves is in the extraction. Decision: drop the solver change, fix the extraction on the existing CLS-VOF data. The ΔM_x + ΔT_w model is preferred over the lumped target (the lumped model drifts faster), so a clean ΔP_x is still the goal.

---

## Part 2. Background: what ΔP_x is and why it was a problem

- **ΔP_x** is the part of the depth-integrated pressure gradient ∫₀ʰ ∂ₓp dy that the Lavalle model does not capture. Lavalle includes the hydrostatic and capillary pressure and a viscous term; ΔP_x is everything else.
  - We extract it from the DNS as ΔP_x = −I_p − P_x,Lav, with I_p = ∂ₓ∫₀ʰ p_l dy − p_l(h) h_x (the "v2" liquid-pressure form, using only fully liquid cells).
- **Why it was a problem:**
  - In the near-flat film upstream it was 7× larger on the finer mesh (level 15 vs 14), and its spikes sat at the wrong wavelengths (k ≈ 1–1.7) compared with the waves (k ≈ 0.1–0.25).
  - In the broadband cases its rms was a median 15× (up to 150×) that of ΔM_x + ΔT_w, scaling as 1/We.
  - Where ΔP_x is large, the four extracted terms no longer added up to the true momentum residual S (correlation 0.35–0.6, against 0.89–0.96 elsewhere).
  - Adding it to the oracle helped only for the first few time units.
- **The 3 Dec diagnosis.** Binning I_p by where the surface sits inside its cell showed:
  - the spikes are 3–5× larger when the surface is within 0.1 Δ of a face than when it is mid-cell;
  - the DNS pressure jumps in every liquid row, wall row included;
  - local despiking and fit windows that vary continuously with h changed nothing.

  The conclusion then was that the error is in the solver, with three suspects: the CLS-VOF surface tension, the gravity body force, and the Poisson tolerance.

---

## Part 3. Workaround 1: rebuild the pressure from the velocity field

- **Idea.** In a thin film the pressure follows from the vertical momentum equation, integrated down from the surface:

  p(x, y) = p_l(h) + (cosβ/Fr²)(h − y) − ∫_y^h N dy′, with N = −(∂ₜv + u v_x + v v_y) + ∇²v/Re.

  If u and v are clean where p spikes, this pressure is clean too. The non-hydrostatic part of I_p becomes I_N = −∂ₓ∫₀ʰ y N dy.
- **Test** (`velocity_spike_diag.py`). On the eight data sets of the earlier diagnosis, we binned every field by the surface position in its cell, using ∂ₜv from the previous solver step stored in each snapshot. A field that does not care where the surface sits scores about 1.
- **Result.**
  - u and v themselves are fairly clean (ratio 1–5).
  - **∂ₜv spikes as much as ∂ₓp** (13–63, against 7–96 for ∂ₓp). The viscous term ∇²v also spikes in the row next to the surface.
  - The rebuilt I_N is as spiky as the original I_p.
  - On the waves, I_N does not even track the DNS pressure (correlation −0.6 to +0.4). Its ∂ₜv and advection parts largely cancel each other.
- **Why it fails.** The flow solver (a projection method) corrects the velocity with the pressure gradient at every step. A pressure error therefore becomes a velocity-tendency error in the same step, so the dynamics carry the spike. No rebuild from a single snapshot can remove it.

---

## Part 4. Workaround 2: filter the spike out in time

- **Idea.** Earlier lag correlations suggested the spike flickers (sign change between outputs 0.01 apart), while near-flat waves have periods of about 15. A short time average, taken in a frame moving with the waves, should remove the flicker and keep the waves.
- **Test** (`time_filter_dpx.py`). We used the four dense restarts, which store I_p every 0.01 for 10 time units, and applied top-hat filters of width T = 0.02–1, both Eulerian and in the wave frame (c ≈ 2.3–2.5 measured from h).
- **Result:**

  | case (We) | spike ratio: raw → wave frame T 0.5 | spike rms left |
  |---|---|---|
  | Re120 Ca0.01 (1.2) | 13.3 → 1.5 | 8 % |
  | Re40 Ca0.002 (0.08) | 72 → 16 | 6 % (the flickering part also dominates on the waves) |
  | Re20 Ca0.01 (0.2) | 10.6 → 10.4 | 66 % |
  | Re10 Ca0.01 (0.1) | 16.3 → 14.8 | 79 % |

- **Why it fails at low We.** In a near-flat film h barely changes, so a column whose surface sits near a face stays there for many time units. At low We the spike is static, in equilibrium with the flow. That pattern, static at low We and flickering at high We, already pointed at surface tension.

---

## Part 5. The fix: change the surface-tension discretisation

- **The suspect.** The production solver uses CLS-VOF with the *integral* surface-tension formulation (`integral.h`, Al Saud et al. 2018). Curvature comes from the level set, and the force is added as a face acceleration. It is **not balanced-force**: the discrete surface-tension force is not the discrete gradient of a pressure jump. So when the surface moves from one cell to the next, the force stencil changes in a way the pressure cannot balance exactly, and a pressure error appears.
- **Stage 0: four smoke tests** (Re20 Ca0.01, restart from t = 1500, 0.05 time units, one change each):

  | variant | change | spike rms vs base |
  |---|---|---|
  | A | gravity through `reduced.h` (cross-slope part as an interfacial potential) | 1.00 |
  | C | Poisson `TOLERANCE` 1e-4 → 1e-6 | 1.00 |
  | **B** | **VOF + `tension.h` (balanced-force, height-function curvature)** | **0.007–0.16** |

  Gravity and solver tolerance are ruled out; the surface-tension formulation is the cause.
- **Stage 1: 10 time units of B** against the existing dense run of the old solver (same dump, same forcing):

  | | old (CLS-VOF + integral.h) | new (VOF + tension.h) |
  |---|---|---|
  | near-face / mid-cell ratio | 10.6 | 1.26 |
  | short-wave rms near-flat / on the waves | 0.093 | 0.009 |
  | one-step momentum budget residual | could not be closed | 0.026 |
  | wall time (16 CPUs) | 2238 s | 836 s |

  - Wave statistics (mean, std, skewness, crest mean and 90th percentile, wavelength): within 0.5 % of the old solver. PDF distance 0.0008 std.
  - The two runs drift apart slowly, to 0.9 % of std h after 10 time units, far below the level 14/15 mesh floor.
- **Stage 2: periodic boxes** (your suggestion; finished 18 Dec).
  - *Why boxes:* the film starts near-flat (amplitude 0.01), so the linear stage is long. The growth rate has an Orr–Sommerfeld reference. Wave inception and saturation run with the new solver from t = 0 rather than being inherited. The 26 existing boxes are a free baseline. A box costs a few CPU-hours instead of tens.
  - *Boxes:* Re20 k 0.285 (We 0.2), Re40 Ca0.002 k 0.140 (We 0.08, the worst case), Re120 k 0.280 (We 1.2, control), and Re20 at half the cell size (mesh check).
  - *Results* (full runs, 250–300 time units; linear stage = wave amplitude below 0.25):

    | box (We) | face ratio: old → new | spike rms new / old | growth vs OS: old / new | budget residual (linear): old → new |
    |---|---|---|---|---|
    | Re20 (0.2) | 8.95 → 1.00 | 4 % | −2.8 % / −1.7 % | 0.97 → 0.08 |
    | Re40 Ca0.002 (0.08) | 6.49 → 1.01 | 0.2 % | −5.2 % / −4.9 % | 0.99 → 0.10 |
    | Re120 (1.2) | 7.63 → 0.98 | 5 % | −4.3 % / −3.8 % | 0.58 → 0.014 |

    (The face ratios from the first few time units, 16.7 / 374 / 7.8, were higher because the linear stage had barely begun.)
  - *Saturated waves* (last 20 % of each run), new solver against old:
    - Re20 and Re120: crest height within 1 %, crest-aligned mean profile within 0.1 % (Re20) and 1 % (Re120), wave speed within 1 %.
    - Re40 Ca0.002: crest 1.558 vs 1.511 (+3 %), late wave speed 2.051 vs 1.992 (+3 %), mean profile differs by 8 %. At the lowest We the curvature method matters more for the large saturated humps; the inlet-outlet run below and a finer box would tell whether the new or the old solver is closer to converged.
    - In the late stage both solvers close the one-step budget equally well (0.02–0.03).
  - *Mesh check* (Re20 box, cell size halved, 0.025 vs 0.05): the saturated wave is the same on both meshes. Crest height 1.299–1.311 vs 1.301–1.309, trough 0.417–0.421 vs 0.418–0.422, std of h 0.271–0.279 vs 0.271–0.277 over t = 100–250 (agreement within 0.2 %). The saturated wave is not perfectly steady: its std breathes between 0.271 and 0.279.
    - A pointwise comparison of the smoothed pressure term between the two meshes first gave large differences (rel. L2 0.33 in the linear stage, 1.26 saturated). Those came from a phase offset the alignment did not remove, not from the mesh. The script now aligns each pair of snapshots by cross-correlating h (commit 0cd3b44). Realigned, the smoothed pressure term G_0.5(I_p − I_static) agrees between meshes to 0.078 (rel. L2, median) on the saturated waves, with h to 0.007. In the linear stage it is 0.33 (h 0.023): there the waves are tiny (amplitude below 0.25) and the non-static pressure is a small difference of large terms, so a fixed absolute error weighs more.
- **Stage 3: inlet-outlet from a flat film** (your request, started 18 Dec, job 55916204; overtaken by Part 6).
  - *Why:* an earlier attempt with plain VOF did not reproduce solitary waves and capillary ripples. The restart test (Stage 1) inherited developed waves, and the boxes start from a single clean mode, so neither tests wave inception from inlet noise.
  - *Set-up:* `dns/tests/dpx_fix/filmflow0_vof.c`, the production inlet-outlet code with only the surface tension changed, same inlet noise and seed, L 800, level 14, to t = 500. Cases Re20 Ca0.01 (We 0.2) and Re40 Ca0.002 (We 0.08, strongest ripples). Checker: `scripts/dpx_despike/inlet_vof_check.py`.
  - *An inlet detail that matters:* with CLS-VOF the level set fixes the film thickness at the inlet. Plain VOF needs its own inlet condition on the volume fraction (`f[left] = dirichlet(f0)`), otherwise the inflow thickness floats. The Stage 1 restart did not have it (a small flaw, over 10 time units). If the earlier VOF attempt also lacked it, that could explain the missing solitary waves.
  - *So far* (Re20, t ≤ 140): the inlet forcing is identical (difference 5e-9). Waves start at the same distance (x ≈ 70) and grow at the same rate; at t = 140 the new solver has 14 humps of crest 1.82 (old: 13 humps, 1.81), each with the same number of capillary ripples ahead of it (1.4 per hump within 15 units). Individual waves decorrelate after t ≈ 80, as expected for noise-driven waves, so the final comparison will be statistical (h PDF, crest heights, speeds over t ≈ 300–500).
  - Re20 should finish about 8 h after the check; Re40 Ca0.002 about 2 days.

---

## Part 6. Re-assessment: the face ratio missed two things

- **Residual face-crossing spikes with VOF.** The face ratio looks at features 0.5–2 film thicknesses long, the scale that had spoiled the smoothed CLS ΔP_x, and it was about 1.0 with VOF. It does not see isolated single-cell spikes. On the raw profile at t = 40 almost all VOF spikes sit within 0.1 cell of a face (95 % at L7, 73 % at L8; chance would be 20 %), with near-face / mid-cell rms 5–9 (CLS 20). They are about 150× smaller than CLS (median 0.0019 vs 0.29) and halve on the finer mesh. With VOF the small linear-stage ΔP_x (2 % of I_p, growing with the wave amplitude) survives smoothing and agrees between meshes to 8 %; with CLS the smoothed signal is 70× the real one.
- **No gain on the steep parts of the wave.** Noise (raw ΔP_x minus a k < 8 low-pass) by local slope, saturated wave at t = 250:

  | region (share of box) | CLS-VOF L7 | VOF L7 | VOF L8 |
  |---|---|---|---|
  | flat, \|h_x\| < 0.02 (11 %) | 0.049 | 0.0014 | 0.0005 |
  | moderate, 0.02–0.1 (58 %) | 0.0089 | 0.0033 | 0.0022 |
  | steep, 0.1–0.3: trough and capillary region (31 %) | 0.0125 | 0.0138 | 0.0117 |

- **Where the steep-region noise comes from.** Almost all of it is in ∂ₓ∫₀ʰ p_l dy (VOF L7: 0.0137, against 0.0006 for p_l(h) h_x). The column integral sums fully liquid cells up to h − 1.5Δ plus an extrapolated top piece; on a steep slope a column gains or loses a full cell every few columns, and the integral steps. The other formula, ∫₀ʰ ∂ₓp dy directly, is just as noisy there.
- **The two I_p formulas disagree, but only one is wrong.** After a k < 8 low-pass the direct form ∫∂ₓp dy differs from the Leibniz liquid form by 11 %, on both meshes and both solvers. Its 5-point x-stencil crosses the interface near the top of steep columns and picks up the capillary pressure jump; that error does not shrink with the mesh. Two other liquid-only forms (∂ₓp only where the whole stencil is liquid; and the Leibniz form blended so it is continuous in h) agree with the Leibniz form to 0.1–0.4 %. Their remaining cell-scale noise in the steep region (0.007–0.009) lies above k ≈ 8 and is removed by the low-pass.
- **The filter.** The real ΔP_x on the saturated wave lives below k ≈ 8 (L7 and L8 agree there; above, 93–100 % disagreement). G_0.5 cuts the peak by 60 % (0.049 vs 0.118). A spectral low-pass at k 8 (periodic) or G_0.1 (non-periodic) keeps the peak with the same mesh agreement.

## Part 7. What is still open

- **Fix the extraction (decided 18 Dec).** On the solitary waves the liquid I_p formulas are already consistent; the work is (1) a filter that keeps the k < 8 signal instead of G_0.5, and (2) removing the CLS-VOF face-crossing spikes in the flat film, checked against the VOF periodic runs as reference. Then linear-stage ΔP_x against OS, and regenerated training targets.
- **A smooth residual at low We.** The one-step momentum budget closes to 0.014 at We 1.2 but only to 0.08–0.10 at We 0.08–0.2 in the linear stage, with raw and smoothed residuals equal. So it is not spikes. Likely the same column-profile extraction near the surface (Part 6); to be rechecked with the fixed extraction.
- **Comparison with Orr–Sommerfeld for ΔP_x itself.** In the linear stage the extracted ΔP_x (recoverable in the periodic boxes) can be checked against its exact OS value; this is part of the extraction fix's pass criteria (median |ΔP_x| / |ΔM_x + ΔT_w| ≈ 0.04). Not done yet.
- **Decisions for later:**
  - VOF + `tension.h`: dropped (18 Dec). It helps only where the film is flat, not on the solitary waves.
  - Rerunning Paper 1's 22 training cases: not before the 15 Jan submission. Paper 1 keeps ΔP_x inside the lumped target, as now. A sentence in the paper can say that the spikes come from the surface-tension discretisation and vanish with a balanced-force scheme.

---

## Glossary

- **CLS-VOF:** coupled level-set / volume-of-fluid. A VOF method plus a signed distance function d, used here for curvature.
- **Balanced-force:** a discretisation in which the surface-tension force and the pressure gradient use the same stencil, so a static interface gives exact equilibrium and no spurious currents.
- **Height-function curvature:** curvature from column heights of the volume fraction; second-order accurate, Basilisk's default in `tension.h`.
- **Face ratio:** rms of the band-passed I_p when the surface is within 0.1 cell of a face, over the rms when it is mid-cell (0.4–0.6). About 1 means no artefact.
- **One-step budget residual:** ‖(q − q_prev)/Δt − RHS‖ / ‖(q − q_prev)/Δt‖ with the extracted terms; it is small only if the extracted pressure is consistent with the flow.

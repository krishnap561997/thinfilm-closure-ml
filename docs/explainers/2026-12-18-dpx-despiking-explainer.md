# Despiking the pressure correction ΔP_x: what we did on 18 Dec 2026, and why

_Written for Krishna, to understand the ΔP_x work of 18 Dec: two failed workarounds, then a fix in the DNS solver. Technical results: `docs/results/dpx-closure.md` (sections dated 18 Dec). Plan, stages and job IDs: `docs/plans/dpx-dns-fix-plan.md`. Scripts: `scripts/dpx_despike/`; solver variants: `dns/tests/dpx_fix/`._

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
  - plain VOF with balanced-force surface tension and height-function curvature (`two-phase.h` + `tension.h`), instead of CLS-VOF with the integral surface-tension formulation (`two-phase-clsvof.h` + `integral.h`): **the spike disappears.**
- **Checks so far.**
  - A 10-time-unit broadband restart at We 0.2: the spike is gone (face ratio 1.26 vs 10.6). The wave statistics agree with the old solver to within 0.5 %. The run is 2.7× faster.
  - Periodic boxes (preliminary, runs still going): the spike is gone in all three boxes. Linear growth and wave speed agree with the old solver to within 1 % and with Orr–Sommerfeld to within 4 %.
- **What it means.** The spike is a numerical artefact of the surface-tension discretisation, not physics. With the new solver ΔP_x can be extracted cleanly. Paper 1 is unchanged. The new solver is the candidate for all new DNS (Paper 2 onward). Whether to rerun Paper 1's training cases with it is a separate decision for after submission.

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
- **Stage 2: periodic boxes** (your suggestion; runs still going, numbers preliminary).
  - *Why boxes:* the film starts near-flat (amplitude 0.01), so the linear stage is long. The growth rate has an Orr–Sommerfeld reference. Wave inception and saturation run with the new solver from t = 0 rather than being inherited. The 26 existing boxes are a free baseline. A box costs a few CPU-hours instead of tens.
  - *Boxes:* Re20 k 0.285 (We 0.2), Re40 Ca0.002 k 0.140 (We 0.08, the worst case), Re120 k 0.280 (We 1.2, control), and Re20 at half the cell size (mesh check).
  - *So far* (first 11–44 of 250–300 time units):

    | box (We) | face ratio: old → new | growth vs OS: old / new |
    |---|---|---|
    | Re20 (0.2) | 16.7 → 1.46 | +2.6 % / +3.7 % |
    | Re40 Ca0.002 (0.08) | 374 → 2.4 | (fit window not reached) |
    | Re120 (1.2) | 7.8 → 0.94 | −3.8 % / −3.6 % |

  - Spike rms with the new solver is 0.1–3 % of the old. Wave speed agrees with the old solver to 0.4 %, and crest and trough heights to 0.2 %.

---

## Part 6. What is still open

- **The saturated waves and the mesh check** need the finished periodic runs (the half-cell run takes about 5 h). The key test is whether ΔP_x agrees between the two meshes. It did not with the old solver (level 15 / level 14 rms 6.7).
- **A smooth residual at low We.** The one-step momentum budget now closes to 0.02 at We 1.2 but only to 0.13–0.20 at We 0.08–0.2, with raw and smoothed residuals equal. So it is not spikes. Possible causes: the column-profile extraction near the surface, or the time-difference definition; it needs a look before ΔP_x is used as a training target.
- **Comparison with Orr–Sommerfeld for ΔP_x itself.** In the linear stage the extracted ΔP_x can now be checked against its exact OS value (median |ΔP_x| / |ΔM_x + ΔT_w| ≈ 0.04). Not done yet.
- **Decisions for later:**
  - VOF + `tension.h` as the solver for all new DNS (Paper 2, gas shear): recommended if Stage 2 passes.
  - Rerunning Paper 1's 22 training cases: not before the 15 Jan submission. Paper 1 keeps ΔP_x inside the lumped target, as now. A sentence in the paper can say that the spikes come from the surface-tension discretisation and vanish with a balanced-force scheme.

---

## Glossary

- **CLS-VOF:** coupled level-set / volume-of-fluid. A VOF method plus a signed distance function d, used here for curvature.
- **Balanced-force:** a discretisation in which the surface-tension force and the pressure gradient use the same stencil, so a static interface gives exact equilibrium and no spurious currents.
- **Height-function curvature:** curvature from column heights of the volume fraction; second-order accurate, Basilisk's default in `tension.h`.
- **Face ratio:** rms of the band-passed I_p when the surface is within 0.1 cell of a face, over the rms when it is mid-cell (0.4–0.6). About 1 means no artefact.
- **One-step budget residual:** ‖(q − q_prev)/Δt − RHS‖ / ‖(q − q_prev)/Δt‖ with the extracted terms; it is small only if the extracted pressure is consistent with the flow.

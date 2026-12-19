# Plan: removing the face-crossing pressure spikes in the DNS (ΔP_x option 2)

*Drafted 18 Dec 2026. Status: closed 18 Dec, not pursued. B (VOF + tension.h) removes the face-crossing spike where the film is flat or gently sloped, but brings no improvement on the steep parts of the solitary waves, where the remaining error comes from the I_p extraction (`docs/results/dpx-closure.md`, "Re-assessment" section). Next: fix the extraction on the existing CLS-VOF data. Context:* `docs/results/dpx-closure.md`*, sections from 3 Dec and 18 Dec.*

## Why

The extracted ΔP_x is unusable at low We because the DNS pressure has errors where the interface crosses a cell face.
These errors appear in every liquid row and in ∂ₜv. At We ≤ 0.2 they are static in time. Neither rebuilding the pressure
from the velocity field nor time filtering removes them (18 Dec). Only a change to the solver can. Paper 1 is not
affected: it keeps ΔP_x inside the lumped target. A fix would apply to new DNS (Paper 2 onward) and would only reach
Paper 1 if its 22 training cases were rerun.

## Present solver set-up (`filmflow_restart_profiles.c`, basilisk-old)

- Uniform `grid/multigrid.h` (level 14, Δ = 0.0488 h_N), so mesh-refinement transitions are ruled out as a cause.
- `two-phase-clsvof.h` + `integral.h`: surface tension in the integral formulation (Al Saud et al. 2018), with CLS
  curvature `distance_curvature(d)`, added as a face acceleration `av.x += …`. It is not in the balanced-force
  pressure-jump form (`iforce.h` potential φ), so the curvature/force stencil can change when f changes column by
  column. This is the prime suspect, and it would explain the 1/We scaling and why the spike is static at low We.
- Gravity as a uniform face acceleration (`av.x += G[0]`, `av.y += G[1]`); `reduced.h` commented out.
- `navier-stokes/conserving.h`; `TOLERANCE = 1e-4` (a `params.in` key), `NITERMAX = 100`.

## Variants (one change each, then the combination)

| id | change | rebuild | note |
| --- | --- | --- | --- |
| A | `reduced.h` (gravity as interfacial potential, `iforce.h`) | yes | p becomes p′ = p − ρ G·x; the column profiles must add the liquid hydrostatic part back (see below) |
| B | `two-phase.h` + `tension.h` (VOF, height-function curvature, balanced-force) in place of CLS-VOF + `integral.h` | yes | the lines are already in the source, commented out; restoring a CLS-VOF dump must be checked (field `d` in the dump) |
| C | `TOLERANCE = 1e-6` | no | `params.in` only; slower |
| D | B + A (standard Basilisk balanced-force set-up for films) | yes | run if A or B helps partly |

Baseline: the existing dense run `dense/Re020_Ca0_010_theta45/run_t1500_budget`, same dump, same 10 time units. Not rerun.

## Stage 0: build and smoke test (minutes)

- Copy `filmflow_restart_profiles.c` to `filmflow_restart_profiles_{A,B}.c` (D = both). Add `make` targets. Leave
  production sources untouched.
- A: in `column_profiles.h` (or an A-only copy), reconstruct the liquid pressure as p = p′ + ρ\_l (G·x), so that
  `int_pl_dy` and `p_liq_interface` keep their meaning. Check it on the first profile against the baseline: away
  from the spikes, I_p should agree to about 1 %.
- B: restart from `dump-001500` for a few steps. Check that `restore` accepts the dump and that h, q and max|u| are
  continuous across the restart. If restore fails, restart through a dump written from the CLS run with `d`
  dropped.

**Stage 0 result (18 Dec; Re20 Ca0.01 from dump-001500, 0.05 time units, runs**
`dense/dpx_fix/Re020_Ca0_010_theta45/smoke_*`**,** `scripts/dpx_despike/compare_dpx_fix.py`**).** All four ran without NaN.
A (`reduced.h`) and C (`TOLERANCE` 1e-6) match the base to 0.1 % in the near-flat spike rms: gravity and the Poisson
tolerance are ruled out. B (VOF + `tension.h`) cuts the spike rms to 1–15 % of the base within 0.01 of the restart
(face ratio 2.7–3.2 vs 6.7–19), with h, q within 1e-4 and the smoothed I_p on the waves within 2–4 % after a
restart transient (25 % at +0.01); 25 % faster. Stage 1 runs B only; A, C and D are dropped.

## Stage 1: Re20 Ca0.01 β45 (We 0.2, static spike, raw ratio 10.6)

Each variant restarts from `dump-001500` for 10 time units. Profiles are written every 0.01 and one 2D snapshot at the
end (`setup_profile_run.sh` with a `BUILD_DIR` per variant). The baseline took 37 min on 16 CPUs. Four runs × 16 CPUs
go on `bala1s-b`, because bala1s is limited to 64 CPUs.

Evaluate on t 1502–1510, which leaves 2 time units after the restart for the transient:

- Spikes: `time_filter_dpx.py run` (the T = 0 rows), giving the near-face / mid-cell ratio and band rms in the
  near-flat film against the baseline.
- Budget: `profile_budget.py` residual in the near-flat film (baseline 0.10 at Δ 0.05) and on the waves.
- Physics unchanged: crest height, wave speed and h PDF on the waves, against the baseline over the same window; and
  ΔM_x, ΔT_w on the end snapshot. The difference should be within the L14/L15 mesh floor (celerity 1.2 %, crest
  height ≈ 1 %).
- Cost: wall time per time unit against the baseline.

**Pass:** ratio < 2, band rms ≤ 0.2 of the baseline, near-flat budget residual no worse, wave statistics within the
mesh floor, and cost no more than 2× the baseline.

**Stage 1 result (18 Dec, job 55882310): pass on every criterion.** Face ratio 1.26 (baseline 10.6); near-flat
band rms 10× lower relative to the waves; near-flat budget 0.075 (0.104); wave statistics within 0.5 %; 2.7× faster.
Details in `docs/results/dpx-closure.md`.

## Stage 2 (revised 18 Dec): periodic boxes instead of broadband restarts

The periodic validation boxes (`dns/periodic`, same CLS-VOF solver; all 26 already run) are a better and cheaper
test: they start from a near-flat film (amplitude 0.01), so the linear phase is long; the growth rate has an OS
reference (`periodic_cases.csv`); wave inception and saturation are simulated with the new solver from t = 0 instead of
inherited; the CLS-VOF runs are the baseline at no cost; and a whole box costs 2.5–14 CPU-h on 4 cores (CLS-VOF),
less with VOF. Boxes (variant `dns/tests/dpx_fix/filmflow_periodic_vof.c`, runs under
`$THINFILM_DATA/BasC/DNS/periodic_vof/`):

- Re20 Ca0.01 β45 k 0.285 (We 0.2; static spike in the broadband case)
- Re40 Ca0.002 β45 k 0.140 (We 0.08; the worst case)
- Re120 Ca0.01 β45 k 0.280 (We 1.2; control)
- Re20 Ca0.01 β45 k 0.285 at LEVEL_BLOCK 8 (Δ halved): mesh agreement of ΔP_x

Checks: spike ratio and band rms during the linear phase against the CLS-VOF run; growth rate and wave speed against
OS and the CLS-VOF run; saturated crest height and profile; one-step budget; ΔP_x at L7 vs L8 (crest-aligned). In the
linear phase the extracted ΔP_x can also be compared with the OS eigenfunction value
(`analysis/orr_sommerfeld/linear_closure_magnitudes.py`). The broadband Re10 / Re40 / Re120 restarts are held.

## Stage 2 (original, held): confirm the passing variant on broadband restarts

- Lowest We: Re10 Ca0.01 (ratio 16) and Re40 Ca0.002 (ratio 72, We 0.08) from their dense-run dumps.
- Control: Re120 Ca0.01 (We 1.2), checking for no harm.
- Mesh: one level-15 dense restart of the passing variant (Re20). The filtered ΔP_x should agree between L14 and L15,
  which it did not before (L15/L14 rms 6.7).
- Then rerun `dpx_diagnostics.py` and `spike_diag.py` on these runs and update `dpx-closure.md`.

## Stage 3: decision

**Outcome (18 Dec):** not adopted. Stage 2 passed on the metrics defined here, but the face ratio measured only the
0.5–2 h_N band; on the raw profiles VOF keeps small face-crossing spikes, and on the steep parts of the solitary
waves the error is the same for both solvers (extraction). The inlet-outlet runs from a flat film (job 55916204)
were started as a last check before this was found.

Original rule:

If a variant passes Stage 2, it becomes the solver for new DNS (Paper 2, gas shear). Whether to rerun the Paper 1
training cases with it (22 cases, full length) is decided separately after submission (15 Jan 2027). If nothing
passes, ΔP_x stays inside the lumped target and the paper says so, as now.

## Resources

- Stage 1: 3 runs (A, B, C), plus D if needed; each 16 CPUs × about 40 min to 1.5 h, on `bala1s-b`.
- Stage 2: 3–4 runs of the same size, plus one level-15 run (about 8× the cost).
- Storage: about 2.2 GB per run (2.1 GB of profiles, plus one 124 MB snapshot).

## Risks

- B's restart from a CLS-VOF state may leave a transient longer than 2 time units. If so, extend the run or start B
  from an earlier dump.
- A changes what `p` means in every output; anything reading p from these runs must know that (RUN_INFO note).
- A balanced-force fix can shift the wave dynamics slightly at low We (spurious currents feed the near-flat film).
  The "physics unchanged" check is meant to detect that, not to rule it out.

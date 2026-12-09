# Burst restarts and a window-integrated lumped-residual target

Status: **closed 9 Dec 2026.** Tasks 1–5 done (bursts, window targets, burst sweep, broadband a posteriori, Δ study): the burst/window targets give no gain over the one-step lumped model (explainer §8.3–8.7). The rollout loss (§9 of the explainer) is not started. Original decisions (7 Dec): burst length 1.0,
T_PROF 0.01, restarts every 50 time units, a smoke test of one burst per development case and then all bursts,
all 8 profile fields, Δ = 0.5, the rollout loss after the integral loss is evaluated, and a one-step data term from the bursts' own (t, t−dt) pairs.

## 1. Goal

Train the flat-film-exact MLP on the whole Lavalle residual (the `lumped` target) with a less noisy ∂ₜq. Get ∂ₜq from
short DNS bursts with dense 1D profiles rather than from the one-step (t, t−dt) pair of the 2D snapshots. Use the
burst data in an integral-in-time loss, so that long time windows smooth the target without biasing it.

Success means the new model beats `mlp_lumped_s0.5_L10_seed0` a posteriori (§6) without losing the uniform-film,
comb and OS results.

## 2. Where we are

- **Lumped target (7 Dec, `data.py` target `lumped`):** S = RHS_ROM(h, q) − ∂ₜq, from the 2D snapshot pairs
  (solver dt 0.001–0.003), the ROM-replica RHS on the ROM grid, and a σ 0.5 Gaussian in x. Results
  (`structured-closure-progress.md`, 7 Dec):
  - It is the best model so far on the dense a posteriori test, with h error at t = 10 of 0.114, 0.238 and 0.083
    against 0.136, 0.302 and 0.219 for `mlp_s0.5_L10_seed0`.
  - Comb growth and OS are unchanged.
  - It blows up in 3 of 7 broadband runs without the safeguard; runs with the safeguard and seed 1 are in progress.
- **The one-step ∂ₜq is noisy.** The dense budget check (`profile_budget.py`, 4 dense runs, profiles every 0.01)
  gives the momentum residual relative to the change in q, raw and after σ 0.5 smoothing in x:

  | case (We) | raw, Δ 0.01 | raw, Δ 1 | σ 0.5, Δ 0.01 | σ 0.5, Δ 1 |
  |---|---|---|---|---|
  | Re10 Ca0.01 (0.1) | 0.46 | 0.24 | 0.13 | 0.07 |
  | Re40 Ca0.002 (0.08) | 0.18 | 0.035 | 0.043 | 0.016 |
  | Re20 Ca0.01 (0.2) | 0.14 | 0.05 | 0.034 | 0.030 |
  | Re120 Ca0.01 (1.2) | 0.019 | 0.008 | 0.008 | 0.008 |

  A longer window helps most at low We, which is where the 2D-snapshot target is least reliable.
- **Profile output fixed (7 Dec):** `filmflow_restart_profiles.c` now writes a true (t, t−dt) pair. Runs made
  before 7 Dec have `*_m` = current, so their windowed differences are valid but they have no one-step ∂ₜq.

## 3. Method: integral-form target

The difference quotient [q(t+Δ) − q(t−Δ)]/2Δ, paired with the state at t, has an O(Δ²) error. With c ≈ 3, a crest
moves 1.5 h_N in Δ = 0.5. Integrating the q-equation of the ROM with the closure over the window avoids this:

    q(t+Δ) − q(t−Δ) − ∫ RHS_ROM(h(τ), q(τ)) dτ  =  −∫ S_θ(h(τ), q(τ), h_x, q_x, h_xx; Re, Ca, β) dτ,

with both integrals over [t−Δ, t+Δ]. The left side is a data target per (x, t, Δ) and is computed once. The right
side evaluates the network at every profile in the window, using the trapezoid rule at the profile spacing T_PROF.
The relation is exact for any Δ up to quadrature error, so:

- **The network is the same object the ROM uses.** S_θ depends only on the instantaneous state at one time; it has
  no window or time input. Each RK2/RK4 stage calls it at the stage state, unchanged. The integral is only in the
  loss: it tests S_θ through its time integral along the DNS trajectory. If S_θ equals the true S, the loss is zero
  for any Δ. The ROM step is itself a quadrature of ∫(RHS − S) dτ, and the trapezoid rule at T_PROF is a finer one.
- **Δ smooths noise without bias**, up to the limit in the next point.
- **Δ must stay below the fastest physical time scale.** The loss sees only window integrals, so parts of S that
  average out over 2Δ along a trajectory are only weakly constrained. Such parts come from features that change
  within the window, mainly short capillary ripples. They pass a point in about 0.5–1.5 time units (wavelength
  2–5 h_N at c ≈ 3).
- **Decided (7 Dec): Δ = 0.5**, so the window covers the whole 1-unit burst and gives one sample per x point per
  burst. After a restart no profile is written at T0, so the profiles run from T0 + 0.01 to T0 + 1.00 (100 files) and
  the window is in practice T0 + 0.01 … T0 + 1.00 (2Δ = 0.99, centre T0 + 0.505). 2Δ ≈ 1 is inside the ripple passing time, so the ripple-scale part of S is weakly
  constrained by this term. It is pinned by the one-step data term from the bursts' own (t, t−dt) pairs (decision 5, task 4), and the check is in §7.
- **The loss is divided by 2Δ**, so it is in units of S.
- **The flat-film exactness and the OS loss are unchanged.** They act on S_θ itself.
- **The ROM-grid treatment is the same as the current `lumped` target:** conservative restriction to dx 0.2, the
  replica RHS, and σ 0.5 on the residual. The integral is taken after restriction.

**Not used:** fitting S_θ(state at t) to the window-mean residual. That gives the network a time-averaged, lagged S
labelled with the wrong state, which is wrong for the instantaneous S each RK stage needs.

**What stays the same: teacher forcing.** The states in the window are DNS states. In the ROM, RK4 evaluates S at
its own stage states, which drift away from the DNS. This is the same for the current one-step target. Correcting it
needs a rollout loss: step the ROM with S_θ from the DNS state at the start of a window, and penalise the mismatch
with the DNS h, q at the end. The burst data supports that loss directly. It is an optional follow-up (§5, task 8),
not part of this plan.

## 4. DNS bursts

Each burst restarts a production broadband case from a dump with `filmflow_restart_profiles` (fixed 7 Dec,
`dns/production/setup_profile_run.sh`) and writes 1D column profiles only. Dumps are disabled, and there is one 2D
snapshot at the end for checking.

| choice | proposed | alternative | why |
|---|---|---|---|
| burst length (decided) | 1.0 | 0.2 (original idea) | 0.2 caps Δ at 0.1, where the raw residual is still 4–14 %; the budget keeps improving to Δ ≈ 0.5–1 |
| T_PROF (decided) | 0.01 | 0.002 | the solver dt is 0.001–0.003 (0.0033 at Re 120), so 0.002 is about one file per step: 5× the storage, no gain for Δ ≥ 0.05; 0.01 still gives 100 profiles per burst |
| cases (decided) | 14 development cases (15 minus Re080 Ca0.01 β45, whose source record is unforced after t = 350; decisions.md 7 Dec), after a smoke test of 1 burst per case | 3-case pilot first | setup errors (parameters, dump history, forcing, paths) are per case, so the check covers all cases. The DNS output does not depend on Δ, so the DNS does not wait for any ML gate. The held-out cases stay out of training |
| restart times (decided) | t = 300, 350, …, 2000 (35 per case) | every 100 | same t range as the current training. Dumps are missing in two development cases: Re80 Ca0.01 β45 lacks t = 350 (34 bursts), and Re120 Ca0.01 β6.4 has dumps every 100 only (18 bursts). That gives 507 bursts for the 15 development cases, minus 3 skipped by the dump-hygiene rule (Re010 Ca0.01 @2000, Re010 Ca0.1 @1600, Re040 Ca0.1 β45 @1850): 504, minus the 34 of Re080 Ca0.01 β45 (dropped 7 Dec): **470** |
| profile fields (decided) | all 8: h, q, ∫u², ∫∂ₓp (pipeline), ∂_z u at the wall, u at the interface, ∫p_liq, p_liq at the interface; each at t and t−dt | h, q only | the lumped target needs only h and q; the other six keep the term-by-term budget check, about 100 GB against 30 GB |
| 2D output (decided) | one snapshot at the burst end for about 10 % of the bursts (every 10th restart time per case, about 50 in all) | one per burst | enough to check against the closure-file pipeline without storing 504 snapshots |

- **Inlet:** a restart draws new inlet-noise phases. In 1 time unit the change travels about 3 h_N, inside the
  x > 50 cut. Check `inlet_signal.dat` of the first burst of each case (forcing on; see decisions.md, 10 Nov).
- **Dump hygiene:** the cache-v2 `dropped_t` list flags snapshots overwritten by the unforced 10 Nov restarts (e.g.
  Re010 Ca0.1 at 1560–1570, Re040 Ca0.1 β45 at 1810–1820). Before submitting, check that each dump used was written by
  a forced run (file date after the rerun, or `inlet_signal.dat` of the run that wrote it). Skip any that weren't.
  Implemented conservatively in `setup_burst_runs.py`: a dump at T0 is skipped if a snapshot in (T0 − 50, T0] was
  dropped as overwritten by an unforced restart (3 dumps).
- **Layout:** `$THINFILM_DATA/BasC/DNS/burst/<case>/run_t<T0>/` (`profiles/`, `params.in`, `RUN_INFO.txt`), next to
  `dense/`, and the same layout as the dense runs.
- **SLURM:** one array per case, or one array over (case, T0) from a list, with 16 CPUs per task on `bala1s-b`
  (no CPU cap). 1–2 h wall time per task.

### Cost and storage (proposed settings)

- **Compute:** the 10-unit dense runs took 19–72 min on 16 CPUs, so a 1-unit burst takes about 2–7 min plus restart
  time, i.e. about 0.5–2 CPU-hours per burst. 470 bursts come to about 500–1000 CPU-hours (measured: 1.5–4 min per burst on 16 CPUs, i.e. ~0.5–1 CPU-h). The smoke test (15 bursts)
  is about 15–30 CPU-hours.
- **Storage:** about 2 MB per profile with all 8 fields, i.e. 200 MB per burst and about 100 GB in total (about
  30 GB with h, q only). `/blue` is not backed up; the bursts can be regenerated from the dumps.

## 5. Tasks

1. **Burst setup (done 7 Dec):** `dns/production/setup_burst_runs.py` loops `setup_profile_run.sh` over (case, T0), writes the
   run list, and runs the dump-hygiene check. `run_burst_array.sh` runs the bursts as an array on `bala1s-b`.
2. **Smoke test (1 burst per development case, t = 1000, 15 bursts; job 54587691, with an end snapshot each):** check each one with a short script
   (`scripts/burst/check_bursts.py`):
   - `time_minus < time` and h_m ≠ h;
   - the inlet forcing is on (`inlet_signal.dat`);
   - `profile_budget.py` gives a one-step row that is not NaN, and the windowed rows are near the dense-run values;
   - 100 profile files (T0 + 0.01 … T0 + 1.00) of the expected size.
   Gate S (below) decides whether to submit the remaining 456 bursts as one array. The ML tasks (3, 4) start on the
   smoke-test data while those run.
3. **Windowed targets:** `pipeline/burst/build_window_targets.py` → `structured_closure/data/burst/<case>.npz`.
   - It holds, on the training x points: the profile stack (h, q and the σ-filtered h_x, q_x, h_xx) per burst, and
     the left-hand side of §3 for the single window (Δ = 0.5, the whole burst).
4. **Integral loss:** `train.py --target burst --delta 0.5`.
   - Batches are (x, window); the network is evaluated on the profiles in each window and integrated with the
     trapezoid rule.
   - Keep the flat-film-exact model, the OS loss (weight 10) and σ 0.5 and 0.25, as for `mlp_lumped`.
   - **One-step data term (decided 7 Dec):** add the lumped residual from each burst profile's own (t, t−dt) pair
     (the one-step limit of the same equation) as a second loss term. It constrains the fast part of S. Use the
     fixed `filmflow_restart_profiles.c` only (profiles before 7 Dec have `*_m` = current). Weight ~10% of the
     integral loss, tuned on validation; build these targets in task 3 alongside the window targets.
5. **Train:** one GPU array, `SWEEP=burst`, with at most 2 jobs at a time (σ 0.5 and 0.25, seed 0, then seed 1).
6. **Evaluate:** run `chain_seed_rom.sh` with `DENSE=` and `BB_RUNS=` set to the plain and `_sg` variants. Read the
   `bb_*.out` logs for exit 1, because `run_broadband.sh` reports COMPLETED even for runs that blew up.
7. **Write-up:** a new `docs/results/lumped-residual.md` (with the usual "Where it fails" section), a line in
   `project-status.md`, and the decisions in `decisions.md`.
8. **Follow-up: rollout loss (decided, after task 6).** Use a differentiable 1D ROM step in PyTorch (the replica RHS + RK4) and run
   K steps from the DNS state at a burst profile. Penalise the error in h, q against the DNS at later profiles,
   raising K over training. This trains directly on the ROM's own trajectory.

## 6. Gates and comparison

- **Gate S (after the smoke test):** all 15 bursts pass the checks of task 2. A failure in one case holds that case
  only; the others go ahead.
- **Budget check (on the full data, not blocking the DNS):** the integral-form budget closes to ≤ 2 % (σ 0.5) at the
  chosen Δ for the Re ≥ 40 cases, and clearly better than one step for Re10. Cases that don't get a lower weight or
  are left out of the data term (§7).
- **Target check:** compare the windowed target with the current `lumped` target at the burst times (correlation and
  NRMSE per case, as in `lumped_check.py`), and look at the four weak cases (Re10 Ca0.1, Re40 Ca0.1, Re20 Ca0.06 β90,
  Re200 Ca0.02 β6.4).
- **Model comparison**, on the same tests as 7 Dec, against `mlp_lumped_s0.5_L10_seed0` and `mlp_s0.5_L10_seed0`,
  seeds 0 and 1:
  - dense a posteriori h error at t = 1, 5, 10 (the 3 dense cases, Re 20 and Re 120 held out);
  - oracle 10 Hz error at +1 to +100 and the crest height;
  - broadband PDF distance, crest ratio and number of runs completed (7 cases, plain and `_sg`);
  - comb growth against OS, and uniform-film drift.
- **Decision:** adopt the burst model if it wins on the dense test and on broadband without more blow-ups. If it
  only ties, the cheaper 2D-snapshot `lumped` target stays.

## 7. Risks

- **Low-We cases may not close even with long windows** (Re10 is at 0.07 at Δ 1). Then the remaining error is in
  the extraction itself, e.g. interface-cell pressure, not in ∂ₜ. Those cases would get a lower weight or be left
  out of the data term; the OS term still covers them.
- **Burst data covers 35 × 1 time units per case**, against 170 snapshots at one step in the 2D record. Points per
  case are fewer but correlated in time. Task 4's one-step term from the burst profiles adds samples at every profile time.
- **Too large a Δ loses fast physics.** Ripple-scale parts of S are under-constrained when 2Δ approaches the
  ripple passing time (§3). At Δ = 0.5 this is a real risk; the one-step term of task 4 guards against it. Check it in the a posteriori runs
  of the cases with the most ripples (β 6.4 and the high-We cases).
- **The target is tied to the ROM's discretisation** (dx 0.2, Rusanov, Noble–Vila), as with the current `lumped`.
  A change of ROM grid or scheme means rebuilding the targets (cheap) and retraining.
- **Blow-ups:** if the burst model also fails broadband without the safeguard, the safeguard becomes part of the
  model definition for Paper 1.

## 8. Open decisions

1. ~~Burst length and T_PROF~~: decided 7 Dec, 1.0 and 0.01; restarts every 50.
2. ~~Pilot~~: decided 7 Dec, a smoke test of 1 burst per development case, then all bursts.
3. ~~Profile fields~~: decided 7 Dec, all 8.
4. ~~Δ~~: decided 7 Dec, Δ = 0.5 (the whole burst).
5. ~~One-step data term~~: decided 7 Dec, yes, from the burst profiles' own (t, t−dt) pairs (not the old 2D snapshots), ~10% weight tuned on validation.
6. ~~Rollout loss~~: decided 7 Dec, yes, after the integral-loss model is evaluated (task 8).

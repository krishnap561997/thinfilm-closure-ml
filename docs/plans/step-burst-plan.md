# Step bursts: ∂ₜq from consecutive solver steps for the lumped target

Status: **closed 23 Dec 2026 (user).** The 11-step ∂ₜq cuts the low-We budget residual 2–13×, but the lumped model trained on it does not
beat ΔM_x+ΔT_w or the current lumped model a posteriori, and adding the linear q_xx term makes broadband worse. The Paper 1
candidates are unchanged (linqxx, ΔM_x+ΔT_w, lumped). Result table: end of §7.

## 1. Goal

Find out whether a lumped model (`mlp_lumped_s0.5_L10`) trained on a less noisy ∂ₜq can beat the preferred
ΔM_x+ΔT_w model a posteriori. ∂ₜq is estimated from N consecutive solver steps written in situ, not from a
single (t, t−dt) pair.

ΔM_x+ΔT_w does not use ∂ₜq, so only the lumped model can gain from this.

## 2. What is already known (burst study, closed 9 Dec)

- `lumped-burst-plan.md`, explainer `2026-12-07-lumped-residual-burst-explainer.md` §8.
- 470 bursts in 14 development cases, each 1 time unit long, with in-situ profiles every 0.01, roughly every 5 solver
  steps. Each profile also stores the previous step (`*_m`).
- The in-situ one-step budget already closes to a residual of 0.004–0.03 in 13 of 14 cases. Time windows helped
  noticeably in only two cases: Re200 Ca0.005 β6.4 (0.040 → 0.007) and Re40 Ca0.02 β6.4 (0.026 → 0.012).
  Re10 Ca0.01 stayed at 0.135 → 0.111, which points to the extraction, not to ∂ₜ.
- Conclusion at the time: the old 2D-record noise came mostly from extracting the integrals from 2D snapshots after
  the run, not from dt. Models trained on burst or window targets did no better a posteriori than the one-step
  lumped model.
- What is new here: a stencil of consecutive solver steps over all 22 training cases. The test in §6 decides
  whether that adds anything before any GPU time is spent.

## 3. Questions from the user (21 Dec) and answers

### Why fit a curve instead of taking a finite difference?

A finite difference is fine, and this plan uses one. The earlier proposal said "quadratic", but that is not needed.

Assume each saved q has an error ε that is independent from step to step, and that dt is roughly constant inside a
block. The noise in ∂ₜq is then:

| estimator | noise in ∂ₜq | relative to one-step |
|---|---|---|
| one-step, (q₁ − q₀)/dt | √2 ε/dt | 1 |
| end-to-end difference over 11 points (10 dt), (q₁₀ − q₀)/(10 dt) | √2 ε/(10 dt) | 1/10 |
| least-squares slope through all 11 points | ε/(dt √110) ≈ ε/(10.5 dt) | ≈ 1/15 |

- The least-squares slope uses every point, so its noise is about 1.5 times lower than the end-to-end difference.
- With symmetric spacing, a quadratic fit gives the same slope at the centre as a straight-line fit, because the
  quadratic term does not change the centre slope. A quadratic would only matter for uneven dt within a block or
  for evaluating away from the centre.
- Truncation error is negligible. The block spans 0.01–0.03 time units, much shorter than any wave period.
- The test (§6) computes all three estimators, so the choice rests on data.

**Use an odd N (11 instead of 10)** so the centre time is a saved state. RHS_ROM and the MLP inputs then come from
the same state as the ∂ₜq estimate, and nothing has to be interpolated.

**This test also tells what kind of noise we have.** If the error really is independent from step to step, the
budget residual should fall by about 10× from the one-step to the 11-point estimate. If it hardly falls, the error
varies smoothly in time (an extraction bias, for example). No time stencil can remove that kind of error, and step 5
should be skipped. The window study in §2 already suggests this for most cases.

### What does "blur the wave-bound pattern" mean?

- The closure S(x, t) is tied to the waves: its peaks and troughs sit at fixed positions relative to each crest
  and travel with it at speed c ≈ 3 (h_N per time unit).
- Averaging the target over a window [t − Δ, t + Δ] at a fixed x mixes values from wave positions up to cΔ apart.
  The model still sees only the state at t, so it is asked to predict a smeared version of S, not S itself.
- The old windows had 2Δ ≈ 1, so a crest moved about 3 h_N during the window. That is wider than the σ 0.5 filter
  and wide enough to smear the capillary ripples ahead of a hump. The 12 Dec correlation study blamed the window
  targets' lack of gain on this, which is why the co-moving window plan exists.
- An 11-step block spans 10 × (0.001–0.003) = 0.01–0.03 time units, so a crest moves only 0.03–0.09 h_N. That is
  below the ROM grid spacing (0.2) and the σ 0.5 filter, so nothing gets smeared.

### What are "10 blocks of N steps per burst"?

- A burst is one DNS restart from a saved dump. Each restart pays a fixed start-up cost (reading the dump and
  starting the run), whether it runs 11 steps or many more.
- One block = N consecutive solver steps, each saved as a profile. It gives one ∂ₜq estimate, which is one training
  state.
- "10 blocks per burst" means one restart runs 1 time unit and writes a block at t₀ + 0.1, t₀ + 0.2, …, t₀ + 1.0.
  That is 10 states per restart and 110 profiles, about as much output as one old burst.
- Caveat: blocks 0.1 apart are not independent, since a crest moves only about 0.3 h_N between them. The 10 states
  are worth fewer than 10 independent states. The choices are set out in §4.

## 4. Decisions

- **Cases: all 22 training cases of the final models** (decided by the user, 21 Dec): the extended development split
  minus the three low-We extra cases, the same `--extended --drop` list as the final models. Before setup, check
  that every one of them has dumps every 50 time units.
  - Re080 Ca0.01 β45: its record after t = 350 is an unforced restart (decisions.md, 7 Dec). It stays in, because
    its 2D-record training data is also in the final model. The DNS is the same; only the data is unforced.
- **N = 11** consecutive steps per block. The first block starts at least 5 steps after the restart.
- **Block layout: option C** (decided by the user, 21 Dec): 5 time units per restart, a block every 0.5, so 10 blocks.

  | option | layout | states (≈34 dumps × 22 cases) | cost |
  |---|---|---|---|
  | A (recommended) | 1 time unit, a block every 0.1 | ≈ 7,500 (correlated) | like the old bursts |
  | B | one block per restart | ≈ 750 | about 1/10 of A in DNS time; restart overhead dominates |
  | C | 5 time units, a block every 0.5 | ≈ 7,500 (less correlated) | about 5× A |

  For scale, the current lumped model uses the 2D record, roughly one snapshot every 10 time units over the
  training window in each case. With option A, the test can also train on a subsample (every 2nd or 5th block) to
  check whether the correlated states add anything.

## 5. Tasks

1. **DNS source** (`dns/production/filmflow_restart_profiles.c`): new keys `N_STEP` (default 0 = off, so old
   setups are unchanged; 11 here), `T_BLOCK` (default 0.5) and `SKIP_STEPS` (default 5). New event `output_steps (i++)`: whenever t ≥ the next block start,
   write `N_STEP` consecutive profiles named `profiles/step_<t>.h5` with the existing writer, then move the next
   block start forward by `T_BLOCK`. Set `T_PROF` to a large value so the regular profile output is off. Dumps and
   2D snapshots are off. The event must come before `save_previous` in the file so `*_m` still holds the previous
   step (the 7 Dec bug).
2. **Smoke test:** one restart in each of 2 cases, one high-We and one low-We. Check that the restart reproduces the
   dump state, that the spacing of consecutive profiles equals the solver dt, and that each block has `N_STEP`
   files. Then run the full array: about 750 restarts on bala1s-b at 16 CPUs, under 2 h each, set up with
   `setup_burst_runs.py` (new run root `BasC/DNS/stepburst/`, case list = 22 cases).
3. **Target builder** (`pipeline/burst/build_step_targets.py`): for each block, compute the one-step, end-to-end and
   least-squares ∂ₜq at the centre step, RHS_ROM at the centre state, and the σ 0.5 filter in x, as in the
   `lumped` target of `data.py`.
4. **Test, before any GPU time** (one CPU job): a per-case table of the momentum budget residual relative to the
   change in q, for each of the three estimators, raw and σ 0.5 filtered, with the existing `profile_budget.py`
   metric. **Gate:** go to task 5 only if the least-squares residual is clearly below the one-step value (by more
   than 2×) in a meaningful number of cases, especially the low-We ones. Otherwise stop and record the result.
5. **A posteriori:** train `mlp_lumped_s0.5_L10` on the same step-burst states twice, once on the one-step target
   and once on the least-squares target. Seeds and seed selection follow the 18 Dec rule. Submit as one GPU array
   with `%2`. Score both against the preferred ΔM_x+ΔT_w model on: the broadband PDF distance where sg2 is inactive,
   the A4(b) blow-up rate, the dense restarts, the oracle, uniform film, comb and OS (as in
   `safeguard-evaluation`, 20 Dec).

## 6. Success

The least-squares lumped model beats ΔM_x+ΔT_w on the broadband PDF distance, by more than one seed standard
deviation, with no higher blow-up rate and unchanged uniform-film, comb and OS results. Training the same states
with the one-step target shows how much of any gain comes from ∂ₜq and how much from the new data.

## 7. Log

- 21 Dec 22:30. Task 1: `output_steps` added; built in `$THINFILM_DATA/BasC/DNS/stepburst/build`. Setup:
  `setup_burst_runs.py --root stepburst --cases train22 --duration 5 --n-step 11 --t-block 0.5 --include-excluded
  --no-snap-times` (dry run: 747 restarts; 18 dumps missing in Re120 Ca0.01 β6.4, 5 skipped by dump hygiene).
  Array script `dns/production/run_stepburst_array.sh`. Old bursts took a median of 2 min per time unit.
- Smoke test: Re120 Ca0.01 β6.4 and Re10 Ca0.01 β45 at t = 1000, job 56288978.
- Code for tasks 3–5: `pipeline/burst/build_step_targets.py` (variants one / e2e / ls, `load_burst` layout, one
  centre profile per block), `pipeline/burst/step_budget.py` (gate), `train.py --burst_tag`, `run_sweep.sh`
  `SWEEP=stepburst`.
- 21 Dec 22:40. The first smoke test (job 56288978) ran 1 step and exited. Basilisk stops when no timed event remains
  before T_END, and T_PROF = 100000 had removed the only one. Fix: step bursts set T_PROF = DURATION (one profile at
  T_END). Smoke test resubmitted as job 56289727. Unattended run stopped by the user at this point; next steps
  (the user, 22 Dec): check 56289727 (110 `step_*.h5` per run, consecutive steps), then the full array (747 runs:
  `setup_burst_runs.py ... --list full`, `sbatch --array=0-746 dns/production/run_stepburst_array.sh <list>`),
  then `build_step_targets.py` and `step_budget.py`.
- 22 Dec 08:20. Smoke test 56289727 passed: 110 `step_*.h5` per run, 10 blocks of 11 consecutive steps, constant
  dt (0.00136 at Re10, 0.00471 at Re120); 3 min (Re120) and 16 min (Re10). `step_budget.py`, momentum residual
  after σ 0.5 (raw in brackets):

  | case (We) | one-step | e2e | ls |
  |---|---|---|---|
  | Re10 Ca0.01 β45 (0.1) | 0.102 (0.61) | 0.021 (0.059) | 0.023 (0.064) |
  | Re120 Ca0.01 β6.4 (1.2) | 0.0085 (0.037) | 0.0070 (0.011) | 0.0071 (0.011) |

  At low We the 11-step stencil cuts the residual about 5× (one block per run, 10 blocks: preliminary), so the
  one-step error there is step-to-step noise. Full array: 745 runs, job 56343783 (`%100`, bala1s-b).
- 22 Dec 12:40. Partial gate (job 56425020, 10 of 22 cases, 292 runs finished): momentum residual after σ 0.5,
  one-step → least-squares (ratio); raw one-step → raw ls in brackets.

  | case | We | one | ls | ratio | raw |
  |---|---|---|---|---|---|
  | Re10 Ca0.01 β45 | 0.1 | 0.123 | 0.027 | 4.6 | 0.65 → 0.065 |
  | Re40 Ca0.01 β90 | 0.4 | 0.020 | 0.014 | 1.4 | 0.12 → 0.031 |
  | Re50 Ca0.01 β45 | 0.5 | 0.017 | 0.012 | 1.3 | 0.094 → 0.027 |
  | Re40 Ca0.02 β6.4 | 0.8 | 0.017 | 0.011 | 1.6 | 0.14 → 0.018 |
  | Re80 Ca0.01 β45 | 0.8 | 0.019 | 0.012 | 1.6 | 0.086 → 0.023 |
  | Re10 Ca0.1 β45 | 1.0 | 0.028 | 0.028 | 1.0 | 0.050 → 0.049 |
  | Re20 Ca0.06 β90 | 1.2 | 0.021 | 0.020 | 1.1 | 0.070 → 0.034 |
  | Re120 Ca0.01 β6.4 (smoke run only) | 1.2 | 0.0085 | 0.0071 | 1.2 | 0.037 → 0.011 |
  | Re80 Ca0.02 β45 | 1.6 | 0.0094 | 0.0079 | 1.2 | 0.052 → 0.028 |
  | Re40 Ca0.1 β45 | 4.0 | 0.013 | 0.013 | 1.1 | 0.079 → 0.071 |

  Raw residuals drop 2–10× in most cases, but the σ 0.5 filter that the lumped target already applies removes most
  of that noise: after the filter the 2× gate is met only in Re10 Ca0.01 (We 0.1). The other low-We training cases
  (Re40 Ca0.002, Re20 Ca0.01, …) have no finished runs yet. e2e and ls agree to within a few %.
- 22 Dec 18:30. Array 56343783 complete (745/745). **Full gate** (job 56501107, all 22 cases, 180–350 blocks each;
  csv in `$THINFILM_DATA/BasC/DNS/stepburst/gate/`). Momentum residual after σ 0.5, one-step → e2e / ls:

  | case | We | one | e2e | ls | one/e2e |
  |---|---|---|---|---|---|
  | Re20 Ca0.005 β6.4 | 0.1 | 0.817 | 0.065 | 0.149 | 12.6 |
  | Re10 Ca0.01 β45 | 0.1 | 0.123 | 0.025 | 0.027 | 4.9 |
  | Re20 Ca0.02 β6.4 | 0.4 | 0.099 | 0.019 | 0.021 | 5.2 |
  | Re40 Ca0.005 β45 | 0.2 | 0.033 | 0.016 | 0.017 | 2.0 |
  | Re40 Ca0.02 β6.4 | 0.8 | 0.017 | 0.011 | 0.011 | 1.6 |
  | Re80 Ca0.01 β45 | 0.8 | 0.019 | 0.012 | 0.012 | 1.6 |
  | Re80 Ca0.005 β45 | 0.4 | 0.018 | 0.012 | 0.012 | 1.5 |
  | Re120 Ca0.005 β90 | 0.6 | 0.015 | 0.010 | 0.010 | 1.5 |
  | Re40 Ca0.01 β90 | 0.4 | 0.020 | 0.014 | 0.014 | 1.4 |
  | Re120 Ca0.005 β45 | 0.6 | 0.014 | 0.010 | 0.010 | 1.4 |
  | Re120 Ca0.01 β90 | 1.2 | 0.0093 | 0.0065 | 0.0068 | 1.4 |
  | Re50 Ca0.01 β45 | 0.5 | 0.017 | 0.012 | 0.012 | 1.4 |
  | Re200 Ca0.005 β6.4 | 1.0 | 0.010 | 0.0076 | 0.0077 | 1.4 |
  | Re10 Ca0.04 β90 | 0.4 | 0.033 | 0.025 | 0.026 | 1.3 |
  | Re120 Ca0.01 β6.4 | 1.2 | 0.0090 | 0.0071 | 0.0072 | 1.3 |
  | Re200 Ca0.01 β45 | 2.0 | 0.0055 | 0.0043 | 0.0047 | 1.3 |
  | Re80 Ca0.02 β45 | 1.6 | 0.0096 | 0.0077 | 0.0079 | 1.2 |
  | Re200 Ca0.02 β6.4 | 4.0 | 0.0043 | 0.0039 | 0.0044 | 1.1 |
  | Re20 Ca0.06 β90 | 1.2 | 0.021 | 0.020 | 0.020 | 1.1 |
  | Re40 Ca0.1 β45 | 4.0 | 0.013 | 0.013 | 0.013 | 1.1 |
  | Re80 Ca0.06 β45 | 4.8 | 0.0085 | 0.0082 | 0.0087 | 1.0 |
  | Re10 Ca0.1 β45 | 1.0 | 0.028 | 0.028 | 0.028 | 1.0 |

  - The 2× gate is met in 4 of 22 cases, all with We ≤ 0.4. In Re20 Ca0.005 β6.4 the one-step budget does not close
    at all (0.82) and e2e brings it to 0.065. The others gain 1.0–1.6×.
  - e2e is as good as or better than ls in every case (clearly in Re20 Ca0.005 β6.4 and Re80 Ca0.06 β45, the one case
    with variable dt, cv 0.045), so **e2e, not ls, is the improved target** for task 5.
  - Mass residuals are ≤ 0.004 for every estimator: the extraction is fine, the momentum noise is in ∂ₜq.
- 22 Dec 19:15. Task 5 submitted (user's OK). Targets: `build_step_targets.py`, all 22 cases, job 56506660 (CPU,
  tested on one run: 2 s per 10 blocks). Training: `SWEEP=stepburst --array=0-2,6-8%2`, job 56506661 (afterok on the
  build): `stepb_one_lumped_osfull_seed{0,1,2}` and `stepb_e2e_lumped_osfull_seed{0,1,2}`, the final lumped
  recipe (full-band OS, λ_lin 10, 2×64, 22-case split) on the step-burst states, 100 epochs or 105 min. 1-epoch CPU
  test on one case ran clean. train.py: window weight 1 when a burst has one profile (was 0/0, unused at λ_win 0).
  Next: the a posteriori comparison with `abl22_tgt_mxtw_osfull` and `mlp_lumped_s0.5_L10_ext22_osfull`.
- 22 Dec 20:35. Build 56506660 (26 min) and training 56506661 (6 × ~3 min, 100 epochs, 7470 states, 13.6 M points)
  done. Final training loss S (per-case normalised MSE) and held-out eval NRMSE (against the 2D-record one-step
  lumped target of the 7 held-out cases, itself noisy):

  | model | S seeds 0/1/2 | eval NRMSE seeds 0/1/2 |
  |---|---|---|
  | stepb_one_lumped_osfull | 0.121 / 0.121 / 0.121 | 0.274 / 0.281 / 0.294 |
  | stepb_e2e_lumped_osfull | 0.055 / 0.056 / 0.055 | 0.273 / 0.278 / 0.274 |
  | mlp_lumped_s0.5_L10_ext22_osfull seed 0 (2D record) | 0.130 | 0.271 |

  The e2e target is about twice as learnable (S 0.055 against 0.121 on the same states): about half of the
  one-step target's variance was unpredictable noise. The held-out eval cannot show a gain because its reference
  is the noisy one-step target. The a posteriori test decides.
- 22 Dec, evening. A posteriori runs of the 6 step-burst models submitted (bala1s-b), same inputs as the reference
  seeds: uniform + 3 combs + oracle without safeguard (56524450, 30 runs), broadband `_sg2` 7 held-out cases
  (56524451, 42), periodic boxes `_sg2` (56524452, 156), dense restarts `_sg2` (56524453, 27, including
  abl22_tgt_mxtw_osfull seeds 0–2, which had none). `fast_mlp` removed from the new configs except dense, because
  the reference runs are in double precision (their dense runs are fast_mlp). Lists: `runs_stepb.txt`.
- 22 Dec, late. Scoring of the 6 models: job 56524944 (after the runs), to `paper/scores/stepb/`.
  Added at the user's request: linqxx on the 11-step target, `stepb_e2e_linqxx_osfull_seed{0,1,2}` (S_lumped = MLP + e(Re, Ca, β) q_xx;
  the original linqxx uses ΔM_x + ΔT_w, which has no ∂ₜq). q_xx at the burst states: `build_step_targets.py --qxx`, job 56531614;
  training job 56531646 (`LINQ=1 SWEEP=stepburst --array=6-8%2`); ROM tests and scores: chain job 56531661
  (`run_stepb_linqxx_chain.sh`), to `paper/scores/stepb_linqxx/`, against ΔM_x + ΔT_w, the original linqxx and
  `stepb_e2e_lumped_osfull`.
- 22 Dec 22:40. A4(a), oracle Re120 Ca0.01 without safeguard: stepb_one seed 0 passes, seeds 1–2 blow up at t − t0 ≈ 8–9;
  stepb_e2e seeds 1–2 pass, seed 0 blows up at 9. References: ΔM_x + ΔT_w 5/5, lumped 4/5 (seed 4 at 13).
- linqxx on the 11-step target trained (56531646): S 0.055 in all seeds (as without q_xx), OS term 2.5e-4 against 1.5e-3,
  held-out NRMSE 0.298 / 0.296 / 0.284. ROM tests: 56533406 (uniform, comb, oracle), 56533407 (broadband), 56533408
  (periodic), 56533411 (dense, including the original linqxx seeds 0–2, which had none); scores 56533413.
- 23 Dec. **A posteriori result** (all runs and scores done; `scripts/paper/stepb_table.py`, seeds 0–2 for every model,
  mean ± sd; csv `paper/scores/stepb_table.csv`):

  | test (lower is better) | lumped (2D) | ΔM_x+ΔT_w | linqxx | burst one-step | burst 11-step | burst 11-step + q_xx |
  |---|---|---|---|---|---|---|
  | oracle without sg2, seeds finishing | 3/3 | 3/3 | 3/3 | 1/3 | 2/3 | 2/3 |
  | A3 failures (seeds) | 0 | 0 | 1 | 0 | 0 | 1 |
  | broadband PDF distance, 7 cases | 0.097 ± 0.020 | 0.126 ± 0.029 | 0.122 ± 0.047 | 0.143 ± 0.051 | 0.106 ± 0.006 | 0.226 ± 0.084 |
  | broadband cases with sg2 active (of 7) | 4.7 | 2.3 | 2.7 | 4.3 | 4.3 | 5.7 |
  | periodic test boxes, profile e_h | 0.032 ± 0.002 | 0.053 ± 0.008 | 0.059 ± 0.012 | 0.100 ± 0.037 | 0.042 ± 0.020 | 0.072 ± 0.025 |
  | periodic test boxes, growth | 0.046 ± 0.017 | 0.129 ± 0.059 | 0.191 ± 0.071 | 0.047 ± 0.013 | 0.065 ± 0.034 | 0.084 ± 0.045 |
  | comb growth vs OS, Re 120 | 0.108 | 0.092 | 0.032 | 0.097 | 0.104 | 0.036 |
  | dense restarts, h error at t = 1 / 5 | 0.016 / 0.064 | 0.033 / 0.102 | 0.031 / 0.098 | 0.016 / 0.070 | 0.016 / 0.062 | 0.015 / 0.061 |

  - 11-step against one-step on the same states: better mean on broadband, periodic profiles and oracle survival, but
    within the seed scatter (3 seeds).
  - §6 success criterion **not met**: broadband 0.106 against 0.126 for ΔM_x + ΔT_w is less than one seed sd, sg2 is active
    in more cases, and one seed fails A4(a). No gain over the existing lumped model either.
  - Low We: dense restart Re40 Ca0.002 (We 0.08, not a training case), h error at 9.9: 0.040 burst 11-step, 0.054 burst
    one-step, 0.058 lumped, 0.094 ΔM_x + ΔT_w. One case only.
  - Adding q_xx fixes the comb growth (as for linqxx) but gives the worst broadband (Re200 Ca0.01 β6.4: 0.615) and oracle.
  - Not run: A4(b) unsafeguarded solitary marches, C3.
- 23 Dec. Figures 10–18 with the 11-step lumped model added: `python scripts/paper/figNN_*.py --stepb` (files `*_stepb`; uses the
  `--linqxx` slot, `style.CAND`). Seed 2 shown (seed 0 fails A4(a)), ranges over seeds 0–2. Caches extended with `sb0`–`sb2`
  (`broadband_stats.pkl`, `oracle_errors.npz`) and `rom/periodic/compare_stepb.csv`.
- 23 Dec, follow-up after closing (user: relax the A4(a) rejection, equal seeds). The seed means above already include the seeds that
  blew up without sg2; only the unsafeguarded oracle row drops them. Broadband over seeds 0–4: lumped 0.128 ± 0.045 (seeds 0–2:
  0.097), ΔM_x+ΔT_w 0.130 ± 0.022 (0.126), linqxx 0.112 ± 0.037 (0.122), so three seeds are too few. Seeds 3–4 of the three
  step-burst models: training 56605253 / 56605254, chain 56605255 (`run_stepb_seeds_chain.sh`), which also runs the oracle
  with `_sg2` for seeds 0–4 of all six models. Scores: `paper/scores/stepb5`, `stepb_table.py stepb5 5`.
- 23 Dec, seeds 0–4 result (all runs completed; `paper/scores/stepb5`, `stepb_table_stepb5.csv`). Broadband PDF distance: linqxx
  0.112 ± 0.037, lumped 0.128 ± 0.045, ΔM_x+ΔT_w 0.130 ± 0.022, 11-step lumped 0.138 ± 0.048 (seeds 3, 4: 0.158, 0.215),
  one-step 0.191 ± 0.110, 11-step linqxx 0.245 ± 0.073. The 3-seed lead of the 11-step lumped model (0.106) does not hold.
  Unsafeguarded oracle blow-ups (of 5): ΔM_x+ΔT_w 0, linqxx 0, lumped 1, 11-step lumped 1, one-step 3, 11-step linqxx 3;
  with `_sg2` all 30 runs reach t = 99.9. Conclusion of the plan unchanged.

# Progress tracker: structured-closure / Orr–Sommerfeld plan

_Context for Claude sessions. Updated 8 Dec 2026. Plan: `structured-closure-os-plan.md`. Branch: `structured-closure` (from `main` @ 719b7da, not pushed). Results: `docs/results/orr-sommerfeld.md`, `docs/results/structured-closure.md`. Explainer for Krishna: `docs/explainers/2026-11-16-structured-closure-explainer.md`._

## Decisions taken (16 Nov)

- **Branch from main.** The functional-form plan (FF plan) is copied in, marked *secondary*. Its Phase 0 lives on `functional-form-v2` (not merged).
- **D2 = L2:** the closure's linear part must match OS through (a, b, c, d), fitted over the forced band with D = D_OS imposed. Consequence: g₃ (the h_xx term) is in the default structured model.
- **D3 = yes, as short comb-forced DNS from scratch** (not broadband restarts): five β = 45° cases, LX = 200, comb up to 0.97 ω_c.
- **Inlet problem:** investigated. It was a write-out artefact, now fixed (`5df0595`).
- **Extract all pending closure files,** and fully redo the four stale ones (`decisions.md`, 16 Nov).

## Task status

| Task | Status | Where |
|---|---|---|
| 0.0 plan in repo | done | `docs/plans/` |
| B.1 temporal OS, B.2 spatial OS | done | `analysis/orr_sommerfeld/os_solver.py` |
| B.3 verification | done, all pass | `verify.py` |
| B.4 case table (85 cases) | done | `case_table.py`, `summarize_case_table.py` |
| B.5 DNS linear region | oracle case done; comb DNS done 17 Nov (Re 80–200 match OS; Re 40 matches in x 30–100; Re 20 correction below scatter) | `b5_dns_linear.py`, `comb_dns/analyse_comb.py` |
| B.6 ROM linear (comb inlet) | done (3 cases × Lavalle, sum, separate) | `b6_rom/` |
| B.7 linear closure targets | done (85 cases); DNS check done for the oracle case at 10 Hz | `linear_targets.py`, `b7_dns_check.py` |
| B.8 (a, b, c, d) fits | done (85 cases) | `linear_targets.csv`, columns `band_abcd_*` |
| Gate GB | passed; D2 = L2 | `orr-sommerfeld.md`, "Gate GB summary" |
| A.1–A.4 Phase A | done | `scripts/structured-closure/` |
| ROM first-cell fix | done (`5df0595`) | `rom/lavalle-cpp/src/main.cpp` (`INLETFIX`) |
| ROM `none` oracle option | done | `main.cpp` |
| Cache v2 (FF 1.1, shared) | building | `pipeline/cache_v2/build_cache_v2.py` |
| C.1–C.3 training | V1 sweep done 17 Nov (seed 0; seed 1 = backup): `ml/structured_closure/` (`train.py`, `run_sweep.sh`, `summarize_runs.py`); L2 = OS dispersion residual at 85 OS points (`os_dispersion.py`, `losses.py`), λ_lin = 10 | runs in `$THINFILM_STORE/codes/ml-models/structured_closure/runs/` |
| C.4–C.10 solver | done 17 Nov: `StructuredClosure` (tables in h, `export_tables.py`), ΔP flux hook, relaxation source with zero-sum D_G; uniform film exact, comb runs match the model's linear dispersion (3–4%) | `rom/lavalle-cpp` tag `// STRUCTCLOSURE`; `rom_tests.py make/analyse`, `run_rom_tests.sh` |
| Phase D closed loop | first oracle run 17 Nov: structured ≈ ml_sum to t = 5, then crest over-amplification (max h 2.3–3.0 vs DNS 2.1), h error 0.6–1.2 at t = 50 (ml_sum 0.47, exact closure 0.19). Diagnosed 17 Nov (see facts below); power penalty tried, did not help a posteriori | `structured_closure/rom/<run>/oracle_summary.csv`, `oracle_split_summary.csv`, `oracle_power_summary.csv`; `diag_oracle.py` |
| Phase E closed forms, F rollout | not started | |

## Jobs submitted on 16 Nov (check once, do not poll)

| Jobs | What | When done |
|---|---|---|
| 51592372–76 | comb DNS (Re 20, 40, 80, 120, 200 at β 45), `$THINFILM_STORE/datasets/BasC/DNS/comb/<case>/` | Krishna runs `analyse_comb.py` (`docs/plans/comb-dns-instructions.md`); Claude writes up B.5/B.7/B.8 from DNS |
| 51592781 | Re050 closure extraction | build its cache v2: `build_cache_v2.py --cases Re050_Ca0_010_theta45` |
| 51592842 | cache v2 build, 28 cases | **FAILED**: HDF5 lock on a closure file still being written by an extraction. Replaced by 51595693 |
| 51595693 | `pipeline/cache_v2/swap_and_build.sh`, which waits (`afterok`) for extractions 51592928–33 and 35–38 (51592781 and 51592934 had already completed), checks and swaps the four `.new` files (old → `.stale_20261116`), then builds cache v2 for all closure files | read the `cache_v2_full_<id>.out` tail ("swapped …" lines), `check.csv`, `manifest.json`. If it is stuck with DependencyNeverSatisfied, an extraction failed: inspect it, then run the script by hand |
| 51592928–34 | closure extraction: Re10 Ca0.005, Re20 Ca0.002 β90, Re20 Ca0.005 β6.4, Re40 Ca0.002, Re40 Ca0.1 β90, and the partial 3 Nov runs Re10 Ca0.001 β90 and Re20 Ca0.001 β6.4 | add to cache v2 (split `extra`) |
| 51592935–38 | **full redo** of Re10 Ca0.01, Re10 Ca0.1, Re40 Ca0.1 β45, Re10 Ca0.04 β90 into `…h5.new` | **after 51592842**: rename old → `.stale_20261116`, `.new` → `.h5`; rebuild these in cache v2 |

## Pending actions, in order

1. When job 51595693 finishes: confirm the four swaps, report `check.csv`, and refresh `datasets/MANIFEST_dns.csv`. The comb DNS runs wait for burst nodes (Krishna's decision: stay on `bala1s-b`).
2. Write the comb DNS results into `orr-sommerfeld.md` (B.5 multi-frequency, B.7 per-frequency check, B.8 from DNS) and compare with the OS targets.
3. Phase C on cache v2 (σ = 0.5), V1 first, L2 constraint with g₃. Exclude Re10 Ca0.001 β90, Re20 Ca0.001 β6.4, Re40 Ca0.1 β90 (decisions.md, 17 Nov).
4. Later: re-extract the two 3 Nov partial cases when their runs finish.

## Facts to remember

- **Scaling.** T_N = h_N/u_N, from (Re, β, ρ, μ) with g = 9.81: 2.1389 ms for the oracle case. ω = 2π f T_N.
- **Kalliadasis et al. book** (`docs/plans/Book - Kalliadasis Ruyer-Quil - Falling Liquid Films.pdf`, committed on request): its velocity scale is 3u_N, so ω, c and V are 3× ours and We_b = 1/(3Ca). No PDF tools on HiPerGator; text was extracted with a stdlib zlib script in the scratchpad.
- **ROM inlet.** The Chang inlet with `MNOISE = M` is an exact comb at k·f_cut/M; the same holds for the DNS (`filmflow0.c`). Use it for linear tests.
- **Basilisk** ends a run once no time-scheduled event is left. Keep T_OUT and T_DUMP ≤ T_END in tests.
- **MLP spurious equilibria.** Both current MLPs have spurious uniform equilibria at h ≈ 2–3. A hypothesis, not yet tested, is that these cause the sum model's crest over-amplification.
- **A.3 interpretation.** At long wavelength, a ∂ₓq′ term in the q-equation changes *growth* and an in-phase term changes *speed*. The plan's A.3 wording has this the other way round.

## 17 Nov facts (structured closure)

- **Gaussian second derivative is not zero on constants** (scipy truncate=4 and the ROM copy): h_xx(1) = −3.5e-3 (σ 0.5, DNS grid), −1.8e-3 (ROM grid), −1.65e-2 (σ 0.25, DNS). Cache-v2 h_xx/q_xx carry it. Structured closure: ROM uses zero-sum `gauss_deriv_hN`, training subtracts c0·h (`data.c0_second`).
- **GPU is 12× faster than 8 CPU cores** for training (1.1 vs 14 s/epoch); the user relaxed the 2-GPU limit for this session only.
- **L0 (no linear constraint) gives growth errors up to 7–10× the OS peak**; L2 (λ_lin 10) cuts them ~10× at no held-out cost. λ_F anchor does not help.
- Running analysis that imports torch then scipy needs `LD_LIBRARY_PATH=$THINFILM_ENV/lib` (system libstdc++ clash).
- **Oracle a posteriori diagnosis (17 Nov).** A priori all closures fit S to 11–12.5% on the oracle case, but the closure's net power into the waves, <(−S) q'>, is a ~0.1% residual of large front (−0.32) and back (+0.19) contributions; every learned closure gives net input (+1.0e-3 to +2.2e-3) where the DNS gives −3.4e-4. Closed-loop split: flux part alone amplifies crests (max h 2.6–3.0), relaxation alone damps like Lavalle.
- **Power penalty (λ_P 10, 100; `train.py --lam_P`) fixes the a priori net power but not the a posteriori error**: a priori NRMSE rises to 0.16, and the waves drift in phase (−7 units by t = 50 for σ 0.25 λ_P 100; +7.8 for σ 0.5 without penalty), while ml_sum_hhx stays in phase (corr 0.95). Best structured so far: σ 0.25, λ_lin 10, no penalty (in phase, h error 0.60 vs ml_sum 0.47 at t = 50, max h 2.50 vs 2.38).
- **Open:** seed spread of these a posteriori numbers is unknown (seed 1 = backup); broadband held-out a posteriori (gate GD) not yet run; a richer form for wave speed: "V1.5" (κ, g₁–g₃ depend on (h, r = q/h³); flux part unchanged, so still guaranteed hyperbolic) or V2 (also Φ(h, r), hyperbolicity by penalty + limiter). Either needs the ROM to evaluate networks of (h, r) instead of 1D tables (the MLP class in `ml_closure.cpp` can be reused).
- Explainer for Krishna: `docs/explainers/2026-11-17-structured-closure-explainer.md`.

## Next options (17 Nov, end of day). Priority: a posteriori accuracy over interpretability (user's decision)

All use the same training code (`ml/structured_closure/train.py`, L2 at the 85 OS points, λ_lin 10) and the same oracle test (`rom_tests.py`). The ROM change is shared: evaluate networks directly instead of 1D tables (reuse the `MLP` class of `rom/lavalle-cpp/src/ml/ml_closure.cpp`). Do 0 first.

0. **Seed spread:** seed 1 of σ 0.25 / σ 0.5 L10 (`SEED=1 sbatch --export=ALL --array=...` with `run_sweep.sh`), oracle runs. Needed before reading the ±7-unit phase differences.
1. **V1.5:** relaxation coefficients κ, g₁–g₃ as networks of (h, r = q/h³, h_x, q_x; p); flux part (Φ(h), ΔP(h)) unchanged, so still guaranteed hyperbolic. The flat film stays exact; the linear coefficients need only the network values at (1, 1, 0, 0). Risk: gradient inputs act as nonlinear gradient terms (possibly anti-diffusive at fronts).
2. **Flat-film-exact plain MLP + L2:** S = N(h, q, h_x, q_x; p) − N(h, h³, 0, 0; p), a source term like the old `ml_sum_hhx` with the Phase A defects removed (S₀ = e = 0 exactly; OS-matched linear growth). No hyperbolicity or structure guarantees (the ROM flux stays Lavalle's). Easiest ROM path (MLClosure hook plus the subtraction). Baseline for "does the structure help in closed loop?".
3. **V2:** Φ(h, r) in the flux as well; hyperbolicity by penalty plus runtime limiter (plan C.8).
4. **Then:** broadband held-out a posteriori (Phase D, gate GD) for the best of these; optionally add the 11 extra cases to training.

## Meeting material (17 Nov)

- Advisor deck (5 slides, not in git): `docs/meetings/2026-11-17_advisor_structured-closure.pptx`; slide explainer `docs/meetings/2026-11-17_advisor_deck-explainer.md`; rebuild with `scripts/meetings/advisor_2026_11_17_{figs,deck}.py`. Slide 5 is to be updated with the flat-film-exact MLP oracle runs (`figs.py --extra NAME=<run>/oracle_summary.csv`).
- **Flat-film-exact MLP (option 2):** `train.py --model mlp` (`model.FlatExactMLP`, `export_mlp.py`; ROM `FlatMLPClosure`, config key `flat_mlp`). Runs `mlp_s0.25_L{0,1,10}_seed0`, `mlp_s0.5_L10_seed0` (lr 1e-2). The OS constraint costs this unstructured network much more data fit than V1 (smoke: loss 0.10 at L0 vs 0.17–0.59 at L10). ROM runs are ~15× slower than V1 (network evaluated twice per cell per stage): oracle ~1 h, comb Re200 ~2.5 h; `run_rom_tests.sh` now has a 4 h limit. Jobs: 51798464 (uniform + oracle), 51800485 (comb + `oracle_b` copies).
  - **Oracle results (σ 0.25, L0/L1/L10):** see `docs/results/structured-closure.md`, "Flat-film-exact MLP". Right crest heights and power sign; waves 3–6% slow; shape error ~0.3 above exact common to all learned closures. Pending: `mlp_s0.5_L10` oracle (task 19 or `oracle_b`), all comb runs (51800485), then `rom_tests.py analyse` and slide 5.
  - **Next check (cheap):** linear phase speed of each model against OS at the forcing frequency ω ≈ 0.134, to see whether the wave-speed error is linear.
  - **18 Nov, all seed-0 runs analysed** (`rom_tests.py analyse`): σ 0.5 L10 is the best learned closure on the oracle (h error 0.39 at t = 50, 0.62 at t = 100; ml_sum 0.47/1.26, exact 0.19/0.55); comb growth error vs OS 7–11% median for L1/L10 at Re 120–200 (Lavalle 27–39%); L0 fails at Re 200 (47%, waves damped), so the OS constraint matters.
  - **Priority (18 Nov, Krishna):** draft mid-December; maximise ML accuracy; Phase E (closed forms, PySR) de-emphasised; slides on hold.
  - **ROM speed-up (18 Nov):** `FlatMLPClosure` tabulates N(h, h³, 0, 0, 0; p) once per run (h 0.02–8, dh 1e-4, h = 1 a node; `n0_table = 0` disables) and runs the cell loop with OpenMP (`-fopenmp`, `OMP_NUM_THREADS`). Oracle check, 400 steps: max |Δh| 1.5e-9 against the old binary, threads bitwise identical; 0.164 → 0.085 s/step (table) → 0.024 s/step (4 threads).
  - **Seeds:** `SWEEP=mlp SEED=1` tasks 2, 3 (σ 0.25/0.5, L10): job 51936231. Chain job 51936523 (`chain_seed_rom.sh`, afterok) then submits their ROM tests and broadband runs (`rom/broadband/runs_seed1.txt`).
  - **Broadband held-out a posteriori (gate GD):** `broadband.py` (make/analyse) + `run_broadband.sh` (bala1s-b, 4 threads). ROM from a flat film with the DNS Chang inlet parameters (F0 0.025, M 1000, 28 Hz), L 800, t 0–2000, output every 10; statistics over t ≥ 1000, 20 < x < 760 against the DNS closure files (h every 10): h std/skewness, main-crest height (mean, p90), spectral-centroid wavelength, envelope error, PDF distance (W1/std). 7 held-out cases × {lavalle, ml_sum_hhx, v1_s0.25_L10_F0, mlp_s0.25_L10, mlp_s0.5_L10} seed 0: job 51936424. Analyse: `broadband.py analyse --closure lavalle ml_sum_hhx v1_s0.25_L10_F0_seed0 mlp_s0.25_L10_seed0 mlp_s0.5_L10_seed0 --csv ...`.
  - **Not done:** oracle runs with `reinit_every = 10` (not implemented in lavalle-cpp).
  - **Dense broadband a posteriori (18 Nov, done):** `dense_aposteriori.py`, 3 dense restarts × 5 closures, 10 time units from the DNS state (job 51937546). The new MLPs are best on both held-out cases (Re 20: 0.11–0.14 vs `ml_sum_hhx` 0.22 at t = 10; Re 120: 0.25–0.30 vs 0.42); `ml_sum_hhx` is best on Re 40 Ca 0.002. See the results doc.
  - **Queue state, evening of 18 Nov:** broadband seed 0 (51936424) moved to qos bala1s and unthrottled (64-CPU limit relaxed by Krishna until the morning of 19 Nov); seed-1 broadband (51936778) held after its first 2 tasks. **Morning of 19 Nov:** return to ≤ 64 CPUs on bala1s, then `scontrol release 51936778` (throttle 2–4); analyse with `broadband.py analyse`.
  - **19 Nov, broadband seed 0 analysed** (`broadband.py analyse ... --csv rom/broadband/broadband_seed0.csv`; figures `scripts/structured-closure/broadband_fig.py metrics|waves` → `docs/results/figures/structured-closure/broadband_{metrics,waves}.png`). MLP σ 0.5 L10 best on 4 of 6 completed cases (tied with V1 on Re 20); blow-ups (loss of hyperbolicity): `mlp_s0.25_L10_seed0` Re040_Ca0_040_theta45 (t 641), `mlp_s0.5_L10_seed0` Re080_Ca0_010_theta90 (t 401). Table in the results doc.
  - **19 Nov, seed-1 ROM tests analysed:** comb as seed 0; oracle σ 0.5 0.37 / 0.75 at t = 50 / 100, σ 0.25 0.48 / 0.94.
  - **Queue, 19 Nov:** CPU limit back to 64 on bala1s; seed-1 broadband 51936778 released (tasks 2–13, %2). When done: `broadband.py analyse --closure lavalle mlp_s0.25_L10_seed1 mlp_s0.5_L10_seed1 --csv rom/broadband/broadband_seed1.csv` (Lavalle first so the DNS reference row is written).
  - **Next options (not started, ask first):** (a) hyperbolicity safeguard for `FlatMLPClosure` (limit or clip the closure where the discriminant gets small) so no run fails; (b) seed ensemble in the ROM; (c) wider inputs (q_xx, h_xxx); (d) short-rollout fine-tuning (Phase F).
  - **19 Nov, blow-ups diagnosed (preliminary, `crash_diag.py` on the saved snapshots):** both runs first thin the film below the training range (h < 0.28 from t 110 at β 90, t 420 at Re 40 Ca 0.04; DNS minima 0.18-0.29), end with 5-9% of cells there and h down to 0.01, and |S| reaches 10-15 (training y_std 0.17). The "loss of hyperbolicity" is rounding in b² + 4a (= 4 dP/dh exactly for φ = 1) once h → 0. Fixed in `hyperbolic_flux.cpp` (`-DOLD_DISC` keeps the old form). Crash reproductions with `crash_states.h5` dumps: 51975798 (old formula, exact reproduction), 51975799 (new formula) in `rom/crash_diag/`.
  - **19 Nov, safeguard (step 3):** `safeguard.py` + `FlatMLPClosure` keys `clip_*` (0.01-99.99 percentiles of the development data, σ-specific; 0.1-99.9 clamped ~0.1% of oracle cells inside the data) and `taper_h = 0.15 0.25` (from the DNS minima). Binary `rom/safeguard/thinfilm_sg`. Smoke: uniform exact; oracle Δh 3e-4 after 2 time units against unsafeguarded. Validation: ROM tests 51976189 (`rom/runs_sg.txt`), broadband 51976190 (`rom/broadband/runs_sg.txt`), closures `mlp_s0.5_L10_seed0_sg`, `mlp_s0.25_L10_seed0_sg`. Pass: all 7 broadband cases complete; oracle/comb/completed broadband within about ±0.01 of the unsafeguarded runs.
  - **19 Nov, queue:** bala1s-b jobs were waiting for idle nodes; 51975798 (crash reproduction) and 51976189 (safeguard ROM tests, throttle 8) moved to qos bala1s (at most 52 CPUs running there with seed-1 broadband and `secret_tunnel`). 51975799 and 51976190 stay on bala1s-b.
  - **19 Nov, plan:** `docs/plans/flat-mlp-journal-plan.md` (validation set, training schedule, ablation, ensemble, final test). Proposed, not started.

## Lumped Lavalle residual target (7 Dec)
- Idea: train on the whole residual S = RHS_ROM(h, q) − ∂ₜq rather than on the four extracted terms (`data.py` target `lumped`; ROM-replica RHS from `check_momentum_budget.rom_rhs_q`, (t, t−dt) pairs of the 2D snapshots, ROM grid, σ 0.5). Check: `scripts/structured-closure/lumped_check.py` → `structured_closure/lumped/lumped_check.csv`. Correlation with `all_v2` is 0.92–0.99 in 18 of 22 cases, and the lumped rms is 10–40% smaller. Weak cases: Re10 Ca0.1 (0.51), Re40 Ca0.1 (0.72), Re20 Ca0.06 β90 (0.82), Re200 Ca0.02 β6.4 (0.86).
- Jobs: training `SWEEP=lumped` 54532896 (σ 0.5, 0.25) → chain 54532897 (ROM tests, broadband `runs_lumped.txt`, dense a posteriori for the lumped + `mlp_all_v2_s{0.5,0.25}` closures). Analyse with `rom_tests.py analyse`, `broadband.py analyse`, `dense_aposteriori.py analyse --closure lavalle mlp_s0.5_L10_seed0 mlp_all_v2_s0.5_L10_seed0 mlp_lumped_s0.5_L10_seed0 ...`.
- Bug found: in `dense/build/filmflow_restart_profiles.c`, `save_previous` runs before `output_profiles` at the same step, so the `*_m` profile fields equal the current ones (`time_minus == time`) and the one-step row of `budget.csv` is NaN. The windowed rows are valid. **Fixed 7 Dec** in `dns/production/filmflow_restart_profiles.c` (`save_previous` moved after `output_profiles`, as in `dns/oracle/filmflow_restart_mono.c`), then copied to `dense/build` and rebuilt. Check run: `dense/Re120_Ca0_010_theta45/run_t1500_ordertest` (job 54545496, t 1500 → 1500.05, profiles every 0.01): verified, time 1500.05 vs time_minus 1500.0467, max|q − q_m| = 0.011.
- Windowed dense budget (σ 0.5, method b, Δ = 0.01 → 1): Re120 0.008, Re40 Ca0.002 0.04 → 0.016, Re20 0.034 → 0.030, Re10 0.13 → 0.07.
- **Results (7 Dec)**, CSVs in `structured_closure/lumped/`:
  - Dense a posteriori, h error at t = 10: Re20 0.114 (lumped σ 0.5) vs 0.136 (`mlp_s0.5_L10_seed0`) vs 0.509 (all_v2 σ 0.5); Re120 0.238 vs 0.302 vs 0.342; Re40 Ca0.002 0.083 vs 0.219 vs 0.268. Lumped σ 0.5 is best at every time ≥ 1 on all three cases; σ 0.25 is second.
  - Oracle 10 Hz: lumped σ 0.5 is 0.031/0.125/0.224/0.395/0.394/0.725 at +1/5/10/20/50/100, max h 2.12 (DNS 2.08), vs `mlp_s0.5_L10_seed0` 0.064/0.165/0.212/0.331/0.392/0.615, max h 2.23. Comb growth and the uniform film are the same as `mlp_s0.5_L10_seed0`.
  - Broadband (7 test cases): lumped σ 0.5 has the best PDF distance on Re20 (0.016), Re120 β45 (0.041) and Re80 β90 (0.096; `mlp_s0.5` blew up there), but **blew up (NANSTOP) on 3 of 7**: Re40 Ca0.04 at t 274, Re120 Ca0.02 β90 at t 333, Re200 β6.4 at t 395. Lumped σ 0.25 completes all 7 runs but is less accurate. `run_broadband.sh` exits 0 even when `thinfilm` exits 1: check `bb_*.out` for "exit 1" / `crash_states.h5`.

### Burst smoke test (7 Dec, lumped-burst-plan.md tasks 1–2)

- `dns/production/setup_burst_runs.py` + `run_burst_array.sh` (bala1s-b, 16 CPUs, 2 h). Dry run of the full set:
  504 bursts (18 missing dumps; 3 skipped by the dump-hygiene rule: Re010 Ca0.01 @2000, Re010 Ca0.1 @1600,
  Re040 Ca0.1 β45 @1850).
- Smoke test: 15 bursts at T0 = 1000 with an end snapshot, job **54587691** (array 0–14), list
  `$THINFILM_DATA/BasC/DNS/burst/lists/smoke.txt`. Check: `python scripts/burst/check_bursts.py <list>`.
- A burst has 100 profiles (T0+0.01 … T0+1.00); there is no profile at T0, so the single window is 2Δ = 0.99.
- Smoke-test result: all 15 exit 0 in 1.5–4 min, 100 profiles each, t−dt ≠ t, profiles = 2D snapshot. Inlet check
  passes in 14; **Re080 Ca0.01 β45 fails** because its source record is unforced after t = 350 (decisions.md,
  7 Dec) → dropped from the bursts (470 in total, 456 still to submit). The budget column errored
  (`np.trapezoid` missing in numpy 1.26; fallback added to `profile_budget.py`). Rerun, momentum residual
  (method b, σ 0.5) at 1 step / Δ 0.45: 0.004–0.03 at one step in 13 of 14 cases; windows help mainly Re200 Ca0.005
  β6.4 (0.040 → 0.007) and Re40 Ca0.02 β6.4 (0.026 → 0.012); Re10 Ca0.01 stays at 0.135 → 0.111 (extraction-limited).
  The in-situ one-step ∂ₜq is much cleaner than the 2D-record one: test larger one-step weights in task 4.
  **Gate S passed** (14 cases). Remaining 456 bursts: job **54589198** (array 0–455), list `burst/lists/full.txt`.
- Task 3 started: `pipeline/burst/build_window_targets.py` (window Y and one-step S1 targets + inputs at σ 0.5/0.25,
  `structured_closure/data/burst/w0p5_x50_st8/<case>.npz`, ~6 MB per burst, ~3 s per burst). Smoke-test bursts
  (T0 = 1000): Y equals the trapezoid time average of S1 to 0.2–2 % in 13 of 14 cases, so the window adds
  information only where the one-step ∂ₜq is noisy (Re10 Ca0.01: mismatch 133 %, rms Y 0.039 vs S1 0.097).
  S1 at T0+0.01 vs the 2D-record lumped target at T0: corr ≥ 0.99 in 11 cases; 0.92 Re40 Ca0.02 β6.4,
  0.70 Re200 Ca0.005 β6.4, −0.48 Re10 Ca0.01.
- Task 4 code: `train.py --target burst` (`build_burst`, `window_loss`, `evaluate_window`; `data.load_burst`).
  Loss = lam_one·one-step (every `--one_every` 10th profile) + lam_win·window (trapezoid over every `--win_every`
  profile) + 10·OS; held-out cases are evaluated against the 2D-record lumped target. CPU smoke test on the
  smoke-test bursts runs. Task 5: `SWEEP=burst` in `run_sweep.sh`, σ {0.5, 0.25} × lam_one {0.1, 1}, lam_win 1,
  win_every 2, 2 h GPU (submitted 8 Dec, below).

### Bursts, targets, first burst training (8 Dec, lumped-burst-plan.md tasks 2–5)

- **Bursts:** job 54589198 done, 456/456 with 100 profiles, dt PASS, exit 0 (`check_bursts.py full.txt --no-budget`).
  Re050 Ca0.01 T0 = 1300/1800 failed the inlet check falsely: the source `inlet_signal.dat` has three appended
  segments (original 0–1070, unforced 10 Nov restart 1050–4819, forced rerun from 1000) and `load_inlet`'s exact-time
  de-duplication interleaved them. Against the rerun: 1e-7. Fixed (latest segment wins, f308f06); all 56 snapshot
  bursts pass. The rerun is forced throughout (inlet RMS 0.04–0.06 per 100 time units).
- **Targets:** job 54636880 (17 min, `burst_tgt` on bala1s), 470 bursts in 14 cases (Re120 Ca0.01 β6.4: 18).
  corr(Y, ΣwS1) = 1.000 in 13 cases, 0.756 Re10 Ca0.01; corr(S1, 2D lumped) 0.93–0.999, 0.37 Re10 Ca0.01.
  First attempt 54636468 failed: `sbatch --wrap` runs `/bin/sh`, where `source env.sh` searches PATH.
- **First sweep:** 54636881 failed (no target file for the excluded Re080 Ca0.01 → `train.py` now leaves out dev cases
  without burst targets, 8e79523). Rerun **54639667**, 100 epochs, 3.5 min each. Held-out NRMSE (vs 2D-record lumped):
  σ 0.5: 0.316 (λ₁ 0.1), 0.289 (λ₁ 1); σ 0.25: 0.285, 0.276. 1-step lumped: 0.289/0.288 (σ 0.5), 0.273/0.269 (σ 0.25).
  No a priori gain; training-window NRMSE 0.04–0.14.
- **Early stopping** (058ccc0): `train.py --val_bursts m --patience P --min_delta` (burst only; every m-th burst of each
  training case is validation; best weights restored); `run_sweep.sh SWEEP=burst EPOCHS=N ES=1` (suffix `_epN_es`).
  Sweep **54644156** (400 epochs, m 5, P 5): stops at epochs 90 / 370 / 140 / 240 (best 40 / 320 / 90 / 190), held-out
  NRMSE 0.321 / ~0.38 / 0.317 / 0.289 for (σ, λ₁) = (0.5, 0.1) / (0.5, 1) / (0.25, 0.1) / (0.25, 1). Two problems:
  (1) it stops in the high-LR part of OneCycle, where validation jumps ±30 % → needs a minimum epoch count or a plateau
  schedule; (2) longer training raises the held-out error while validation bursts (same cases) keep improving.
- **Broadband a posteriori:** job **54643510** (56 runs, list `rom/broadband/runs_burst.txt`, the four 100-epoch
  burst models plain and `_sg`). At the time of writing 10 finished, all crashes of plain models (t 120–665):
  s0.5 o0.1 on Re40 Ca0.04, Re120 Ca0.01 β45, Re120 Ca0.02 β90, Re200 β6.4; s0.5 o1 on Re40 Ca0.04, Re80 Ca0.01 β90,
  Re120 Ca0.02 β90, Re200 β6.4, Re120 Ca0.01 β45; s0.25 o1 on Re120 Ca0.02 β90. No `_sg` run finished yet.
  Later check (8 Dec): 12 finished, all plain crashes; new: s0.5 o0.1 on Re20 Ca0.01 (t 770), s0.25 o0.1 on Re80
  Ca0.01 β90 (t 1100). Still no `_sg` run finished.
  **Next:** `_sg` burst runs vs `mlp_lumped_*_sg`; rerun `crash_amplitude.py` with the `_sg` twins.
- **Crash diagnosis** (explainer §8.4; full outputs were in the session scratchpad, rerun the scripts to reproduce):
  - `crash_diag.py` on all 10: a trough drains to a near-dry spot (h 0.005–0.03, q ≈ 0; training 0.1st pct of h
    0.278, DNS minima 0.22–0.44), closure evaluated out of range (h out of range in 0.3–40 % of cells), |S| ≤ 0.4
    against 3q/h² 10–300, then q explodes. Onset (where caught): min h ~0.2–0.3 → < 0.02 in 2–19 time units.
  - New `scripts/structured-closure/crash_amplitude.py` (5b5d53d): max/min (99.9/0.1 pct), std h, crest p90 per
    100 time units up to the crash, vs DNS, Lavalle, `mlp_lumped_s0.5_L10_seed0`, `_sg` twin (not readable while
    running). **Troughs too deep, waves not too large:** e.g. Re120 Ca0.02 β90 t 100–200, min h DNS 0.50 vs 0.25
    (crests 1.83 vs 1.51, std ≈ DNS); Re80 Ca0.01 β90 t 100–300, min 0.30–0.40 vs 0.19–0.21. Max/std jump only after
    min h ≈ 0.01. Lavalle also has too-deep troughs in several cases with far too small waves. Some runs follow the
    DNS to t = 500, then dry out within one window (rare single troughs). The 1-step lumped model collapses the same
    way in the same cases.
  - Fix direction (not decided): no state clamp of h/q, no amplitude penalty; target the trough minimum — `_sg`
    taper (0.25 → 0.15) as runtime guard, a trough-region training term, or the rollout loss.
  - **Re20 burst crash** (`crash_diag.py`, explainer §8.5): near-dry stretch x 692–740 (h 0.023, stationary); fluid
    piles up behind it into a hump h ≈ 4.5 (q ≈ 3.5) in ~1 time unit, which blows up at x 671 (not at the min-h cell).
  - **First `_sg` crash:** `mlp_s0.25_L0_seed0_sg` on Re40 Ca0.04 at t 611 (job **54653955**, list `runs_L0.txt`,
    `mlp_s0.25_L0` plain and `_sg`; plain crashed at t 98). Different mechanism: no OS constraint → **waves overgrow
    from t < 100** (crest p90 2.5 vs DNS 1.54, std ×2, min h 0.12 → 0.03 from t 100); film lives ~500 time units as
    dry spots and pools (24 % of cells below the h clamp 0.209). A wave hits a pool / dry-spot edge (h 0.011,
    |h_x| 2.6) and blows up where the taper has S = 0, i.e. in plain Lavalle. `mlp_s0.25_L10_seed0_sg` and Lavalle
    survive (min h 0.31–0.52). Conclusion: the safeguard delays but cannot rescue a wrong state; the model is the cause
    in every crash (deep troughs with λ_lin > 0, overgrowth with λ_lin = 0). Keep λ_lin > 0; fix troughs in training.
- **Burst broadband final (54643510, 56 of 56; task 19 plain s0.25 o0.1 Re120 Ca0.02 β90 finished on 9 Dec: survives to t 2000, final h 0.015–2.15):** plain
  12 crashes / 27; `_sg` 27 of 28 survive. Mean PDF distance (7 cases): lumped s0.5 `_sg` **0.080**, lumped s0.25
  `_sg` 0.107, burst `_sg` s0.25 o0.1 0.102, s0.25 o1 0.104, s0.5 o1 0.142 (6), s0.5 o0.1 0.230 (= Lavalle 0.230).
  **Burst targets give no a posteriori gain** (tie at σ 0.25, worse at σ 0.5); s0.25 o1 best on Re120 β45 (0.038)
  and Re120 Ca0.02 β90 (0.061). Troughs (h p0.1, t ≥ 1000): lumped and burst σ 0.25 `_sg` 0.19–0.45 (DNS 0.23–0.44);
  burst σ 0.5 `_sg` still 0.06–0.08 on Re40 (9–16 % of cells < 0.2). The one `_sg` crash (s0.5 o1 `_sg`, Re120 Ca0.02
  β90, t 1664) is a **drain-out**: dry spot at x ≈ 690 from t ≈ 1030, mean q reverses to −2.9, film leaves through
  the inlet (mean h → 0.1). **Cause: the safeguard's clamp corner** (`scripts/structured-closure/drain_diag.py`):
  thick backflowing pools (h ≈ 2.9, q − h³ ≈ −27) are clamped to (h 2.73, q − h³ −14.59), where −S = −0.50
  (backward; +0.48 at −10), larger than gravity minus drag; in wet q < 0 cells −S_sg −0.06 to −0.30 vs src +0.07 to
  +0.09; wet cells above the h clamp 1.5 % → 67 % (t 1040 → 1400). Positive feedback. Fix candidates: fade the
  closure to zero out of range, or clamp (h, q − h³) jointly. Explainer §8.6.
- **Δ study** (`scripts/burst/delta_qoi.py`, job 54679534; `build_window_targets.build_runs(rhs=True)`; figures
  `docs/meetings/2026-12-08/delta_fig*.png`, not in git; explainer §8.7): raw budget residual 0.012–0.12 (1 step) →
  0.004–0.03 (Δ 0.49), filtered nearly flat in Δ; the window keeps 78 % (median; 30–93 %) of var(S1) at Δ 0.49;
  corr(Y_Δ, S̄1_Δ) = 1.000 except Re10 (0.79, flat in Δ: extraction-limited); model window NRMSE falls only slowly
  with Δ, lumped s0.5 best on the held-out dense runs at every Δ. With the σ 0.5 filter the one-step target is
  already clean, which is why the window loss adds little. Window loss alone not pursued further.
- Seed-1 lumped broadband (54585363, 8 Dec check): 5 of 14 plain runs crashed (s0.5: Re40 Ca0.04, Re80 Ca0.01 β90,
  Re120 Ca0.02 β90, Re200 β6.4; s0.25: Re120 Ca0.02 β90); all 14 `_sg` runs completed. Seed-0 `_sg` (54585100),
  seed-1 ROM tests (54585352) and dense (54585365) all exit 0. Not analysed yet.

### Safeguard fix `_sg2` (9 Dec)

- **Cause addressed:** the per-input clamp maps thick backflowing pools to the data corner (drain-out, explainer §8.6).
- **Fix:** keep the clamps and thin taper; multiply S by a smooth in-distribution weight: fade to 0 when q leaves the
  training band q_lo(h) ≤ q ≤ q_hi(h) (0.1/99.9 percentiles of q in 0.1-wide h bins with ≥ 100 points; width 0.5 in
  q) or h rises from 2.73 to 2.98. `FlatMLPClosure` keys `env_h`, `env_qlo`, `env_qhi`, `env_dq`, `fade_h` (absent =
  old path); `safeguard.py` (`envelope`, names ending `_sg2`); band cached in `data/q_envelope_s0p5.json`.
- **Offline checks:** fade active in 0.09 % of training and 0.08 % of held-out DNS cells, ≤ 1.2 % of wet cells in the
  broadband runs that worked, 11 % in the drain-out run. Drain-out replay: −S in wet q < 0 cells −0.14 to −0.86 → ~0;
  domain mean −0.07 → +0.003. 3-time-unit ROM run: keys parsed, bit-identical to `_sg` while inactive.
- **Broadband job 54844092** (21 runs, list `rom/broadband/runs_sg2.txt`, installed `thinfilm` rebuilt 9 Dec with
  `_sg2` and `NANSTOP`): `mlp_lumped_s0.5_L10_seed0_sg2`, `mlp_burst_s0.5_o1_L10_seed0_sg2`,
  `mlp_s0.5_L10_seed0_sg2` × 7 held-out cases. Tasks 1, 5, 10, 17 stalled (~1.5 h, then 7× slower,
  node/I/O, not the model) and were rerun as 54867823 on qos bala1s (list `runs_sg2_redo.txt`).
- **Result (`rom/broadband/broadband_sg2.csv`; explainer §8.8):** 21 of 21 finish. Mean PDF distance: lumped σ 0.5
  `_sg` 0.080 → `_sg2` **0.081** (all cases ±0.01); ΔC MLP 0.124 → 0.120 (Re80 β90 0.077 → 0.057); burst σ 0.5 λ₁ 1
  0.142 (6) → 0.092 (7): drain-out case survives (0.067), Re40 0.315 → 0.042 (trough p0.1 0.06 → 0.38). Remaining
  thin trough: burst Re120 β90 p0.1 0.09. **`_sg2` replaces `_sg` as the reported safeguard.**



### Seeds, flat-start check, broadband table (9 Dec, evening)

- **Lumped σ 0.5 seeds 2–4:** `SWEEP=lumpseed` in `run_sweep.sh` (task i = seed `SEED0`+i, default 2). Training
  54951158 (array 0-2%2, 1 CPU); chain 54951160 (afterok): ROM tests (bala1s, throttle 10) and broadband `_sg2`
  (bala1s-b, list `runs_lumpseed.txt`). Purpose: the lumped result (0.080) rests on seed 0; seed 1 `_sg` is 0.216.
- **Oracle flat start, Lavalle (`rom/oracle_t0/lavalle`):** periodic with the forcing (t vs t+T rms 3 %), but its own
  state: wavelength 69 vs DNS 90, crest max 0.65 of DNS, shifted error ≈ 1.1 over 1800–1900 (restart from DNS:
  0.47–0.65). The shift/shifted-error metric is not meaningful when wavelengths differ; compare wavelength, crest
  height and h PDF for the t = 0 ML runs. Figures `docs/meetings/2026-12-09/oracle_t0_lavalle_{phase,snapshots}.png`.
- **`scripts/structured-closure/broadband_table.py`:** one table from all `broadband_*.csv` (latest t_last wins), run
  status from the run dirs (ok / crash / partial), `--update <runs>` analyses new runs, `--md` writes markdown.

### DNS validation runs for the paper (9 Dec, bala1s-b)

- **Liu & Gollub (1994), Re 19.33, Ca 0.009534, β 6.4°, monochromatic, from a flat film** (`dns/oracle/filmflow0_mono.c`,
  LX 800, MAXLEVEL 14, AMP 0.03, T_END 1000, 16 CPUs, 4 days): 1.5 Hz job 54952599, 3 Hz job 54952600, in
  `BasC/DNS/oracle/Re019_33_Ca0_00953_theta6_4_f{1_5,3}Hz/run_t0/`. 1.5 Hz is their Fig. 5 (measured profile); with
  the earlier 4.5 and 7 Hz runs (timed out at t ≈ 1613 / 1810) this covers their Fig. 6 set.
- **Mesh study, oracle case (Re120 Ca0.01 β45, 10 Hz), levels 13/14/15 over t 650–750** (2.14 forcing periods; the
  initial transient has left by t ≈ 410, so this is the periodic state, as 1800–1900). A level-14 dump cannot restart
  at level 15: on the multigrid `restore()` resets the depth from the dump. Hence each level restarts from its own
  t = 650 dump, all with `filmflow_restart_mono.c`, CFL 0.05, DT 0.003, profiles every 0.01, snapshots/dumps every 50.
  Dirs `codes/basilisk/physics-tests/bc-blowup-fix/length-check/mesh_restart_t650/{L13,L14,L15}`:
  - L14 restart 54953560 (from `L800/dump-000650`, 16 CPUs); L15 restart 54953561 (from `L800_Level15/dump-000650`,
    32 CPUs);
  - L13 from a flat film to t 650 54953562 (`filmflow0_mono.c`, output every 50), then L13 restart 54953563 (afterok).
  - Storage ≈ 73 GB. The October L15 source is not in its directory; its waves match L14 (crest 1.833 vs 1.834), so
    the forcing is taken to be the same 10 Hz, AMP 0.03. Check for a jump in the profiles at t = 650 before use.
  - Side check: L14 650–750 profiles vs the 1800–1900 oracle profiles (crest height, wavelength, speed).
- **Denner et al. (2018, JFM 837) experiment validation** (the comparison Dhopeshwar et al. 2025, Phys. Fluids 37
  092121, use in their Fig. 4; PDFs in `docs/plans/`, not committed). Experiment: glass plate at β = 20°, valve-
  modulated monochromatic flow-rate forcing, PLIF film height + PTV velocity at x_m = 0.256 m; fluid C (45 % aq.
  glycerol, ρ 1113, μ 6.42e-3, σ 0.0597, Ka 346). Compared quantities: h(x) and interface velocity u_s(x) near x_m
  (their Figs. 9–10, with c_Exp, c_DNS), h_max, h_min, c vs Re at 7 Hz (Fig. 11). Forcing amplitude not given in the
  text; AMP 0.05 taken from Dhopeshwar. Runs (`dns/oracle/filmflow0_mono.c`, production mesh LX 800, MAXLEVEL 14,
  CFL 0.1, T_END 600, snapshots every 5, gas properties = code defaults; bala1s-b, 16 CPUs), in
  `BasC/DNS/validation/denner2018/<case>/run_t0/`:
  - C3: Re 45.1, Ca 0.02536 (h_N 1.103 mm, f* 0.0327, x_m 232 h_N), job 54954092;
  - C6: Re 77.0, Ca 0.03623 (h_N 1.318 mm, f* 0.0274, x_m 194 h_N), job 54954119.
  - We and Ka match Denner's Table 1. To do: h, u_s, c, h_max, h_min at x_m; experimental values from the figure
    bitmaps (no PDF renderer on HiPerGator; stdlib conversion).

### Status check (9 Dec, ~23:00)

- **Seeds 2–4 trained** (54951158, 60 s each); chain 54951160 submitted ROM tests **54951569** (15 tasks; 7 done) and
  broadband **54951583** (21 runs, `runs_lumpseed.txt`; t ≈ 270–354 after 36 min, ~3.5 h to go).
- Broadband 54936883 (seed-1 lumped `_sg2`): t ≈ 1126–1159, ~1.7 h to go. Broadband 54947764 (no-OS σ 0.5, ΔC and
  lumped): t ≈ 470–554, ~3 h. No crashes so far. ROM tests 54947763 (no-OS): 6 of 10 done.
- Oracle flat start 54936498: Lavalle done; ML runs at t ≈ 1026–1312 of 1900, ~1–2 h.
- DNS (bala1s-b), all running without errors; finish times from current speed:
  Liu & Gollub 1.5 Hz 54952599 t 21/1000 (~23 h), 3 Hz 54952600 t 19/1000 (~26 h); Denner C3 54954092 t 14/600 (~13 h),
  C6 54954119 t 17/600 (~9 h); mesh L14 54953560 t 661/750 (~3 h, profiles being written), L15 54953561 t 651.3/750
  (~28 h; dt 0.0017 CFL-limited vs 0.0025 at L14), L13 flat start 54953562 t 52/650 (~4.5 h), then L13 restart
  54953563 (pending on dependency, ~1 h).
- Digitised validation data: `BasC/DNS/validation/{denner2018,liu_gollub}/digitized/` (scripts `scripts/validation/`,
  explainer `docs/explainers/2026-12-09-dns-validation-explainer.md`).

### Status check and broadband results (10 Dec, morning)

- **Finished (all exit 0):** broadband 54936883 (seed-1 `_sg2`), 54947764 (no-OS), 54951583 (seeds 2–4); ROM tests
  54947763, 54951569; oracle flat start 54936498; mesh L14 restart 54953560 and L13 (54953562 spin-up, 54953563 restart),
  10000 profiles each.
- **DNS still running (bala1s-b, 4-day limit), estimates from mean speed:** Denner C6 54954119 t 520/600 (~1.5 h),
  C3 54954092 t 350/600 (~7 h); Liu & Gollub 1.5 Hz 54952599 t 372/1000 (~17 h), 3 Hz 54952600 t 343/1000 (~19 h);
  mesh L15 54953561 t 687/750 (~17 h).
- **Broadband (h-PDF Wasserstein / DNS std, 7 held-out cases, all 7/7 finished, no crashes)**, from
  `broadband_table.py --update`:

  | closure | Re20 | Re40 | Re80b6 | Re80b90 | Re120b45 | Re120b90 | Re200b6 | mean | crest |
  |---|---|---|---|---|---|---|---|---|---|
  | lumped L10 seed0 `_sg2` | 0.015 | 0.043 | 0.070 | 0.098 | 0.048 | 0.115 | 0.179 | 0.081 | 0.97 |
  | lumped L10 seed1 `_sg2` | 0.043 | 0.127 | 0.250 | 0.060 | 0.135 | 0.651 | 0.154 | 0.203 | 1.03 |
  | lumped L10 seed2 `_sg2` | 0.042 | 0.080 | 0.202 | 0.265 | 0.067 | 0.117 | 0.089 | 0.123 | 0.97 |
  | lumped L10 seed3 `_sg2` | 0.034 | 0.139 | 0.184 | 0.085 | 0.138 | 0.067 | 0.134 | 0.112 | 1.00 |
  | lumped L10 seed4 `_sg2` | 0.039 | 0.076 | 0.087 | 0.065 | 0.054 | 0.131 | 0.164 | 0.088 | 0.95 |
  | lumped L0 (no OS) seed0 `_sg2` | 0.119 | 0.325 | 0.255 | 0.127 | 0.159 | 0.083 | 0.084 | 0.164 | 1.03 |
  | ΔC L0 (no OS) seed0 `_sg2` | 0.039 | 0.698 | 0.070 | 0.097 | 0.102 | 0.108 | 0.083 | 0.171 | 0.99 |
  | ΔC L10 seed0 `_sg2` | 0.052 | 0.298 | 0.042 | 0.057 | 0.063 | 0.064 | 0.264 | 0.120 | 1.03 |

  - Seed spread of the lumped model (seeds 0–4): mean 0.121 ± 0.05. Seed 0 is the best of five; report the seed
    mean (or median) in the paper, not seed 0 alone.
  - No-OS is worse (lumped 0.164 vs 0.081; ΔC 0.171 vs 0.120), but this is seed 0 only and the gap is comparable to
    the seed spread; no-OS seeds are needed before claiming the OS constraint helps a posteriori.
  - Re40 is the weak case without OS (ΔC 0.70, lumped 0.33).

### Extended training split: +10 DNS cases (10 Dec)

- Data inventory (`param_space`): 84 case folders, 36 with DNS output (48 set up, never run); all 36 have closure
  files. 15 development + 7 held-out in use, 3 excluded (17 Nov), 1 partial (Re010_Ca0_005_θ45, t 1420), and
  **10 complete (t = 2000) cases in neither split**: Re010_Ca0_040_θ90, Re020_Ca0_002_θ90, Re020_Ca0_005_θ6.4,
  Re020_Ca0_020_θ6.4, Re040_Ca0_002_θ45, Re040_Ca0_002_θ6.4, Re040_Ca0_005_θ45, Re080_Ca0_005_θ45, Re080_Ca0_060_θ45,
  Re120_Ca0_005_θ45 (2010 snapshots, +51% on the 3947 development snapshots).
- Code: `extra_development_cases` in `ml/functional_mlp/data_config.json` (original split untouched);
  `data.split(extended=True)`, `train.py --extended`; `safeguard.py` takes clip ranges and q envelope from each run's
  `config.json` train_cases (15-case runs keep `clip_ranges_s0p5.json`; the 25-case split caches
  `*_s0p5_n25_7f3e42eb.json`); `run_sweep.sh SWEEP=lumpext`; `prep_extended.sh` (builds the new npz once, so the
  parallel GPU tasks do not race).
- Jobs: prep **55014696** → training **55014697** (lumped σ 0.5, L10, seeds 0–4, `mlp_lumped_s0.5_L10_ext25_seed*`,
  array %2) → chain **55014698** (ROM tests, broadband `_sg2`, `runs_lumpext.txt`). Compare with the 15-case seeds
  0–4 (mean 0.121 ± 0.05): `broadband_table.py --update <ext25 _sg2> --closure 'mlp_lumped_s0.5_L10_*seed*_sg2'`.
- Watch: Re020_Ca0_002_θ90 (We 0.04) and Re040_Ca0_002_θ45/θ6.4 (We 0.08) are in the low-We regime where one-step ∂ₜ
  and the budget are unreliable; check target rms/NaN in the prep log; first to drop if the 25-case models are worse.
- **Status (10 Dec):** prep 55014696 done (37 s; all 25 cases loaded, no NaN in the lumped target; low-We cases have
  ordinary target rms 0.11–0.29). Training 55014697 done (seeds 0–4, ~1.5–2 min each). Chain 55014698 submitted ROM
  tests **55015266** (25 tasks; 20 done) and broadband **55015303** (35 runs, running, ~4 h).
  - Safeguard ranges barely change: clip_h [0.209, 2.731] → [0.215, 2.695]; clip_dq [−14.6, 0.48] → [−13.7, 0.55].
  - A priori held-out NRMSE (lumped target, 7 cases), 15 → 25 training cases: mean 0.280–0.293 → 0.269–0.275 over
    seeds 0–4, worst case 0.80–0.90 → ~0.75. Small, consistent gain in every seed; seed spread narrower.
    A posteriori (broadband) pending.
- **Status (10 Dec, later):** ROM tests 55015266 all 25 done (exit 0). Broadband 55015303: 35 runs running, no crashes,
  t ≈ 645–765 of 2000 after 1.5 h (~2.5–3 h to go). Next: `broadband_table.py --update` on the five `ext25 _sg2`
  closures vs the 15-case seeds 0–4 (0.121 ± 0.05).
- **Status (10 Dec, +1 h 44 min):** broadband 55015303 all 35 running, no crashes, t ≈ 750–890 of 2000 (~2.5 h to go).
- **Status (10 Dec, +4 h 27 min):** broadband 55015303: 33/35 COMPLETED, tasks 2 and 14 still running, no crash_states.h5. DNS: Denner C6 54954119 COMPLETED (t 600, 11 h 04 min, exit 0); Denner C3 54954092 t 511/600 (~2.5 h); Liu & Gollub 1.5 Hz 54952599 t 547/1000 (~12 h); 3 Hz 54952600 t 517/1000 (~13 h); mesh L15 54953561 t 709/750 (~10 h, ~4 time units/h).

### Broadband result: ext25 vs 15-case (10 Dec)

Broadband 55015303 finished: 35/35 COMPLETED, exit 0, no crash_states.h5, all to t = 2000. Table from `broadband_table.py --update mlp_lumped_s0.5_L10_ext25_seed{0..4}_sg2 --closure 'mlp_lumped_s0.5_L10_*seed*_sg2'` (per-case CSVs `rom/broadband/broadband_upd_mlp_lumped_s0.5_L10_ext25_seed*_sg2.csv`).

h-PDF distance (Wasserstein / DNS std, t ≥ 1000), mean over seeds 0–4:

| Training | Re20 | Re40 | Re80 β6 | Re80 β90 | Re120 β45 | Re120 β90 | Re200 β6 | Seed mean | Excl. Re120 β90 |
|---|---|---|---|---|---|---|---|---|---|
| 15 cases | 0.035 | 0.093 | 0.159 | 0.115 | 0.088 | 0.216 | 0.144 | 0.121 ± 0.049 | 0.106 |
| 25 cases | 0.048 | 0.089 | 0.076 | 0.074 | 0.056 | 0.398 | 0.170 | 0.130 ± 0.015 | 0.085 |

- Per-seed means, 25 cases: 0.122, 0.108, 0.136, 0.136, 0.148 (15 cases: 0.081, 0.203, 0.123, 0.112, 0.088). Seed spread drops by ~3×; best single seed is still 15-case seed 0.
- Five of seven cases improve (Re80 β6 halves); Re20 and Re200 β6 slightly worse.
- **Re120 β90 regresses in every ext25 seed** (0.28–0.48): waves too large (h std 0.52 vs DNS 0.33, crest ratio 1.11–1.22). The 15-case models had this only in seed 1. Likely the added (mostly low-Re/low-Ca) cases pull the fit away from the high-Re, high-Ca corner.
- Re200 β6: skewness goes positive in several ext25 seeds (DNS −0.47).
- Open: diagnose Re120 β90 (drop the three low-We cases Re020_Ca0_002_θ90, Re040_Ca0_002_θ45/θ6.4 and retrain; or compare the closure at this case between the two training sets).
- **DNS status (10 Dec, evening):** no NaN/errors in logs. Denner C3 54954092 t 582/600 (~30 min); Liu & Gollub 1.5 Hz 54952599 t 628/1000 (~10 h); 3 Hz 54952600 t 598/1000 (~11.5 h); mesh L15 54953561 t 718/750 (~8 h). Denner C6 already done; C3+C6 comparison against digitised data once C3 finishes.
- **DNS status (10 Dec, 21:35):** Denner C3 54954092 COMPLETED (t 600, 17 h 22 min, exit 0), so C3 and C6 are both done and ready for the digitised-data comparison. Mesh L15 54953561 t 744/750 (~1.5 h); Liu & Gollub 1.5 Hz 54952599 t 857/1000 (~4 h); 3 Hz 54952600 t 833/1000 (~4.5 h). No NaN/errors in logs.

### Denner et al. (2018) validation: C3 and C6 vs experiment (10 Dec)

`scripts/validation/denner_compare.py` (snapshots t 400–600, every 5; h = column integral of f, u_s = u in topmost cell
with f ≥ 0.5; h_max/h_min = mean local extrema within x_m ± λ; c = crest displacement between snapshots; profile =
last snapshot shifted ≤ λ/4 to minimise h rms vs experiment). Figure `BasC/DNS/validation/denner2018/comparison/denner_C3_C6_profiles.png`.

| Case | Quantity | Ours (± sd) | Exp | Denner DNS | Ours−Exp | DDNS−Exp |
|---|---|---|---|---|---|---|
| C3 | h_max/h_N | 1.805 ± 0.015 | 1.928 | 1.809 | −6.4 % | −6.2 % |
| C3 | h_min/h_N | 0.511 ± 0.036 | 0.468 | 0.527 | +9.3 % | +12.6 % |
| C3 | c/u_N | 2.236 ± 0.014 | 2.395 | 2.408 | −6.6 % | +0.5 % |
| C6 | h_max/h_N | 1.686 ± 0.120 | 1.823 | 1.740 | −7.5 % | −4.6 % |
| C6 | h_min/h_N | 0.631 ± 0.110 | 0.525 | 0.565 | +20 % | +7.6 % |
| C6 | c/u_N | 2.021 ± 0.042 | 2.095 | 2.039 | −3.5 % | −2.7 % |

- Profile rms vs experiment (h, u_s): C3 ours 0.085 / 0.152 vs Denner DNS 0.089 / 0.212 (ours shifted to best fit,
  Denner's not); C6 ours 0.134 / 0.272 vs 0.054 / 0.094.
- C3: wave shape, front and ripples match Denner's DNS; amplitudes match Denner's DNS, but c is 6.6 % low (λ 68.3 vs
  73.4 h_N from Denner's c/f).
- C6: waves not yet a steady periodic train at x_m (crest sd 0.12 vs 0.015 for C3); strong capillary ripples ahead of the
  crest (h ≈ 0.93) absent in experiment and Denner's DNS → h_min +20 %; crest u_s ~12 % low in the t = 600 snapshot.
- Forcing u = U_N(z)[1 + 0.05 sin 2πft] is identical to Dhopeshwar et al. (2025); Denner gives no amplitude. Mesh ours
  Δx = Δy = 0.049 h_N, H 6.25 h_N (Dhopeshwar Δx 0.12, Δy 0.03 h_N, H 5 h_N). Dhopeshwar's Fig. 4 comparison is
  qualitative only (profiles, "captured the trend … particularly for the main wave hump", u_s oscillations upstream of
  the hump attributed to numerical artifacts); no h_max/h_min/c numbers to compare against.
- Open: second forcing amplitude for C6 (e.g. 0.03 / 0.08) (Dhopeshwar Fig. 4 digitised below).

### Dhopeshwar et al. (2025) Fig. 4 digitised: three-way comparison (10 Dec)

`scripts/validation/digitize_dhopeshwar.py`: Fig. 4 is a raster image in the PDF (1453 × 1076); zlib decode, axis
calibration from frame lines and ticks, black "Present work" curve traced per pixel column (~0.11 mm). Calibration check:
blue markers vs the exact vector digitisation of Denner's experiment, bias ≤ 0.003 in value, ≤ 0.1 mm in x. Narrow
front spikes are not resolved (midpoint of the vertical stroke). Data: `BasC/DNS/validation/dhopeshwar2025/digitized/`.
`denner_compare.py` now adds their curve to the figure and prints a single-profile table.

Profile rms vs experiment (h / u_s); Dhopeshwar as plotted → after the x shift that minimises the h rms:

| Case | Ours | Denner DNS | Dhopeshwar (as plotted) | Dhopeshwar (shifted) |
|---|---|---|---|---|
| C3 | 0.085 / 0.163 | 0.084 / 0.205 | 0.157 / 0.588 | 0.080 / 0.179 (dx −1.2 mm) |
| C6 | 0.134 / 0.274 | 0.051 / 0.116 | 0.077 / 0.091 | 0.077 / 0.091 (dx 0) |

- C3: all three DNS equally close to the experiment once fronts are aligned; crest h ours 1.81, Denner DNS 1.84,
  Dhopeshwar 1.78 (Exp 1.91); our shape is closest to Denner's DNS.
- C6: Dhopeshwar clearly better than ours, mainly crest u_s (2.16 vs ours 1.96, Exp 2.23) and the weak ripples ahead
  of the crest (ours h ≈ 0.93). Same forcing (AMP 0.05), so the difference is in our run; our crest heights vary a lot
  (sd 0.12) and the t = 600 snapshot may be a weak wave. Next check: snapshot with crest height nearest the mean.

### Paper runs A + B + C and quick checks (10 Dec, late)

- **Jobs:** training **55203950** (`SWEEP=paperseeds`, array 0-11%2, GPU): A = no-OS lumped seeds 1–4
  (`mlp_lumped_s0.5_L0_seed{1..4}`, referee weak point 2); B = ΔC with OS seeds 2–4 (`mlp_s0.5_L10_seed{2..4}`; seed 1
  exists, broadband only; weak point 1); C = lumped OS on the 25-case split minus the three low-We cases
  (Re020_Ca0_002_θ90, Re040_Ca0_002_θ45/θ6.4), seeds 0–4 (`mlp_lumped_s0.5_L10_ext22_seed*`; weak point 5). Chain
  **55203951** (afterok): ROM tests for the 12 new runs (bala1s, throttle 10) and broadband `_sg2` for 13 closures × 7
  cases = 91 runs (bala1s-b, `runs_paperseeds.txt`). Code: `data.split(drop=...)`, `train.py --drop`.
- Analyse: `broadband_table.py --update <the 13 _sg2> --closure 'mlp_lumped_s0.5_L0_seed*_sg2' 'mlp_s0.5_L10_seed*_sg2'
  'mlp_lumped_s0.5_L10_*seed*_sg2'`; compare with lumped OS 15-case (0.121 ± 0.049) and ext25 (0.130 ± 0.015).
- **C6 snapshot check** (`denner_compare.py --pick mean`, crest height nearest the mean, t = 415): no better (h rms
  0.145, u_s 0.278; crest u_s 1.94 vs Exp 2.23, crest h 1.73 vs Denner DNS 1.74). The C6 u_s deficit is systematic,
  not an unlucky snapshot. Gas properties are physical air (ρ, μ ratios 1.1e-3, 2.8e-3). Open: gas-layer height
  (6.25 h_N) at higher Re, or wave development.
- **Cost (Fig. 13)**, `scripts/structured-closure/cost_table.py`, held-out cases t = 0–2000: DNS 21–78 h on 16 cores
  (336–1225 CPU h); Lavalle ROM 0.4 h, learned-closure ROM 3.6–4.3 h, both on 4 cores. DNS/ROM CPU ratio: Lavalle
  median 320 (220–780), learned median 30 (20–84). The MLP makes the ROM ~10× slower than Lavalle → ROM speed-up
  (float32 / batched MLP evaluation) worth doing before the paper.
- **Parameter space (Fig. 2)**, `scripts/structured-closure/param_space_fig.py`: Re–Ca per β, development 15 / extra
  10 (low-We three circled) / held-out 7 / excluded 3, long-wave Re_c = (5/6) cot β. Figure
  `codes/ml-models/structured_closure/figures/param_space.png`.

### Paper runs A + B + C: broadband results (11 Dec)

All finished, exit 0: training 55203950 (12), ROM tests 55205274 (60), broadband 55205286 (91 runs, no
crash_states.h5, all to t = 2000). DNS also finished: Liu & Gollub 1.5 Hz 54952599, 3 Hz 54952600, mesh L15 54953561.

h-PDF distance (Wasserstein / DNS std, t ≥ 1000), seed means over seeds 0–4:

| Model | Train cases | Mean ± sd | Per seed | Re120 β90 | Re200 β6 |
|---|---|---|---|---|---|
| Lavalle | – | 0.230 | – | 0.277 | 0.291 |
| lumped, OS | 15 | 0.121 ± 0.049 | 0.081 0.203 0.123 0.112 0.088 | 0.216 | 0.144 |
| A: lumped, no OS | 15 | 0.232 ± 0.059 | 0.164 0.322 0.253 0.211 0.212 | 0.363 | 0.079 |
| B: ΔC, OS | 15 | 0.170 ± 0.089 | 0.120 0.138 0.131 0.329 0.131 | 0.124 | 0.464 |
| lumped, OS | 25 | 0.130 ± 0.015 | 0.122 0.108 0.136 0.136 0.148 | 0.398 | 0.170 |
| C: lumped, OS | 22 | 0.104 ± 0.033 | 0.062 0.095 0.089 0.148 0.127 | 0.165 | 0.135 |

- **A (weak point 2, settled):** no-OS error ~2× (0.232 vs 0.121, ~3 standard errors); every no-OS seed worse than 4 of
  5 OS seeds; no-OS on average no better than Lavalle. Worst no-OS cases Re40 (0.33) and Re80 β90 (0.39, one seed
  0.77). The OS penalty matters in closed loop, not only for linear growth.
- **B (weak point 1):** ΔC matches lumped on 4 of 5 seeds (0.120–0.138), but seed 3 fails at Re40 (0.80) and Re200 (1.14,
  crest +9 %), and ΔC is poor at Re200 β6 in every seed (0.26–0.32 vs lumped 0.14). Lumped is the headline on
  robustness, not just the mean.
- **C (weak point 5):** dropping the three low-We cases removes the 25-case regression (Re120 β90 0.398 → 0.165); best mean
  so far (0.104 ± 0.033) and best single seed (ext22 seed 0, 0.062). The gain over 15 cases is within the seed
  spread: claim "at least as good, with more data".
- **Proposed final model:** lumped + OS + `_sg2` safeguard, 22-case split; ΔC and no-OS as ablations. Caveat: the split
  was chosen on held-out results (weak point 3); the validation-protocol selection (item D) is needed to defend it.

### Liu & Gollub (1994) validation: 1.5 / 3 / 4.5 / 7 Hz (11 Dec)

`scripts/validation/liu_gollub_compare.py` (last 200 time units of each run, snapshots every 10; λ from the spatial
autocorrelation, c = λ f* because crest tracking aliases at 7 Hz; one main crest / deepest trough per experimental
wavelength; profiles: best snapshot and x shift vs each digitised figure). Their figures at 120–170 cm lie beyond the
domain (102 cm): compared with our saturated waves at 75–100 cm. Figure
`BasC/DNS/validation/liu_gollub/comparison/liu_gollub_profiles.png`.

| f | crest ours / Exp | trough ours / Exp | λ ours / Exp [cm] | c/u_N ours / Exp (fig. 9) |
|---|---|---|---|---|
| 1.5 Hz | 1.48 / 1.48 | 0.72 / 0.80 | 19.1 / 19.8 | 3.02 / 3.12–3.27 |
| 3 Hz | 1.25 / 1.25 | 0.69 / 0.74 | 8.15 / 8.74 | 2.58 / 2.66–2.77 |
| 4.5 Hz | 1.17 / 1.14 | 0.71 / 0.60 | 5.16 / 5.34 | 2.45 / 2.46–2.52 |
| 7 Hz | 1.14 / 1.10 | 0.75 / 0.76 | not periodic / 3.17 | – / 2.45 |

- 1.5 and 3 Hz: saturated crests match to 0.005; front, ripple count and spacing match (fig. 3a profile rms 0.07, crest
  growing downstream 1.35 → 1.51 as in the experiment). Troughs 0.05–0.08 deeper (first capillary dip behind the
  front; likely smoothed by their imaging and the digitisation).
- 4.5 Hz: λ and c within 1–3 %, crests slightly high; extra subsidiary bumps between main crests.
- 7 Hz: experiment a regular near-sinusoidal train; ours irregular with coalescence (run stopped at t 1810; f near
  their single/multi-peak boundary f_s ≈ 6.5 Hz, sideband instability plausible). No λ or c.
- **Systematic: our waves are 3–7 % slow** (1.5, 3 Hz; λ low by the same amount at fixed f), as for Denner C3 (−6.6 %).
  Candidates: resolution, inlet, fluid properties (ν sets u_N). Next: the L13/L14/L15 mesh study (finished) for c vs level.

### Mesh study L13 / L14 / L15 (oracle case, t 650–750) and the inlet flux deficit (11 Dec)

`scripts/mesh_study/compare_levels.py` (column profiles, one per time unit; crests of Gaussian-smoothed h, σ 0.3 h_N;
celerity from matched crests; crest-aligned medians over |ξ| ≤ 40). Figure
`ClosureData/mesh_study/levels_13_14_15/crest_aligned_levels.png`. No jump at the t = 650 restart on any level.

| level | cells/h_N | inlet q | celerity | c / q_in^(2/3) | crest | trough | λ |
|---|---|---|---|---|---|---|---|
| L13 | 10.2 | 0.973 | 1.896 | 1.931 | 2.013 | 0.421 | 89.6 |
| L14 | 20.5 | 0.981 | 1.899 | 1.923 | 1.948 | 0.408 | 89.8 |
| L15 | 41.0 | 0.999 | 1.921 | 1.922 | 1.946 | 0.403 | 90.5 |

- Raw celerity does not converge (+0.1 %, then +1.2 %; L15 crest offset grows to 7.7 h_N downstream). Cause: the imposed
  semi-parabolic inlet does not carry q = 1 on the grid; the deficit depends on where y = h_N falls in the cell
  (fraction 0.24 / 0.48 / 0.96 at levels 13/14/15), not smoothly on resolution.
- Divided by the actual velocity scale q_in^(2/3) (Nusselt: q ~ h³, u ~ h²) the celerity converges monotonically
  (order 2.9); L14 within 0.06 % of the Richardson value. Crest height L14 vs L15 0.1 %, trough 0.005.
- Crest-aligned h, q, ∫u² dy differ L14 vs L15 by ~3 % (relative L2), ΔM-like deviation 8 %; wall shear least converged
  (15 %, peak ratio 1.17, under the capillary ripples), as in the earlier L14/L15 result (converged after smoothing).
- **Inlet flux deficit in every level-14 DNS:** q(x 2–10) = 0.983–0.987 in Denner C3/C6, Liu & Gollub 1.5 Hz,
  Re080_Ca0_010_θ90, Re020_Ca0_010_θ45. Effective Re ~1.5 % below nominal, velocity scale ~1 % low. Explains ~1 % of the
  3–7 % low wave speed in the validations; the rest is not resolution (L14 converged): fluid properties or inlet
  amplitude/shape remain.
- For the ROM comparison: if the broadband ROM uses q_in = 1 while the DNS carries ~0.983, there is a systematic offset of
  that size. Fix: quote Re from the actual DNS flux, or feed the ROM the measured inlet flux.

### Broadband ROM inlet flux vs DNS, and the `_qin` reruns (11 Dec) — exploratory, not yet decided for the paper

**Check.** The ROM inlet (`rom/lavalle-cpp/src/physics/boundary_conditions.cpp`) imposes h = 1, q = 1 + F(t) (same
Chang noise F as the DNS), so its time-mean flux is 1.000. The DNS feeds the same forcing through the level-14 grid inlet,
which carries ~2 % less (mesh study above). Held-out cases, t = 1000–2000 (x < 700 for domain means):

| case | DNS q inlet (x 2–10) | DNS q domain | ROM q inlet / domain | DNS h domain | Lavalle ROM h domain |
|---|---|---|---|---|---|
| Re20 β45 | 0.981 | 0.981 | 0.999 / 1.001 | 0.932 | 0.935 |
| Re40 β45 | 0.982 | 0.980 | 0.999 / 0.999 | 0.936 | 0.952 |
| Re80 β6.4 | 0.981 | 0.983 | 1.000 / 1.000 | 0.984 | 0.984 |
| Re80 β90 | 0.982 | 0.982 | 1.003 / 1.002 | 0.955 | 0.974 |
| Re120 β45 | 0.980 | 0.979 | 1.001 / 0.999 | 0.973 | 0.988 |
| Re120 β90 | 0.982 | 0.979 | 1.003 / 1.003 | 0.964 | 0.987 |
| Re200 β6.4 | 0.980 | 0.982 | 0.999 / 1.000 | 0.992 | 0.998 |

- The broadband ROM runs at a flux (effective Re) 1.7–2.1 % above its reference DNS. Flat film h ∝ q^(1/3): ~0.6–0.7 %
  higher mean h (~0.006), i.e. a pure shift of ~0.02–0.03 in the h-PDF distance (normalised by the DNS std 0.2–0.35),
  25–40 % of the best scores (0.06–0.10). The closures are not biased (trained on local states); only the closed-loop
  comparison is offset.

**Implementation (exploratory).** ROM input key `q_inlet_scale` (tag `QINLET`; inlet Nusselt state of that flux:
h = s^(1/3), q = s(1 + F)); default 1 runs the old path bit for bit (checked on a 20-time-unit run; main `thinfilm`
rebuilt). `broadband.py`: closure-name suffix `_qin` = same closure, `q_inlet_scale` = the case's measured DNS inlet
flux (time mean x 2–10, t ≥ 1000, cached in `rom/broadband/qin_scale.json`: 0.9796–0.9820).
- **Job 55255121** (bala1s-b, 77 runs, `runs_qin.txt`): `lavalle_qin`, `mlp_lumped_s0.5_L10_seed{0..4}_sg2_qin` (15-case),
  `mlp_lumped_s0.5_L10_ext22_seed{0..4}_sg2_qin` (22-case). Analyse with `broadband_table.py --update <_qin names>
  --closure lavalle lavalle_qin 'mlp_lumped_s0.5_L10_seed*_sg2' 'mlp_lumped_s0.5_L10_seed*_sg2_qin' ...` and compare
  each with its q = 1 counterpart.
- **Open decision (Krishna):** whether the paper uses the flux-matched ROM inlet, quotes Re from the actual DNS flux,
  or only states the 2 % offset. The headline numbers so far are all q = 1 (unmatched).

**`_qin` results (11 Dec).** Job 55255121 finished: 77/77 runs reached t = 2000, no crashes (wall time ~22 min for
Lavalle, up to ~4.5 h for the learned closures). h-PDF distance / DNS std, t ≥ 1000:

| closure | Re20 | Re40 | Re80b6 | Re80b90 | Re120b45 | Re120b90 | Re200b6 | mean (seeds 0–4) |
|---|---|---|---|---|---|---|---|---|
| Lavalle, q = 1 | 0.136 | 0.195 | 0.106 | 0.316 | 0.293 | 0.277 | 0.291 | 0.230 |
| Lavalle `_qin` | 0.131 | 0.186 | 0.094 | 0.305 | 0.281 | 0.264 | 0.281 | 0.220 |
| lumped OS 15-case, q = 1 | | | | | | | | 0.121 ± 0.049 |
| lumped OS 15-case `_qin` | | | | | | | | 0.120 ± 0.046 |
| lumped OS 22-case, q = 1 | | | | | | | | 0.104 ± 0.034 |
| lumped OS 22-case `_qin` | | | | | | | | 0.105 ± 0.031 |

- Lavalle: −0.010 on the mean, lower in every case (0.005–0.013); crest ratio 0.84 → 0.83.
- Learned closures: change in each seed's mean −0.007 to +0.009 (15-case: −0.001, −0.007, −0.004, +0.003, +0.001;
  22-case: +0.009, −0.006, +0.003, −0.003, +0.003). That is noise against the seed spread (±0.03–0.05). Seed-averaged
  change in each case: 15-case Re20 −0.009, Re80b90 −0.014, Re120b90 −0.018, Re200b6 +0.024, others ±0.004;
  22-case all within ±0.012. Seed ranking unchanged (22-case seed 0 still best: 0.062 → 0.071; 15-case seed 1
  Re120b90 still fails: 0.651 → 0.638).
- The predicted 0.02–0.03 shift does not appear for the learned closures (the mean-h offset is small next to their other
  errors). The flux is not what separates them from the DNS. The model ranking (22-case < 15-case < Lavalle) holds.
- Suggestion for the open decision: keep q = 1 as the headline numbers and give `_qin` as a robustness footnote or appendix
  line. Still Krishna's call.
- Per-closure CSVs: `rom/broadband/broadband_upd_*_qin.csv`.

### Periodic-box DNS: driver and smoke run (12 Dec)

- Decisions of 12 Dec (argument v2 §9): final model lumped + OS + `_sg2`, 22-case split; periodic set (~26 runs,
  v2 §5) approved; a priori ablation to be redone on the final target and architecture.
- `dns/periodic/filmflow_periodic.c` (+ Makefile, `run_periodic.sh`, README); summary
  `scripts/periodic/periodic_summary.py`. Local 0.05-time-unit check: mean h conserved to 3e-9, initial mean q
  1.000 after switching to cell-averaged initial velocity (centre sampling gave 0.984).
- OS temporal, Re120 Ca0.01 β45: k_max ≈ 0.30 (growth 0.0338, c 1.718); growth 0.0082 at k = 0.8, cut-off ≈ 0.93.
- **Smoke run: job 55491409** (qos bala1s, 4 cores, 12 h limit), Re120 Ca0.01 β45, K 0.3, 1 wave, AMP 0.01,
  T_END 400, box 20.94 × 6.98 (384 × 128, dx 0.0545), in
  `$THINFILM_DATA/BasC/DNS/periodic/Re120_Ca0_010_theta45_k0p300_n1/`. Check: linear growth and c vs OS
  (expected 0.0338, 1.718), saturated wave, cost per time unit → cost estimate for the ~26-run set.

## Paper-1 plan tasks A4, A5, D1, C2, C1 (12 Dec, code only, nothing submitted)

- **A4** `scripts/periodic/make_cases.py`: OS temporal scan (k_max, k_c, growth and c at K), box sizing, T_END, fluid
  per point; `--write` made 26 case dirs, `periodic_cases.csv` and `lists/{all,validation,test}.txt` (26/11/15) under
  `$THINFILM_DATA/BasC/DNS/periodic/`. Total cost ≈ 34 × the smoke case. Submit after the smoke run passes.
- **A5** ROM keys `periodic`, `init_amp`, `init_nwaves` (ng = 32 ghost cells, wrap). Flat film exact; mean h drift
  1e-15; Lavalle growth 0.02063 vs analytic 0.02068 (c 1.7161 vs 1.7147); final model growth 0.0331 vs OS 0.0338.
- **D1** ROM key `noise_seed` (default 1). Default path bit-identical.
- **C2** q_xx input in `FlatMLPClosure` and `export_mlp.py` (+ `clip_q_xx` in `safeguard.py`): C++ vs numpy 4–5e-14,
  vs torch 6–7e-9.
- **C1** `train.py --inputs {all,no_hxx,h_hx}` (mask folded into first-layer W at export), `--no_flat` (needs
  `--lam_lin 0`; exports `flat_subtract = 0`), targets `mx`, `tw` (single terms from cache_v2). `SWEEP=ablation22`:
  12 rows × 3 seeds, `--array=0-35%2 --time=02:00:00`. Smoke: masked inputs have no effect, flat film exact unless
  `--no_flat`, export = torch to 1e-8, `flatmlp_check` handles `flat_subtract`.
- Installed `rom/lavalle-cpp/thinfilm` (backup `thinfilm.pre_periodic_20261212`): final model `_sg2`, broadband Re120,
  2 time units, max |Δh| = 0 against the old binary.

### 12 Dec: periodic smoke passed; arrays submitted
- Smoke 55491409 (Re120 Ca0.01 β45 k0.30, nx384, 400 time units, 0.74 h, 4 cores): mass drift 3e-6, no NaN. Linear window t 15–52: growth 0.03267 vs OS 0.03376 (0.968), c 1.7099 vs 1.7179 (0.995). Passes (5% / 2%).
- `periodic_summary.py`: linear fit now uses the first contiguous stretch below `--lin_max` (default 0.25 peak-to-peak) after `--tmin` (default 15); the old mask picked up late nonlinear dips.
- Submitted: periodic DNS array 55497025 (26 cases, bala1s-b, logs in `$THINFILM_DATA/BasC/DNS/periodic/logs/`); ablation22 GPU array 55497026 (36 tasks, %2).

### 13 Dec: periodic DNS (55497025) and ablation22 (55497026) summaries
- Periodic: all 26 COMPLETED, no NaN, mass drift ≤ 3.3e-4. Table: `$THINFILM_DATA/BasC/DNS/periodic/periodic_os_table.txt`. DNS/OS wave speed 0.99–1.01 for 24/26 (Re40 Ca0.002 1.028, Re20 k0.285 n2 1.013). DNS/OS growth 0.92–0.975 for 20/26; low: Re20 k0.285 n2 0.772 (its n1 twin 0.972; Re120/Re200 n2 twins match n1), Re40 Ca0.002 0.807, Re200 β6.4 k0.149 0.881, Re20 k0.427 0.884, Re200 k0.745 0.910. Not yet diagnosed.
- Ablation a priori (held-out NRMSE mean over 3 seeds; lin-error ki median): final 2x64 all-inputs flat+OS 0.275 / 0.07; inputs h_hx 0.405 / 0.24, no_hxx 0.323 / 0.20, +qxx 0.282 / 0.04, both 0.231 / 0.03; arch 1x16 0.351 / 0.07, 2x32 0.286 / 0.06, 3x128 unstable (0.32, 1.59, 1.11); constraints none 0.406 / 0.47, flat only 0.308 / 0.37. Targets mx 0.098, tw 0.091, mxtw 0.159 are per-target NRMSE (not comparable to lumped S); mx/tw lin errors large since λ = 0.

### 13 Dec: DNS outliers diagnosed; 3x128 rerun; ablation broadband submitted
- Re40 Ca0.002 k0.140 (growth 0.807): fit artefact. Long initial transient (to t ~20) and a jump in modes 2-3 at t ~40 inside the default window (t 15-63). Clean window t 20-35: growth 0.948, c 1.004 of OS.
- Re20 k0.285 n2 (growth 0.772): (1) AR = 7 blocks, so the L/2 shift is not a grid/multigrid symmetry; odd modes are seeded at ~1e-7 within t < 1 and grow (rate 0.1-0.17, subharmonic instability of the forced wave), merging the two waves into one by t ~60. (2) The forced mode (m2) matches its n1 twin to t = 5, then grows ~30 % slower (t 5-20: 0.64-0.68 of OS) while m1, m3 are still ~1e-4, so (1) does not explain it. Grid differs from n1 (dx 0.049 vs 0.043, box height 6.30 vs 5.52). Unresolved; test: rerun with AR 8 (exactly 2x the n1 box). Odd AR alone is not the cause of low growth elsewhere (AR 3, 5 cases fine).
- 3x128 row rerun at lr 2e-3 (`LR=` override in SWEEP=ablation22, names `abl22_arch_3x128_lr2e-3_seed*`): job 55539028 (tasks 27-29, %2).
- Broadband a posteriori for the ablation rows in the plan (ΔC = tgt_mxtw, + q_xx, both, flat-exact only), `_sg2`, 3 seeds x 7 cases = 84 runs (`rom/broadband/runs_abl22.txt`): job 55539051 on bala1s-b. The plan's "105" assumed a fifth row; the plan's table lists four.

### 13 Dec: A7 periodic ROM runs submitted
- `scripts/periodic/rom_periodic.py make` writes `rom/periodic/<closure>/<case>/input.txt` (periodic = 1, L = 2π NWAVES/K, init_amp = AMP, t_end = T_END, t_save = T_PROF, dx ≈ 0.2, F0_noise 0) + closure via `broadband.closure_file`; `scripts/periodic/run_rom_periodic.sh` runs CHUNK runs per array task (1 core, bala1s-b).
- Smoke (Re120 k0.30): Lavalle growth 0.0199 (11 s), final model seed0 _sg2 0.0327 (141 s) vs DNS 0.0327, OS 0.0338.
- 468 runs = 18 closures (lavalle, final seeds 0-4 _sg2, abl22 tgt_mxtw/in_qxx/in_both/con_flat seeds 0-2 _sg2) × 26 cases, ~19 CPU h: job 55547865 (--array=0-51, CHUNK=9).

### 13 Dec: ablation broadband, Re20 n2 AR8, A8 periodic comparison
- Broadband `_sg2` (PDF distance, mean over 7 cases, then over seeds): Lavalle 0.230; final 0.104 (5 seeds, 0.062-0.148; seeds 0-2 0.082); ΔC (tgt_mxtw) 0.124; + q_xx 0.161; both 0.152; flat-exact only (λ 0) 0.174 (0.106-0.245). No crashes (84/84). Noise floor (D) not yet measured.
- Re20 k0.285 n2 AR 8 (55542712): growth 0.972, c 1.001 of OS; forced mode identical to the n1 run (t 5-20: 0.0537 vs 0.0536; AR 7: 0.0371). Odd modes still seeded ~1e-6 but grow slowly (m1 8.6e-5 at t 40 vs 3.6e-2 with AR 7). The AR 7 run is defective; A8 uses the AR 8 run (DNS_ALIAS).
- A8 `scripts/periodic/periodic_compare.py` (CSV `rom/periodic/compare.csv`, DNS cache `rom/periodic/dns_cache/`). Mean |rel. error| val/test: growth Lavalle 0.37/0.38, final 0.11/0.16, ΔC 0.13/0.17, q_xx 0.10/0.20, both 0.07/0.14, λ0 0.32/0.44; crest height Lavalle 0.17/0.13, final 0.05/0.04; crest-aligned profile e_h Lavalle 0.19/0.17, final 0.11/0.10. Final model over-predicts growth near cut-off (k/kc 0.75: Re120 k0.701 0.024 vs DNS 0.014, Re200 k0.745 0.015 vs 0.008); Lavalle there is near neutral/stable and stays flat. Re250 (outside training Re) seed spread ±0.012. ROM n2 runs do not coarsen (no odd-mode seed; F0 0) while the Re20 n2 DNS does, so its saturated metrics compare different states. Figure `docs/figures/periodic/a8_profiles.png`.

## 14 Dec 2026: broadband noise floor (P5, D2–D3)

- Job 55634086: Lavalle and final seed 0 (`_sg2`) with inlet `noise_seed` 2–5 (`broadband.py` suffix `_ns<k>`), all 7 held-out cases. 56/56 exit 0, at most ~4 h each.
- `ml/structured_closure/noise_floor.py` reads `rom/broadband/broadband_noise_floor.csv` (5 realisations: seed 1 plus 2–5).
- Case-mean PDF distance over the noise realisations: Lavalle 0.231 ± 0.005 (0.226–0.240); final s0 0.068 ± 0.006 (0.062–0.077). Paired gap 0.163 ± 0.010.
- Per-case sd: pdf_dist ≈ 0.009, crest ratio ≤ 0.025, wavelength ratio 0.02–0.06 (Lavalle Re120 Ca0.02 β90: 0.15).
- The inlet-noise floor (sd ≈ 0.006) is about 6× smaller than the training-seed spread of the final model (5 seeds 0.062–0.148, sd 0.034). Ablation gaps (final 0.104 vs ΔC 0.124, both 0.152, q_xx 0.161, λ0 0.174) are therefore limited by the training-seed spread, not by inlet noise.

## 14 Dec 2026: two-wave (n2) periodic ROM runs with a seeded merging mode

- In the n2 DNS boxes grid noise seeds mode 1 (box mode) at ~1e-6 by t = 1, 1–3e-5 over t 5–20; the unseeded ROM had it at ~1e-11 and could not merge. New ROM key `init_sub_amp` (+ A cos(2πx/L); default 0, final state byte-identical to the old binary; old binary kept as `rom/lavalle-cpp/thinfilm.pre_subseed_20261214`). `rom_periodic.py` seeds NWAVES > 1 at 1e-5 (`--sub_amp`). Re20 n2 check: mode 1 3.8e-5 at t = 20 vs DNS 3.0e-5. Commit b750cff.
- 54 runs (3 n2 cases × 18 closures) redone in place: job 55667663, all exit 0. Unseeded comparison kept as `rom/periodic/compare_nosub.csv`; `compare.csv` is now seeded.
- Merging (mode 1 ≈ 0.3–0.5): Re20 DNS t ≈ 400–500, Lavalle ≈ 500, final 400–550 (matches). Re120 DNS never (mode 1 saturates ~0.04), Lavalle ≈ 300–400, final ≈ 200–300. Re200 DNS ≈ 700, Lavalle not by 700 (0.08), final ≈ 300.
- Final model saturated wave unseeded → seeded: Re20 h_max 1.32 → 1.66 (DNS 1.74), e_h 0.29 → 0.06; Re120 h_max 1.37 → 1.63 (DNS 1.42), e_h 0.05 → 0.38; Re200 e_h 0.12 → 0.16. Test-subset means for the final model: h_max error 0.042 → 0.036, e_h 0.096 → 0.106; growth unchanged.
- New limitation for the paper: at higher Re the final model's merging (subharmonic) mode grows far too fast. Explainer `2026-12-14-periodic-runs-and-noise-floor-explainer.md` §6 updated.

## 14 Dec 2026: full-band OS penalty, now the final model (under review)

Details: `docs/explainers/2026-12-14-full-band-os-constraint-explainer.md`.

- **OS targets.** `os_dispersion.py --band full --nw 30 --out os_dispersion_full.json`: ω 0.05–0.95 ω_c, 85 cases, 0 errors (bala1s job 55681295, 59 s). The old forced band reached only 0.45–0.57 ω_c.
- **Training** (`train.py --os_file`, `run_sweep.sh SWEEP=osfull`):
  - `mlp_lumped_s0.5_L10_ext22_osfull_seed0–4` (jobs 55681477 and 55705521).
  - Held-out NRMSE 0.276 ± 0.007, against 0.277 ± 0.005 for the old band.
- **Ablation retrained with the full band** (`OSF=full`, jobs 55705522 and 55705523).
  - A priori NRMSE, old → full band: final 0.275 → 0.278; ΔC 0.159 → 0.162; h, h_x 0.405 → 0.417; no h_xx 0.323 → 0.319; + q_xx 0.283 → 0.282; both 0.231 → 0.233; 1×16 0.351 → 0.341; 2×32 0.286 → 0.281; 3×128 (lr 2e-3) 0.274 → 0.276.
- **Periodic**, all runs exit 0 (jobs 55682036, 55706933 and 55721504). Growth error (val / test, 5 seeds):
  - full band 0.074 ± 0.024 / 0.073 ± 0.029; old band 0.114 ± 0.036 / 0.163 ± 0.040;
  - e_h 0.085 / 0.087 (old 0.106 / 0.106);
  - near cut-off (k/k_c 0.75): Re120 0.0125 against DNS 0.0137 (old 0.0240); Re200 β6.4 0.0068 against 0.0078 (old 0.0151);
  - full-band ablation rows: + q_xx 0.083 / 0.103; both 0.064 / 0.159 (e_h val 0.132). ΔC not run.
- **Comb and oracle** (jobs 55682038 and 55706935).
  - Comb median / max at Re120: 0.11–0.12 / 0.23–0.25 (old 0.06–0.07 / 0.33–0.38); at Re200: 0.15–0.16 / 0.22–0.31 (old 0.08–0.09 / 0.31).
  - Oracle h_rel at t = 5 / 20 / 100: 0.104 / 0.441 / 0.684 (seeds 0–3; old 0.104 / 0.431 / 0.662).
  - The seed 4 oracle crashes at elapsed 13.1: q non-finite after the crest overshoots to 3.1. The oracle runs without `_sg2`.
- **Broadband** `_sg2`, all 35 + 63 runs exit 0 (jobs 55682037, 55706934, 55721125 and 55721503).
  - Final: 0.115, 0.098, 0.076, 0.178, 0.173, so 0.128 ± 0.046 (old 0.104 ± 0.034; paired +0.024 ± 0.028).
  - Seeds 3–4 fail at Re120 β90 (0.711 and 0.536). Without that case the two bands are equal (0.093 against 0.094).
  - Ablation rows, full band (3 seeds): ΔC 0.126 ± 0.029; + q_xx 0.151 ± 0.053; both 0.156 ± 0.038. The final model's seeds 0–2 score 0.096 ± 0.020.
- **Merging** is not fixed: Re120 still merges at t ≈ 200–300 (the DNS never merges), and Re200 at ≈ 400 (DNS ≈ 700).
- **Decision.** The full band is the final model (14 Dec). After the broadband result it is flagged for review: keep it, revert to the old band, or try a middle-ground weighting. Argument v3, `01-plan.md` D1 and both explainers have been updated.
- **Tooling.** `broadband_table.py --update` takes exact closure names; a glob writes an empty `broadband_upd_*seed*_sg2.csv`, which has been deleted.

## 14 Dec 2026 (evening): decisions, Re120 β90 diagnosis, oracle phase/shape and Level 15, ROM speed-up

- **Decisions:**
  - full band kept as the final model;
  - single model = best seed on periodic validation (seed 0), with the 5-seed mean ± sd;
  - merging is a limitation;
  - speed-up attempted;
  - Denner C6 as is or omitted; ΔP_x: one sentence; DNS validation kept brief.
- **Inlet-noise cutoff:** every DNS `params.in` and ROM `input.txt` uses 28 Hz. The dimensionless cutoffs agree (Re120 β90: 0.0356).
- **Re120 β90 diagnosis** (full-band explainer §6a; `scripts/structured-closure/bb_case_profile.py`, `sg_activity.py`):
  - seed 3 overgrows (mean crest 2.41 against 1.57 in the DNS);
  - seed 4 forms thick, low-flux humps, with q below the training envelope in 62–71 % of cells with h > 1.2;
  - in seed 4 the `_sg2` fade is active in 24 % of cell-time, against 0.1–0.2 % for seeds 0–2.
- **Oracle phase/shape** (`oracle_phase.py`, new per-wavelength alignment; explainer §6b): the aligned shape error at t = 100 is 0.27–0.40 for the learned models, 0.38 for the exact DNS corrections and 0.54 for Lavalle.
- **Level 14 against Level 15** (t = 550–650): pointwise 0.85–0.92, aligned 0.19–0.24. The Level 15 run has no data after t = 650, so it cannot serve as an oracle reference.
- **ROM speed-up (`fast_mlp = 1`, FASTMLP)** in `rom/lavalle-cpp/src/ml/ml_closure.cpp` and `structured_closure.cpp`:
  - The network is evaluated for 16 cells at a time in single precision, using GCC vector types. `tanh` is a rational approximation (max error 3.4e-7). The code is compiled for AVX2/FMA with a runtime check and a generic fallback, under `no-trapping-math` in that block only.
  - The flat-film table is built with the same code, so the uniform film stays exact.
  - With the key off, the default path is unchanged.
  - Built as `rom/lavalle-cpp/thinfilm_fast`. The installed `thinfilm` is untouched; backup `thinfilm.pre_fastmlp_20261214`.
  - **Profile before:** `MLP::eval` plus libm `tanh` took more than 80 % of the run time. The learned ROM was 10× the cost of Lavalle (3.46e-2 against 3.44e-3 s/step on 4 threads).
  - **Checks** (Re120 β45 broadband, 2 time units, 2 threads):
    - default path bit-identical to the installed binary (max diff 0);
    - `fast_mlp` against double: max |Δh| 3.4e-8 and |Δq| 1.6e-7, against a disturbance of 0.012;
    - uniform film exact (max |h − 1| = 0 at t = 100).
  - **Timing** on the same test: double 24.0 s, fast 3.7–3.9 s (6.5×), Lavalle 1.33 s. The learned ROM drops from about 18× to 2.9× the cost of Lavalle on this test.
  - **Oracle, seed 0, full 100 units:** fast against the existing double run. Relative rms Δh is 4.9e-7 at t = 5, 2.3e-6 at t = 20 and 2.4e-5 at t = 100 (max |Δh| 7.3e-5), against model errors of 0.1–0.8. Run time 192 s against 1761 s for the original oracle job. The hardware differs (homebase, 2 threads), so this is indicative only.
  - **Broadband, seed 0, `fast_mlp`** (job 55776174, 7/7 exit 0, 46–50 min each; closure `mlp_lumped_s0.5_L10_ext22_osfull_seed0_sg2_fast`): per case 0.041 / 0.085 / 0.156 / 0.051 / 0.172 / 0.165 / 0.139, case mean 0.115, crest ratio 0.98. Identical to double precision within 0.001 per case (noise floor 0.009): passed.
  - **Production cost** (`cost_table.py`, 4 cores): fast 0.76–0.83 h per case, double 3.76–4.26 h, Lavalle 0.36–0.39 h. Median DNS/ROM CPU ratio 150 (fast), 31 (double), 322 (Lavalle). About 0.007 s/step.
  - **Installed (14 Dec, late):** `thinfilm_fast` copied to `rom/lavalle-cpp/thinfilm` (backup `thinfilm.pre_fastmlp_20261214`). `export_mlp.py` now writes `fast_mlp = 1`, so `safeguard.py config` and all run makers produce fast configs; regenerated `_sg2` config for seed 0 matches the job's. Existing run dirs keep their old (double) closure files. Docs: speed-up explainer §1/§7–9, argument v3 (§9 item 4, limitation 6, figure 16), plan E5/F.

## 14 Dec 2026 (late): cost figure, argument v4, merging analysis

- **Cost figure** `scripts/structured-closure/cost_fig.py` → `structured_closure/figures/cost.png`: CPU hours per broadband case (DNS 336–1225, Lavalle 1.4–1.6, learned double 15–17, `fast_mlp` 3.1–3.3) and PDF distance vs cost.
- **Argument v4 (final)** `docs/paper-writing/00-argument_v4.md`: full-band final model, seed 0 by the validation rule, oracle as shape plus phase, Re120 β90 and safeguard activity in the limitations. Seed 0 periodic (val / test): growth 0.044 / 0.039, crest 0.049 / 0.023, trough 0.10 / 0.07, e_h 0.087 / 0.075 (`compare.csv`).
- **Merging analysis** (`scripts/periodic/merging.py`; `rom/periodic/merging.csv`; figure `figures/merging.png`). Box mode A₁ (k/2) in the three n2 boxes; growth rate in the linear stage (A₂ < 0.1) against OS at k/2, and on the saturated forced wave (A₂ ≥ 0.8 of peak, until A₁ = 0.02); merge time = first A₁ ≥ 0.3.
  - Linear stage roughly right: DNS 0.96–1.12 of OS; final 0.80–1.06 (median over seeds); old band 0.64–1.04; Lavalle 0.68–1.09.
  - Saturated stage: DNS 0.020 / 0.013 / 0.013 (Re20 / Re120 / Re200 β6.4; 0.37 / 0.40 / 0.65 of OS). Final 0.013–0.023 / 0.034–0.043 / 0.022–0.026 (1.05–1.3 × OS at Re 120–200). Old band 0.013–0.016 / 0.034–0.055 / 0.024–0.037. Flat-exact only (no OS) 0.017–0.070 / 0.035–0.045 / 0.027–0.059. Lavalle 0.014 / 0.039 / 0.014 (Re200: its forced wave saturates low, A₂ 0.23 vs 0.37).
  - Robust to the window (thresholds 0.7–0.9, A₁ end 0.01–0.05): DNS 0.012–0.015 (Re120), 0.011–0.014 (Re200); final ≥ 0.027, ≥ 0.019.
  - Merge times: Re20 DNS 406, final 423–531; Re120 DNS none to 600 (A₁ 0.03–0.06), final 221–248, Lavalle 358; Re200 DNS not by 700 (A₁ 0.26), final 398–512, Lavalle none.
  - Reading: the learned ROM's box mode keeps growing on the saturated wave at about its flat-film rate, while the DNS saturated wave slows it to 0.4–0.65 of that. OS (flat film) cannot constrain this; the old band and λ0 behave the same. Limitation 2 and §5 of argument v4 updated; "Re200 DNS ≈ 700" corrected to "not by 700".

### Dense restarts with the final model (15 Dec)

- Paper decision (05-results.md Q2): dense restarts are reported for the final model in §5.2.4.
- `dense_aposteriori.py make --closure mlp_lumped_s0.5_L10_ext22_osfull_seed{0..4}_sg2` → 15 run dirs (3 cases: Re20 Ca0.01 β45 and Re120 Ca0.01 β45 held-out, Re40 Ca0.002 β45), `rom/dense/runs.txt`. `fast_mlp` set to 0 in every `closure.txt` (paper results in double precision). Lavalle dense runs from earlier reused.
- Job **55791994** (array 0–14, qos bala1s, hpg-dev, 2 CPUs, 30 min).
- Analyse: `python ml/structured_closure/dense_aposteriori.py analyse --closure lavalle mlp_lumped_s0.5_L10_ext22_osfull_seed{0..4}_sg2 --csv <out>`; aligned (per-wavelength) error still to add, as `oracle_phase.py` does for the oracle.
- **Result (15 Dec):** all 15 runs exit 0. h error rms(h_ROM − h_DNS)/std(h_DNS), 20 < x < 760 (`dense_final_osfull.csv`):

  | case | closure | t = 1 | t = 2 | t = 5 | t = 10 |
  |---|---|---|---|---|---|
  | Re20 Ca0.01 β45 (held-out) | Lavalle | 0.060 | 0.117 | 0.224 | 0.280 |
  | | final seed 0 (seeds 0–4) | 0.012 (0.010–0.016) | 0.024 (0.021–0.037) | 0.050 (0.050–0.090) | 0.107 (0.107–0.169) |
  | Re120 Ca0.01 β45 (held-out) | Lavalle | 0.096 | 0.207 | 0.450 | 0.589 |
  | | final seed 0 (seeds 0–4) | 0.030 (0.029–0.031) | 0.051 (0.050–0.056) | 0.098 (0.092–0.110) | 0.163 (0.163–0.218) |
  | Re40 Ca0.002 β45 (low-We, not in training) | Lavalle | 0.034 | 0.096 | 0.250 | 0.390 |
  | | final seed 0 (seeds 0–4) | 0.007 (0.005–0.007) | 0.013 (0.009–0.013) | 0.031 (0.025–0.033) | 0.061 (0.047–0.077) |

  Final model 3–6× below Lavalle at t = 10 on every case and seed, and below the earlier best (lumped σ 0.5, 7 Dec: Re20 0.114, Re120 0.238 at t = 10). Errors stay ≤ 0.22 over 10 time units, so phase drift is small here; the aligned error is optional.

## Ensemble average of S on the broadband cases (15 Dec)

ROM: `ensemble = cfg1 ... cfgN` config builds N FlatMLPClosure members, each scaled by 1/N (each keeps its own `_sg2` weight). Default path bit-identical (old vs new binary on a dense restart, t = 0.5: identical final_state; 1-member ensemble identical; 2 identical members differ by 2e-15). Old binary kept as `thinfilm.pre_ensemble_20261215`. broadband.py: closure name `<run>_ens<N>[_sg2]` writes ensemble.txt over seeds 0..N-1. Runs: `mlp_lumped_s0.5_L10_ext22_osfull_ens5_sg2`, 7 cases, fast_mlp = 1 (single precision; per-case PDF distance within 0.001 of double for seed 0), job 55792727 (bala1s-b, 16 CPUs, 3 h 40 min before the 05:00 15 Dec maintenance; 5-member smoke test 20 time units in 150 s on 4 threads, so ~4.2 h at 4). Question: does it remove the Re120 β90 seed failures (limitation 3)?

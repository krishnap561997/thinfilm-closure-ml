# Paper 1: plan to a complete draft

_12 Dec 2026. Follows `00-argument_v2.md` (story, structure, decisions of 12 Dec). This file lists every run, analysis and writing task still needed, with the decisions taken, the order, the compute and the stopping rules. Status lines are updated as work lands; detailed results go to `docs/plans/structured-closure-progress.md` and `docs/results/`._

## 0. Fixed decisions

| # | Decision | Source |
|---|---|---|
| D1 | Final model: flat-film-exact MLP (64 × 2, tanh), lumped target, inputs (h, q, h_x, q_x, h_xx; Re, Ca, β) at σ 0.5, OS penalty λ_lin = 10 **over the full band (ω 0.05–0.95 ω_c, 30 points; `os_dispersion_full.json`)**, `_sg2` safeguard, 22-case training split, seeds 0–4 (`mlp_lumped_s0.5_L10_ext22_osfull_seed*`). Report the seed mean ± sd. **Single model (decided 14 Dec evening): the best seed on the periodic validation subset, which is seed 0** (validation growth 0.044, test 0.039, broadband 0.115), reported with the 5-seed mean ± sd alongside. This replaces "seed 0 is not singled out". The old final (forced band ω ≤ 2 ω_max, `mlp_lumped_s0.5_L10_ext22_seed*`) is the "old band" ablation row. **Review closed (14 Dec, evening): full band kept; ROM inlet-noise cutoff 28 Hz as in the DNS.** Review was flagged at 20:00: broadband is 0.128 ± 0.046, against 0.104 ± 0.034 for the old band (paired +0.024 ± 0.028, all from Re120 β90 in seeds 3–4); periodic growth is 0.074 / 0.073, against 0.114 / 0.163. See `docs/explainers/2026-12-14-full-band-os-constraint-explainer.md` §9 | Krishna, 12 Dec; band changed 14 Dec |
| D2 | Periodic DNS set (~26 runs) and its validation/test split, as in v2 §5 | Krishna, 12 Dec |
| D3 | Extra inputs (neighbourhood, q_xx) are kept only if they improve a posteriori results. Neighbourhood: tested, not adopted. q_xx: tested in the ablation (C below) | Krishna, 12 Dec |
| D4 | The a priori ablation is redone on the final target, split and architecture | Krishna, 12 Dec |
| D5 | Flux-matched inlet: no fix. Headline numbers at q = 1; one sentence on the inlet flux deficit in the DNS methods | Krishna, 12 Dec |
| D6 | Paper structure as in v2 §4 (JFM; introduction and appendices A–B kept) | v2 |

Decisions taken in this plan (defaults; Krishna can override any of them):

| # | Decision | Reason |
|---|---|---|
| P1 | All ablation rows, including those already run on the 15-case split (no OS, ΔC, neighbourhood), are retrained on the 22-case split with 3 seeds. | One consistent table; existing 15-case results stay as supporting evidence |
| P2 | A posteriori ablation uses **3 seeds** (not 5), on: oracle, combs, periodic validation set, broadband. Only the final model gets 5 seeds everywhere. | Halves the broadband CPU cost; the seed spread is already characterised on 5 seeds |
| P3 | The "no constraint" row (plain MLP, no flat-film subtraction, no OS) is run **a priori only**, plus the oracle and combs. It is not run on broadband. | Its failures (spurious equilibria, wrong linear growth) are linear and short-time; broadband adds cost, not information |
| P4 | q_xx is ported to the ROM (same zero-sum Gaussian derivative as h_xx) and tested as base + q_xx, with 3 seeds. Kept only if the a posteriori mean improves by more than the seed standard error and no case gets worse by more than 2×. | Stopping rule for D3 |
| P5 | Broadband noise floor: Lavalle and final-model seed 0 with inlet-noise seeds 2–5 (4 extra realisations) on all 7 held-out cases. | Turns "0.10 vs 0.12" into a statement with an error bar |
| P6 | The model-selection protocol is stated in the paper as: choices made on the validation set (periodic validation subset, oracle, dense restarts); broadband held-out and periodic test subset reported once. The final model (D1) is checked against the validation set. If the validation set prefers another configuration, the paper reports both, and the final model stays D1 unless the difference exceeds the seed spread. | Fixes the selection-on-test weakness without restarting the project |
| P7 | ROM speed-up: one time-boxed attempt (batched float32 MLP evaluation in `FlatMLPClosure`, about one working day). If it gives < 2×, the cost is stated as a limitation. | Cost is a figure in the paper, not a goal |
| P8 | Denner C6: no new DNS. Reported as is, with the crest u_s deficit and the ripples discussed. | C3 and Liu & Gollub already validate; C6 gets a paragraph |
| P9 | DNS wave-speed offset (3–7% slow): reported, with the ~1% inlet-flux part. No further runs. | Not resolution (mesh study); further causes are outside this paper |
| P10 | Re ≤ 200 justification: literature only (2D assumption, onset of 3D/turbulent structures, long-wave backbone), with every citation verified before it enters `ref.bib`. | Referee question; no runs needed |
| P11 | ΔP_x in-situ extraction fix: not done. ΔP_x appears only as part of the lumped target and in the oracle. | Not needed for the story |
| P12 | Window/burst targets: one sentence in the appendix with the single-Δ caveat. Moving-window training not run. | Gate failed (12 Dec §3.5) |

## 1. Workstreams

### A. Periodic-box validation (critical path)

| Task | What | Compute | Status |
|---|---|---|---|
| A1 | Periodic Basilisk driver `dns/periodic/filmflow_periodic.c`, summary `scripts/periodic/periodic_summary.py` | — | **done** (12 Dec) |
| A2 | Smoke run, Re120 Ca0.01 β45, k 0.3, t 0–400 | 4 cores, qos bala1s | **job 55491409** |
| A3 | Read A2: growth and c vs OS temporal (0.0338, 1.718), saturated wave, s per time unit. Pass if growth within 5% and c within 2% of OS; then fix T_END for the set (saturation + 100) | — | after A2 |
| A4 | OS temporal scan for every point of the set: k_max, k_c, growth at the chosen k; choose K and NWAVES; table of box sizes and cost (`scripts/periodic/make_cases.py`) | login node, minutes | **done** (12 Dec): 26 case dirs + `lists/{all,validation,test}.txt` (26/11/15) under `$THINFILM_DATA/BasC/DNS/periodic/`; cost ≈ 34 × the A2 case |
| A5 | Periodic boundaries in `lavalle-cpp` (`periodic = 1` input key; ghost cells wrap; default path bit-identical), same initial state. Tests: flat film exact; linear growth equals the model's temporal dispersion (Lavalle, and the final model's linearisation) | CPU, minutes | **done** (12 Dec): keys `periodic`, `init_amp`, `init_nwaves`; flat film exact; Lavalle growth 0.02063 vs analytic 0.02068, c 1.7161 vs 1.7147; final model growth 0.0331 vs OS 0.0338 |
| A6 | Submit the DNS set as one array on **bala1s-b** (no CPU limit there), 4–8 cores each | ~26 × (from A3) | **submitted** 12 Dec, job 55497025 (smoke passed: growth 0.968, c 0.995 of OS) |
| A7 | ROM runs on every periodic point: Lavalle, final model seeds 0–4, ablation models (3 seeds) | ROM, cheap (one λ) | after A5–A6 |
| A8 | Comparison script: growth vs OS, c, h_max, h_min, crest-aligned profiles of h and q, a priori S along the wave; validation/test tables; Fig. 10 | — | after A7 |

Periodic points (v2 §5, D2): P1 wavenumber sweeps k/k_c ≈ 0.15, 0.3, 0.5, 0.75 at Re20 Ca0.01 β45, Re120 Ca0.01 β45, Re200 Ca0.01 β6.4; P2 k_max at Re40 Ca0.04 β45, Re80 Ca0.005 β6.4, Re80 Ca0.01 β90, Re120 Ca0.02 β90, Re80 β45 at Ca 0.005, 0.02, 0.04; P3 β 20° at Denner C3, C6; P4 Re250 Ca0.01 β45, Re40 Ca0.002 β45; P5 two-wavelength boxes at k/k_c ≈ 0.5 for the three P1 points. Validation: P1 at Re 120 and P2. Test: the rest. Fluid properties: the oracle defaults, except P3 (Denner fluid C) and any point matched to an existing DNS case with non-default properties.

### B. Final model and selection protocol

| Task | What | Status |
|---|---|---|
| B1 | Final model D1 exists (ext22 seeds 0–4, broadband 0.104 ± 0.034). Run its oracle, combs and dense restarts with 5 seeds if any are missing | check existing runs. Full-band D1 (14 Dec): oracle, comb, periodic and broadband done for seeds 0–4 (oracle seed 4 crashed, no `_sg2`); dense restarts not yet run |
| B2 | Validation table: final model vs ablation rows on the validation set (periodic validation subset, oracle, dense). Apply P6 | after A7, C |
| B3 | Freeze: write the final configuration (training command, export, safeguard keys, git commit) into `docs/paper-writing/final-model.md` | after B2 |

### C. Ablation, redone on the final split (D4, P1–P4)

Rows (3 seeds each, 22-case split, same training budget; a priori metrics: held-out NRMSE per case, OS loss, held-out k_i error):

| Group | Rows | A posteriori |
|---|---|---|
| Target | ΔM_x and ΔT_w separately (two outputs, summed in the ROM); ΔC = ΔM_x + ΔT_w; lumped (final) | ΔC and lumped: oracle, combs, periodic validation, broadband |
| Inputs | (h, h_x); (h, q, h_x, q_x); + h_xx (final); + q_xx; + neighbourhood ("both") | + q_xx (after the ROM port, P4) and "both" (exists on 15 cases; rerun on 22) |
| Architecture | 1 × 16; 2 × 32; 2 × 64 (final); 3 × 128 | a priori only |
| Constraints | none (plain MLP); flat-exact only (λ_lin 0); flat-exact + OS (final) | none: oracle and combs (P3); λ_lin 0: full set |

About 14 distinct rows × 3 seeds ≈ 42 trainings of 1–4 min each: one GPU array, throttled `%2`. Broadband a posteriori for 5 non-final rows × 3 seeds × 7 cases = 105 ROM runs (~4 h each on 4 cores) on bala1s-b.

| Task | What | Status |
|---|---|---|
| C1 | `SWEEP=ablation22` in `run_sweep.sh` covering every row; check that the separate-target and plain-MLP rows train with the current `train.py` (add flags if not) | **defined** (12 Dec), not submitted: 12 new rows × 3 seeds = 36 tasks, `--array=0-35%2 --time=02:00:00`; final-model row reuses ext22 seeds 0–2. New flags `--inputs {h_hx,no_hxx}`, `--no_flat`, targets `mx`, `tw`; ROM key `flat_subtract = 0`. ΔM_x and ΔT_w are separate single-output models, so a priori only (the ROM takes one closure) |
| C2 | q_xx in the ROM: `export_mlp.py` and `FlatMLPClosure` (input name `q_xx`, zero-sum Gaussian, safeguard clip range), C++ vs numpy replica check as for "both" | **done** (12 Dec): C++ vs numpy 4–5e-14, vs torch 6–7e-9 |
| C3 | Training array, then a priori table (`summarize_runs.py`) | GPU |
| C4 | A posteriori chain: ROM tests (oracle, combs, uniform film), periodic validation subset, broadband `_sg2` | CPU |
| C5 | Ablation table and Fig. 9 (a priori) and Fig. 13 (a posteriori, with the noise floor) | |

### D. Broadband noise floor (P5)

| Task | What | Status |
|---|---|---|
| D1 | ROM input key `noise_seed` (default 1, so existing runs are bit-identical; `ChangNoise` already takes a seed, `src/main.cpp` line 74 passes 1) | **done** (12 Dec): default bit-identical; `noise_seed = 2` changes the inlet |
| D2 | `broadband.py` suffix `_ns<k>`; 2 closures × 4 seeds × 7 cases = 56 runs, bala1s-b | |
| D3 | Noise floor per case and metric (sd of the PDF distance, crest ratio, wavelength over realisations); added to the broadband table | |

### E. Metrics and analysis (no new runs)

| Task | What |
|---|---|
| E1 | Phase/shape split of the oracle and dense-restart errors: optimal shift from cross-correlation (phase), error after the shift (shape); for Lavalle, final model, ablation rows |
| E2 | Broadband metrics beyond the h PDF: wave speed (crest tracking on the saved snapshots where the output interval allows, otherwise spectral), along-x spectrum; one table, no single-number ranking |
| E3 | Crest-conditioned error of S on fronts and ripples (Fig. 14), from the 11 Dec correlation outputs |
| E4 | Failure-mode figure (Fig. 7): spurious equilibria and linear growth of the unconstrained model, crash sequence (drainage) without the safeguard |
| E5 | Cost table refresh for the final model (and after P7 if done). **Done** (14 Dec): `cost_table.py lavalle <final> <final>_fast`; median DNS/ROM CPU ratio 322 / 31 / 150 |

### F. ROM speed-up (P7)

One attempt: batch the MLP over cells in float32 (or reuse the N0 table approach for the full network on a coarse lattice if batching gives < 2×). Check bit-level agreement against the current binary on the oracle (max |Δh| < 1e-6 over 400 steps). Stop after one working day of effort.

**Done (14 Dec).** `fast_mlp` (float32 blocks of 16 cells, vector types, rational tanh, AVX2 dispatch): about 5× in production, learned ROM about 2× Lavalle. Broadband seed 0 unchanged (0.115). Installed as the default binary; `export_mlp.py` writes `fast_mlp = 1`. Details: `docs/explainers/2026-12-14-rom-speedup-explainer.md`.

### G. Literature and DNS write-up items

| Task | What |
|---|---|
| G1 | Re ≤ 200 justification (P10): candidate sources on 3D instabilities of falling-film solitary waves and the turbulence onset; verify each against Crossref/OpenAlex before use |
| G2 | Mohammadi et al. (2026) into `ref.bib`; resolve the Nakamura 2020/2022 question (literature notes) |
| G3 | DNS validation text: Liu & Gollub (1.5–7 Hz), Denner C3/C6 with Dhopeshwar's curve, mesh study with the flux-normalised celerity; wave-speed offset (P9); C6 (P8) |

### H. Writing

| Task | What | When |
|---|---|---|
| H1 | Section plans in `docs/paper-writing/`: `02-formulation.md`, `03-dns.md`, `04-closure-structure.md`, `05-model.md`, `06-apriori.md`, `07-aposteriori.md`, `08-discussion.md`. Each lists paragraphs, the claim of each, its numbers with source file, and its figure | as soon as the corresponding results are final; 03, 04 and 05 can start now |
| H2 | Figures (v2 §7) from scripts under `scripts/figures/paper1/`, one script per figure, data paths at the top | with H1 |
| H3 | Draft `main_v2.tex` section by section with the `thinfilm-paper-section` skill (path updated to `papers/thinfilm-paper-01/`), red TODOs for missing numbers; order: §4 → §5 → §3 → §7 → §6 → §8 → §2 → §9 → contributions paragraph → abstract | after H1 per section |
| H4 | Citation check of the whole `ref.bib` (verify every entry), then an internal referee pass (constructive and adversarial) | after H3 |

## 2. Order and dependencies

1. **Now, no results needed:** A4 (OS scan, case table), A5 (ROM periodic boundaries), C1–C2 (ablation sweep, q_xx port), D1–D2 (noise seed), E1, E3, E4, G1–G2, H1 for §3–§5.
2. **After A2/A3 (smoke run):** A6 (DNS set). This is the longest job, so it goes first once the smoke run passes.
3. **In parallel with A6:** C3 (GPU training), then C4 and D2 (CPU ROM runs on bala1s-b), E2, F.
4. **After A6/A7:** A8, B2, B3, C5, D3.
5. **Then:** H1 for §6–§8, H2, H3, H4.

Critical path: A3 → A6 (DNS, days) → A7 → A8 → B2 → §7 draft.

## 3. Compute rules and estimate

- GPU: at most 2 jobs at a time (all training as one `%2` array). Ablation ≈ 42 short trainings.
- CPU on qos bala1s: at most 64 cores, counted over running and pending jobs before every submission. Everything large (periodic DNS, broadband, noise floor) goes to **bala1s-b**.
- Jobs are submitted and reported by ID; no polling. Results are read once with the summary scripts.
- Estimate (to be corrected after A3): periodic DNS ~26 runs × a few hours on 4–8 cores; ROM broadband 105 (ablation) + 56 (noise floor) runs × ~4 h on 4 cores; periodic ROM runs small.

## 4. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Smoke run fails the OS check (A3) | Check resolution (LEVEL_BLOCK 8) and box height before anything else; the periodic set waits |
| Periodic saturated states fall outside the safeguard envelope (fade active over much of the wave) | Report it as extrapolation; restrict the test claims to the points inside the envelope |
| The validation set prefers another configuration (B2) | P6: report both; keep D1 unless the difference exceeds the seed spread |
| q_xx improves a posteriori | Adopt it as the final model (D3), rerun the final model's 5 seeds with q_xx, and update D1 |
| Broadband differences fall inside the noise floor | Rank on the periodic and oracle results; state the broadband result as "comparable within the noise floor" where it is |
| Time | Drop in this order: P5 two-wavelength boxes, architecture rows beyond 1 × 16 and 3 × 128, F |

## 5. Status log

| Date | Item | Note |
|---|---|---|
| 12 Dec | A1 | driver and summary script done; initial flux fixed (cell-averaged velocity) |
| 12 Dec | A2 | smoke run submitted, job 55491409 |
| 12 Dec | A4 | OS scan and case table written (`make_cases.py --write`); not submitted |
| 12 Dec | A5, D1, C2 | ROM: periodic BC, `noise_seed`, q_xx input, `flat_subtract`; default path bit-identical (final model `_sg2`, broadband Re120, max diff 0); binary installed (backup `thinfilm.pre_periodic_20261212`) |
| 12 Dec | C1 | `SWEEP=ablation22` defined; CPU smoke runs of every new flag pass (mask removes q, q_x, h_xx exactly; flat film exact unless `--no_flat`; export matches torch to 1e-8; `flatmlp_check` C++ vs numpy 2e-16 for `flat_subtract = 0`). Not submitted |

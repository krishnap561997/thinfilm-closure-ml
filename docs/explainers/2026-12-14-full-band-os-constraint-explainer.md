# The full-band Orr–Sommerfeld constraint (14 Dec 2026)

Why we widened the frequency band of the OS penalty, what changed in the code, what the new model does a priori and
a posteriori, and what follows now that it is the final model. Background on the periodic set and the old final
model: `2026-12-14-periodic-runs-and-noise-floor-explainer.md`. Argument: `docs/paper-writing/00-argument_v3.md`
(limitation 1, written before this result).

**Status:** periodic, comb and oracle results are in. Broadband (job 55682037), seeds 3–4 and the ablation retraining
are still running; numbers marked *pending* below.

**Contents**
1. The short version
2. What the OS penalty does
3. Why the band mattered
4. What changed
5. A priori
6. A posteriori
7. What it does not fix
8. Decision and what follows
9. Where things are

---

## 1. The short version

1. The old final model over-predicted linear growth near the cut-off wavenumber by up to about 2×. The OS penalty
   only constrained frequencies up to 2 ω_max, about half the cut-off frequency, so those waves were never constrained.
2. Extending the band to 0.95 ω_c (the "full band") fixes it. Near cut-off the growth now matches the DNS to 2–11 %,
   against 75–94 % before.
3. Periodic linear growth error drops from 0.114 / 0.163 to 0.067 / 0.069 (validation / test), with no loss a priori
   (held-out NRMSE 0.277 against 0.275) and no loss on the oracle.
4. The cost: on the comb test the median growth error at Re 120–200 roughly doubles (0.06–0.09 → 0.11–0.16), while
   the worst modes improve. Still far ahead of Lavalle (0.27–0.36).
5. Merging in two-wave boxes is still too fast at higher Re; the wider band does not touch it.
6. **Decided (14 Dec):** the full-band model is the final model. Broadband is pending.

## 2. What the OS penalty does

The learned correction S(h, q, h_x, q_x, h_xx; Re, Ca, β) is exact for the flat film by construction, so the
corrected ROM has the Nusselt film as a steady state. Linearising the corrected ROM about it gives a dispersion
relation F(k, ω) = 0, which depends on the network's derivatives at the flat film. The penalty compares that
relation with the Orr–Sommerfeld (OS) spatial branch k_OS(ω) of each case:

- for each case, a set of real frequencies ω_j, and the OS complex wavenumbers k_j = k_OS(ω_j);
- the residual at each k_j is the first-order wavenumber error dk = −F(k_j)/F′(k_j), scaled as Re dk / k_r,j and
  Im dk / max |k_i|, plus the long-wave coefficient D;
- the loss adds λ_lin = 10 times the mean square residual over all cases in `os_dispersion*.json` except the
  held-out ones (`--lin_cases os`, 85 OS cases minus the held-out points).

The targets are computed once by `ml/structured_closure/os_dispersion.py` with the OS solver validated against the
comb DNS (Appendix B).

## 3. Why the band mattered

The frequencies were chosen as the "forced band" of the B.8 analysis: ω from 0.05 ω_c to min(2 ω_max, 0.95 ω_c),
20 points. For the falling-film cases 2 ω_max is 0.45–0.57 ω_c. At Re120 Ca0.01 β45 that is ω ≤ 0.90, k ≲ 0.50,
while the cut-off is k_c ≈ 0.93.

The periodic set probes k/k_c = 0.15, 0.3, 0.5 and 0.75. The k/k_c 0.75 boxes (k ≈ 0.70 at Re120) lie outside the
constrained band, and that is exactly where the old final model failed:

| Case (k/k_c 0.75) | DNS growth | Old final | Error |
|---|---|---|---|
| Re120 k0.701 | 0.0137 | 0.0240 | +75 % |
| Re200 β6.4 k0.745 | 0.0078 | 0.0151 | +94 % |
| Re20 k0.427 | 0.0280 | 0.0334 | +19 % |

The broadband training data carry little energy there too, so nothing else constrains the network at short waves.

## 4. What changed

- `os_dispersion.py --band full --nw 30 --out os_dispersion_full.json`: ω from 0.05 ω_c to 0.95 ω_c, 30 points per
  case, all 85 cases, no solver failures. At Re120 the band now reaches ω 1.83, k 0.90. The existing
  `os_dispersion.json` is unchanged. (On homebase, 2 cores, the solve ran for over 20 min without finishing; as a
  32-core SLURM job it took 59 s.)
- `train.py --os_file os_dispersion_full.json`; everything else as the old final model (2 × 64 tanh, lumped target,
  inputs h, q, h_x, q_x, h_xx; Re, Ca, β; σ 0.5; λ_lin 10; 22-case split; lr 1e-2; 100 epochs).
- `run_sweep.sh`: `SWEEP=osfull` (task i = seed i) and `OSF=full` for the ablation rows.
- Runs: `mlp_lumped_s0.5_L10_ext22_osfull_seed{0,1,2}` (job 55681477); seeds 3–4 queued (55705521).

## 5. A priori

| | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| Held-out NRMSE, full band | 0.271 | 0.278 | 0.283 | 0.277 |
| Old final (5 seeds) | | | | 0.275 |

The wider band costs nothing in fit. Training time is unchanged (about 1.5 min per seed on one L4).

## 6. A posteriori

Seeds 0–2 of the full-band model, against the old final (5 seeds) and Lavalle. All runs finished: 78/78 periodic,
15/15 uniform/comb/oracle.

**Uniform film.** Exactly flat after 100 time units (max |h − 1| = 0), as before.

**Periodic linear growth** (mean |relative error| over cases, mean ± sd over seeds):

| | Validation | Test |
|---|---|---|
| Lavalle | 0.37 | 0.38 |
| Old final | 0.114 ± 0.036 | 0.163 ± 0.040 |
| **Full band** | **0.067 ± 0.021** | **0.069 ± 0.040** |

Seed-paired against the old final's seeds 0–2: better in 5 of 6 pairs, equal in the sixth.

**Near cut-off and extrapolation** (growth rate, mean over seeds):

| Case | DNS | Old final | Full band |
|---|---|---|---|
| Re120 k/k_c 0.75 | 0.0137 | 0.0240 | 0.0134 (−2 %) |
| Re200 β6.4 k/k_c 0.75 | 0.0078 | 0.0151 | 0.0069 (−11 %) |
| Re20 k/k_c 0.75 | 0.0280 | 0.0334 | 0.0303 (+8 %) |
| Re200 β6.4 k/k_c 0.5 | 0.0159 | 0.0194 | 0.0148 (−7 %) |
| Re250 (outside training Re) | 0.0230 | 0.0289 | 0.0250 (+9 %) |

The full-band model now errs slightly low rather than strongly high.

**Periodic saturated wave** (mean |relative error|, validation / test): crest height 0.050 / 0.030 (old 0.049 /
0.036); trough height 0.13 / 0.10 (old 0.20 / 0.13); crest-aligned profile e_h 0.081 / 0.083 (old 0.106 / 0.106).
Wave speed 1–2 %, as for every closure.

**Comb test** (spatial growth against OS over the forced comb modes; median / max over modes, three seeds):

| Case | Lavalle | Old final | Full band |
|---|---|---|---|
| Re20 | 0.024–0.027 / 0.097 | 0.016–0.022 / 0.035–0.037 | 0.027–0.031 / 0.043–0.048 |
| Re120 | 0.269 / 0.410 | 0.063–0.072 / 0.33–0.38 | 0.108–0.113 / 0.23–0.25 |
| Re200 | 0.36–0.37 / 0.53 | 0.081–0.087 / 0.31 | 0.147–0.159 / 0.23–0.31 |

The median gets worse, the maximum gets better. The comb modes span ω 0.13–1.51 at Re120 (about 0.07–0.8 ω_c), so
they straddle both bands. A likely reading: with the same network and the same λ_lin, the penalty now spreads over
twice the band, so the fit near ω_max, where most comb modes sit, loosens while the short waves improve. Not yet
tested (for example with more weight near ω_max, or a larger λ_lin).

**Oracle** (Re120 10 Hz restart; h error relative to the wave amplitude; mean over 3 seeds):

| | t = 5 | t = 20 | t = 100 |
|---|---|---|---|
| Old final (seeds 0–2) | 0.104 | 0.431 | 0.662 |
| Full band | 0.100 | 0.454 | 0.722 |
| Lavalle | 0.536 | 0.590 | 1.066 |

Equal within the seed spread (seed values at t = 100: 0.56–0.84 old, 0.60–0.82 new). Crest height matches the DNS
to t = 50 (2.05–2.13 against 2.01–2.12) and overshoots slightly by t = 100 (2.24–2.39 against 2.08), as before.

**Broadband** (7 held-out cases, `_sg2`): *pending*, job 55682037. Old final: 0.104 ± 0.034 (5 seeds); Lavalle
0.230.

## 7. What it does not fix

**Merging in two-wave boxes.** Box-mode amplitude (the mode that lets one wave absorb the other):

| Box | DNS | Old final | Full band |
|---|---|---|---|
| Re120 β45 | never merges (levels off at 0.04) | merges at t ≈ 200–300 | merges at t ≈ 200–300 |
| Re200 β6.4 | merges at t ≈ 700 | t ≈ 300 | t ≈ 400 |

Merging is a secondary instability of the saturated wave. The OS penalty is linear about the flat film, so whatever
its band, it cannot constrain this. It stays a limitation (argument v3, limitation 2).

**Seed sensitivity** is not reduced (periodic growth sd 0.021 / 0.040 against 0.036 / 0.040).

## 8. Decision and what follows

**Decided 14 Dec:** the full-band model (`mlp_lumped_s0.5_L10_ext22_osfull_seed*`, `_sg2` at run time) replaces the
old final model, on the periodic, comb and oracle evidence. If broadband comes back clearly worse than 0.104, revisit.

Under way:

| Job | What |
|---|---|
| 55682037 | Broadband, full band, seeds 0–2 |
| 55705521 | Training, full band, seeds 3–4 |
| 55705522 | Ablation rows 2–8 retrained with the full band (ΔC, inputs, + q_xx, both, 1 × 16, 2 × 32), 3 seeds |
| 55705523 | Ablation 3 × 128 with the full band, lr 2e-3 |

Still to run: ROM tests for seeds 3–4 (periodic, broadband, oracle, comb); broadband for the full-band ΔC row.
Optional: the noise floor with the new final seed 0 (it barely depended on the closure: sd 0.005 Lavalle,
0.006 old final).

For the paper:

- **The band is a result, not a detail.** "Narrow band" becomes an ablation row (it is the old final model), and the
  near-cut-off panel (growth against k/k_c, with the band marked) shows why it matters.
- **Limitation 1 of argument v3 becomes a finding:** the over-prediction came from the band, and the full band
  removes it. Limitation 2 (merging) stays.
- **The comb trade-off** (median worse, maximum better) is reported honestly in the linear section.
- Argument v3, the plan (D1) and the periodic explainer still describe the old final model; update them once
  broadband is in.

## 9. Where things are

| What | Where |
|---|---|
| OS targets | `$THINFILM_STORE/codes/ml-models/structured_closure/os_dispersion_full.json` (forced band: `os_dispersion.json`) |
| Target script | `ml/structured_closure/os_dispersion.py` (`--band full --nw --out`) |
| Training | `ml/structured_closure/train.py --os_file`; `run_sweep.sh` `SWEEP=osfull`, `OSF=full` |
| Trained runs | `runs/mlp_lumped_s0.5_L10_ext22_osfull_seed*` |
| Periodic comparison | `scripts/periodic/periodic_compare.py`; `rom/periodic/compare.csv` |
| Comb and oracle | `ml/structured_closure/rom_tests.py analyse` (needs `module load gcc/14.2.0` for scipy); `rom/<run>/oracle_summary.csv` |
| Broadband | `rom/broadband/runs_osfull.txt`; `scripts/structured-closure/broadband_table.py` |

`runs/` and `rom/` are under `$THINFILM_STORE/codes/ml-models/structured_closure/`.

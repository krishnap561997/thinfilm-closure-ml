# The full-band Orr–Sommerfeld constraint (14 Dec 2026)

Why we widened the frequency band of the OS penalty, what changed in the code, what the new model does a priori and
a posteriori, and what follows now that it is the final model. Background on the periodic set and the old final
model: `2026-12-14-periodic-runs-and-noise-floor-explainer.md`. Argument: `docs/paper-writing/00-argument_v3.md`
(limitation 1, written before this result).

**Status (updated 14 Dec, 20:00):** everything is in. That covers all 5 seeds (periodic, broadband, comb, oracle)
and the full-band ablation, a priori and a posteriori. Not run: the ΔC full-band row on the periodic set.
**Broadband came back worse than the old final model on the mean (0.128 against 0.104), so the decision in §8 is
flagged for review.**

**Contents**
1. The short version
2. What the OS penalty does
3. Why the band mattered
4. What changed
5. A priori
6. A posteriori
7. Ablation with the full band
8. What it does not fix
9. Decision and what follows
10. Where things are

---

## 1. The short version

1. The old final model over-predicted linear growth near the cut-off wavenumber by up to about 2×. The OS penalty
   only constrained frequencies up to 2 ω_max, about half the cut-off frequency, so those waves were never constrained.
2. Extending the band to 0.95 ω_c (the "full band") fixes it. Near cut-off the growth now matches the DNS to 2–11 %,
   against 75–94 % before.
3. Periodic linear growth error drops from 0.114 / 0.163 to 0.074 / 0.073 (validation / test, 5 seeds each), with
   no loss a priori (held-out NRMSE 0.276 against 0.277) and no clear change on the oracle.
4. The cost: on the comb test the median growth error at Re 120–200 roughly doubles (0.06–0.09 → 0.11–0.16), while
   the worst modes improve. Still far ahead of Lavalle (0.27–0.36).
5. Merging in two-wave boxes is still too fast at higher Re; the wider band does not touch it.
6. **Broadband is worse on the mean:** 0.128 ± 0.046 against 0.104 ± 0.034 (5 seeds each; Lavalle 0.230). Seeds 0–2
   (0.096) are fine. Seeds 3–4 fail badly on one case, Re120 β90 (0.711 and 0.536). Without that case the two models
   are equal (0.093 against 0.094).
7. **Decided (14 Dec):** the full-band model is the final model. The broadband result meets the "clearly worse"
   trigger only on the mean (seed-paired difference +0.024 ± 0.028), so the decision is **flagged for review** (§9).
8. Ablation with the full band: no row beats the final model on the periodic growth error, and none beats it on
   broadband over the same seeds.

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
- Runs: `mlp_lumped_s0.5_L10_ext22_osfull_seed{0..4}` (jobs 55681477 and 55705521).

## 5. A priori

Held-out NRMSE, mean over the 7 held-out cases:

| | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± sd |
|---|---|---|---|---|---|---|
| Full band | 0.271 | 0.278 | 0.285 | 0.267 | 0.279 | 0.276 ± 0.007 |
| Old final | 0.269 | 0.275 | 0.282 | 0.281 | 0.278 | 0.277 ± 0.005 |

(Recomputed from `metrics.json` at 20:00. The earlier 3-seed figures, 0.277 against 0.275, used a slightly different
average.) The wider band costs nothing in fit. Training time is unchanged (about 1.5 min per seed on one L4).

## 6. A posteriori

All 5 seeds of the full-band model, against the old final (5 seeds) and Lavalle. All runs finished: 130/130
periodic, 35/35 broadband, 25/25 uniform and comb. The oracle crashed for one seed out of five (below).

**Uniform film.** Exactly flat after 100 time units (max |h − 1| = 0), as before.

**Periodic linear growth** (mean |relative error| over cases, mean ± sd over seeds):

| | Validation | Test |
|---|---|---|
| Lavalle | 0.37 | 0.38 |
| Old final | 0.114 ± 0.036 | 0.163 ± 0.040 |
| **Full band** | **0.074 ± 0.024** | **0.073 ± 0.029** |

Seeds 0–2 alone gave 0.067 / 0.069. Seed-paired against the old final's seeds 0–2: better in 5 of 6 pairs, equal in
the sixth.

**Near cut-off and extrapolation** (growth rate, mean over 5 seeds; range over seeds in brackets):

| Case | DNS | Old final | Full band |
|---|---|---|---|
| Re120 k/k_c 0.75 | 0.0137 | 0.0240 | 0.0125 (−9 %; 0.0105–0.0150) |
| Re200 β6.4 k/k_c 0.75 | 0.0078 | 0.0151 | 0.0068 (−12 %; 0.0049–0.0082) |
| Re20 k/k_c 0.75 | 0.0280 | 0.0334 | 0.0303 (+8 %; 0.0296–0.0310) |
| Re200 β6.4 k/k_c 0.5 | 0.0159 | 0.0194 | 0.0148 (−7 %; 0.0132–0.0162) |
| Re250 (outside training Re) | 0.0230 | 0.0289 | 0.0254 (+10 %; 0.0211–0.0309) |

The full-band model now errs slightly low rather than strongly high.

**Periodic saturated wave** (mean |relative error|, validation / test, 5 seeds): crest height 0.047 / 0.032 (old
0.049 / 0.036); trough height 0.15 / 0.10 (old 0.20 / 0.13); crest-aligned profile e_h 0.085 / 0.087 (old 0.106 /
0.106). Wave speed 1–2 % (0.018 / 0.014, old 0.010 / 0.009; Lavalle 0.013 / 0.018).

**Comb test** (spatial growth against OS over the forced comb modes; median / max over modes, range over seeds; full
band 5 seeds, old final 3 seeds):

| Case | Lavalle | Old final | Full band |
|---|---|---|---|
| Re20 | 0.024–0.027 / 0.097 | 0.016–0.022 / 0.035–0.037 | 0.027–0.031 / 0.043–0.050 |
| Re120 | 0.269 / 0.410 | 0.063–0.072 / 0.33–0.38 | 0.108–0.118 / 0.23–0.25 |
| Re200 | 0.36–0.37 / 0.53 | 0.081–0.087 / 0.31 | 0.147–0.161 / 0.22–0.31 |

Seeds 3–4 fall inside the seed 0–2 ranges.

The median gets worse, the maximum gets better. The comb modes span ω 0.13–1.51 at Re120 (about 0.07–0.8 ω_c), so
they straddle both bands. A likely reading: with the same network and the same λ_lin, the penalty now spreads over
twice the band, so the fit near ω_max, where most comb modes sit, loosens while the short waves improve. Not yet
tested (for example with more weight near ω_max, or a larger λ_lin).

**Oracle** (Re120 10 Hz restart; h error relative to the wave amplitude; raw closure, no `_sg2`):

| | t = 5 | t = 20 | t = 100 |
|---|---|---|---|
| Old final (seeds 0–2) | 0.104 | 0.431 | 0.662 |
| Full band, seeds 0–2 | 0.100 | 0.454 | 0.722 |
| Full band, seeds 0–3 | 0.104 | 0.441 | 0.684 |
| Lavalle | 0.536 | 0.590 | 1.066 |

Equal within the seed spread (seed values at t = 100: 0.56–0.84 old, 0.57–0.82 new). **Seed 4 crashed:** the crest
overshoots from t ≈ 5 (2.38 against 2.10, h error 0.18), reaches 3.11 by t = 10 (h error 0.52), and q goes
non-finite at elapsed 13.1 (x = 566). The oracle runs the raw closure, so `_sg2` would most likely have caught this.
The same seed runs all 7 broadband cases to the end with `_sg2`, but its Re120 β90 broadband score is the second
worst (0.536). Crest height matches the DNS
to t = 50 (2.05–2.13 against 2.01–2.12) and overshoots slightly by t = 100 (2.24–2.39 against 2.08), as before.

**Broadband** (7 held-out cases, `_sg2`; PDF distance / DNS std; all 35 runs reach the end):

| Seed | Re20 | Re40 | Re80 β6.4 | Re80 β90 | Re120 β45 | Re120 β90 | Re200 β6.4 | Mean | Old final |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.041 | 0.084 | 0.156 | 0.051 | 0.172 | 0.165 | 0.138 | 0.115 | 0.062 |
| 1 | 0.016 | 0.067 | 0.137 | 0.105 | 0.096 | 0.138 | 0.131 | 0.098 | 0.095 |
| 2 | 0.053 | 0.063 | 0.048 | 0.042 | 0.115 | 0.141 | 0.072 | 0.076 | 0.089 |
| 3 | 0.036 | 0.043 | 0.234 | 0.061 | 0.055 | **0.711** | 0.107 | 0.178 | 0.148 |
| 4 | 0.055 | 0.226 | 0.119 | 0.118 | 0.079 | **0.536** | 0.076 | 0.173 | 0.127 |

| | Mean ± sd over seeds | Without Re120 β90 | Re120 β90 alone |
|---|---|---|---|
| Lavalle | 0.230 (noise sd 0.005) | | 0.277 |
| Old final | 0.104 ± 0.034 | 0.094 | 0.165 |
| **Full band** | **0.128 ± 0.046** | 0.093 ± 0.018 | 0.338 |

- Seed-paired, the full band is worse in 4 of 5 pairs; the paired difference is +0.024 ± 0.028. The inlet-noise floor
  is about 0.006, so this is a training-seed effect, not noise.
- The whole gap comes from Re120 β90 (Re 120, Ca 0.02, vertical). On the other six cases the two models are equal.
  The mean crest-height ratio (ROM/DNS over all seven cases) is 1.06 and 1.01 for seeds 3–4, against 0.97–0.98 for
  seeds 0–2.
- Still well ahead of Lavalle (0.230) on every seed, but no longer better than the old final model.

## 7. Ablation with the full band

Rows retrained with `--os_file os_dispersion_full.json` (`OSF=full`), seeds 0–2, against the same rows with the old
band.

**A priori** (held-out NRMSE, mean over seeds 0–2):

| Row | Old band | Full band |
|---|---|---|
| Final (lumped; h, q, h_x, q_x, h_xx; 2 × 64) | 0.275 | 0.278 |
| Target ΔC (`tgt_mxtw`) | 0.159 | 0.162 |
| Inputs h, h_x only | 0.405 | 0.417 |
| No h_xx | 0.323 | 0.319 |
| + q_xx | 0.283 | 0.282 |
| + both (q_xx and h_xxx) | 0.231 | 0.233 |
| 1 × 16 | 0.351 | 0.341 |
| 2 × 32 | 0.286 | 0.281 |
| 3 × 128 (lr 2e-3) | 0.274 | 0.276 |

The band changes no row by more than 0.012, and it leaves the ranking unchanged. The linear (OS) errors are measured
on each model's own band, so the old-band and full-band values cannot be compared and are not listed.

**A posteriori** (seeds 0–2; periodic = mean |relative growth error|, validation / test, mean ± sd over seeds;
broadband = PDF distance, mean ± sd over seeds):

| Row | Periodic growth, old band | Periodic growth, full band | e_h, full band | Broadband, old band | Broadband, full band |
|---|---|---|---|---|---|
| **Final** | 0.114 / 0.163 (5 seeds) | **0.074 / 0.073** (5 seeds) | 0.085 / 0.087 | 0.104 ± 0.034 (5 seeds) | 0.128 ± 0.046 (5 seeds); 0.096 ± 0.020 (seeds 0–2) |
| Target ΔC | 0.131 / 0.171 | not run | — | 0.124 ± 0.009 | 0.126 ± 0.029 |
| + q_xx | 0.099 / 0.195 | 0.083 ± 0.040 / 0.103 ± 0.023 | 0.099 / 0.094 | 0.161 ± 0.011 | 0.151 ± 0.053 |
| + both | 0.072 / 0.137 | 0.064 ± 0.025 / 0.159 ± 0.083 | 0.132 / 0.094 | 0.152 ± 0.023 | 0.156 ± 0.038 |

- On the periodic set the full band helps every row that was run. The final model has the best test growth error and
  the best e_h. "+ both" is slightly better on validation growth but much worse on test growth and on validation e_h.
- On broadband, compared over the same seeds 0–2, the final model (0.096) beats every full-band ablation row
  (0.126–0.156). The band barely moves the ablation rows' broadband means (all changes within one seed sd).
- So adding q_xx or h_xxx still does not pay, and the ΔC target is still worse a posteriori than the lumped target,
  as with the old band.

## 8. What it does not fix

**Merging in two-wave boxes.** Box-mode amplitude (the mode that lets one wave absorb the other):

| Box | DNS | Old final | Full band |
|---|---|---|---|
| Re120 β45 | never merges (levels off at 0.04) | merges at t ≈ 200–300 | merges at t ≈ 200–300 |
| Re200 β6.4 | merges at t ≈ 700 | t ≈ 300 | t ≈ 400 |

Merging is a secondary instability of the saturated wave. The OS penalty is linear about the flat film, so whatever
its band, it cannot constrain this. It stays a limitation (argument v3, limitation 2).

**Seed sensitivity** is not reduced. Periodic growth sd is 0.024 / 0.029 against 0.036 / 0.040. Broadband sd is
0.046 against 0.034, and two seeds fail at Re120 β90.

## 9. Decision and what follows

**Decided 14 Dec:** the full-band model (`mlp_lumped_s0.5_L10_ext22_osfull_seed*`, `_sg2` at run time) replaces the
old final model, on the periodic, comb and oracle evidence. If broadband came back clearly worse than 0.104, we
would revisit.

**Review flagged (14 Dec, 20:00).** On the 5-seed mean, broadband came back worse: 0.128 ± 0.046 against
0.104 ± 0.034. The difference is less than one seed sd and is carried by a single case (Re120 β90) in two seeds;
seed 4 also crashed in the oracle without the safeguard. The decision is left as it stands until reviewed. The
options are:

1. Keep the full band. Report the broadband trade-off and the Re120 β90 seed sensitivity as a limitation.
2. Return to the old band as the final model. Report the full band as an ablation that fixes the linear growth near
   cut-off but costs broadband robustness.
3. Look for a middle ground that keeps both, for example more weight near ω_max or a larger λ_lin. This needs new
   training.

Jobs (all complete):

| Job | What |
|---|---|
| 55681477 / 55705521 | Training, full band, seeds 0–2 / 3–4 |
| 55705522 / 55705523 | Ablation rows retrained with the full band (3 × 128 at lr 2e-3) |
| 55682037 / 55706934 | Broadband, full band, seeds 0–2 / 3–4 |
| 55706933 | Periodic, full band, seeds 3–4 |
| 55706935 | Uniform, comb and oracle, full band, seeds 3–4 |
| 55721125 | Broadband, full-band ΔC row |
| 55721503 / 55721504 | Broadband / periodic, full-band + q_xx and + both rows |

Not run: the full-band ΔC row on the periodic set. Optional: the noise floor with the new final seed 0 (it barely
depended on the closure: sd 0.005 Lavalle, 0.006 old final).

For the paper:

- **The band is a result, not a detail.** "Narrow band" becomes an ablation row (it is the old final model), and the
  near-cut-off panel (growth against k/k_c, with the band marked) shows why it matters.
- **Limitation 1 of argument v3 becomes a finding:** the over-prediction came from the band, and the full band
  removes it. Limitation 2 (merging) stays.
- **The comb trade-off** (median worse, maximum better) is reported honestly in the linear section.
- **The broadband trade-off** (equal on six of seven cases, seed-sensitive at Re120 β90) is reported honestly
  whichever option is chosen.
- Argument v3, the plan (D1) and the periodic explainer were updated on 14 Dec (20:00) to the full-band model.

## 10. Where things are

| What | Where |
|---|---|
| OS targets | `$THINFILM_STORE/codes/ml-models/structured_closure/os_dispersion_full.json` (forced band: `os_dispersion.json`) |
| Target script | `ml/structured_closure/os_dispersion.py` (`--band full --nw --out`) |
| Training | `ml/structured_closure/train.py --os_file`; `run_sweep.sh` `SWEEP=osfull`, `OSF=full` |
| Trained runs | `runs/mlp_lumped_s0.5_L10_ext22_osfull_seed*` |
| Periodic comparison | `scripts/periodic/periodic_compare.py`; `rom/periodic/compare.csv` |
| Comb and oracle | `ml/structured_closure/rom_tests.py analyse` (needs `module load gcc/14.2.0` for scipy); `rom/<run>/oracle_summary.csv` |
| Broadband | `rom/broadband/runs_osfull.txt`, `runs_osfull34.txt`, `runs_dc_osfull.txt`, `runs_inp_osfull.txt`; `scripts/structured-closure/broadband_table.py` (`--update` takes exact closure names, not globs) |

`runs/` and `rom/` are under `$THINFILM_STORE/codes/ml-models/structured_closure/`.

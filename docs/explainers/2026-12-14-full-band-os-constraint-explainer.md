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

### 6a. Why Re120 β90 fails in seeds 3–4 (diagnosis, 14 Dec evening)

Re120 β90 is Re 120, Ca 0.02, vertical, a held-out case. Seeds 3 and 4 fail there **in opposite ways**. The runs are
steady in time, so neither is a slow blow-up.

**How each seed fails** (t ≥ 1000; `broadband_upd_*.csv` and `scripts/structured-closure/bb_case_profile.py`):

| | Mean h | std h | Skew | Mean crest | Wavelength | Tall crests (h p99), x > 300 | Thinnest film, x > 300 |
|---|---|---|---|---|---|---|---|
| DNS | 0.960 | 0.331 | 1.12 | 1.57 | 36.9 | ≈ 1.95 | 0.20 |
| Full band, seed 2 (fine) | 0.964 | 0.397 | 1.12 | 1.60 | 30.6 | ≈ 2.15 | 0.15 |
| Full band, seed 3 | 0.906 | 0.612 | 1.71 | 2.41 | 34.5 | ≈ 2.80 | 0.22–0.27 |
| Full band, seed 4 | 1.080 | 0.478 | 0.36 | 1.53 | 42.4 | ≈ 2.30 | 0.04–0.05 |

- **Seed 3 overgrows.** The waves are too large from x ≈ 100–200 on: std 0.37 against 0.21 in the DNS, and the
  99th percentile 2.27 against 1.74. They saturate as solitary-like waves about 40 % too tall. The big waves carry
  more of the fixed inlet flux, so the mean film thins (0.87 for x > 300).
- **Seed 4 makes thick, slow humps.** From x ≈ 200 on, the mean film is 1.09–1.12. The waves are too sinusoidal
  (skew 0.36) and too long, and the troughs reach h ≈ 0.04–0.05.
- **Neither one drifts.** In 250-unit windows from t = 1000 to 2000 the statistics are constant (seed 3 std
  0.70–0.72; seed 4 0.53–0.56). Each seed settles early into its own wrong saturated state.

**Earlier checks do not flag these seeds.**
- *A priori* at this case (`metrics.json`): NRMSE 0.149–0.151, against 0.147–0.159 for seeds 0–2. Power error and
  linear errors are also inside the range of the good seeds. Seed 1 has the same growth error as seed 3 (0.26) and
  is fine on broadband.
- *Periodic box at this point* (Re120 Ca0.02 β90, k = 0.389, validation): the same tendencies, but mild.
  - Seed 3 has the highest growth (0.0447 against DNS 0.0381, +17 %) and the tallest crest (1.47 against 1.45).
  - Seed 4 has the deepest trough (0.25 against 0.44).
  - That box holds one short wave near the most unstable wavelength. The broadband waves coarsen into longer,
    larger solitary-like waves, where these errors grow.
- **The weakness is not new.** With the old band, seeds 3 and 4 were also the two worst on this case (0.264 and
  0.199). Old seed 3 already had near-dry troughs (0.07) and tall crests (h p99 ≈ 2.6). Each seed starts from the
  same initial network in both bands. The full band appears to push the same seeds further.

**Safeguard activity** (`scripts/structured-closure/sg_activity.py`). The script rebuilds the `_sg2` weight w(h, q)
from each run's `closure.txt` and the saved snapshots, with no rerun. Cell-time fractions over t ≥ 1000 and
20 < x < 760:

| Model | w < 0.99 | w < 0.5 | w = 0 | Main cause |
|---|---|---|---|---|
| Full band, seeds 0–2 | 0.1–0.2 % | 0 | 0 | — |
| Full band, seed 3 | 1.9 % | 0 | 0 | fade above h = 2.73 (tall crests) |
| **Full band, seed 4** | **24 %** | **9.1 %** | **1.8 %** | **q below the training envelope** |
| Old band, seed 3 | 3.6 % | 1.4 % | 0.7 % | q envelope |
| Old band, seed 4 | 0 | 0 | 0 | — |

At Re120 β45 the same seed 4 has w < 0.99 in only 0.4 % of cell-time, so the problem belongs to this case.

- **In seed 4 it is the q-envelope fade, not the thin-film taper.** The taper accounts for 0.9 %, and h < 0.15 occurs
  in only 0.4 % of cell-time.
- **It is on the thick parts of the film, not the troughs.**

  | h range | Share of cells | q outside the envelope |
  |---|---|---|
  | below 1.2 | 63 % | ≤ 5 % |
  | 1.2–2 | 35 % | 62 % |
  | above 2 | 2 % | 71 % |

  q is almost always **below** the envelope (24.5 % below against 0.4 % above). These are thick regions carrying
  too little flux: at h 1.2–2 the median q is 1.65, against an envelope of about 1.7–3.9. Seed 2 has q outside the
  envelope in 0.1 % of cells.
- **It starts at x ≈ 200 and spreads downstream.** The out-of-envelope share is 0 for x 20–100, 3 % for 100–200,
  25 % for 200–300, 29 % for 300–500 and 38 % for 500–760. In a typical snapshot w < 0.5 covers 9 % of the domain
  (up to 20 %).
- The input clamps are minor everywhere (any clamp active: seed 4 2.1 %, seed 3 5.1 %, seeds 0–2 0.4–1.0 %). The
  derivatives use scipy's Gaussian at σ = 0.5 rather than the ROM's zero-sum operator, so the clamp fractions are
  approximate. The weights depend only on h and q, so the weight figures are exact.

**Reading.**
- **Seed 4.** The thick, low-flux humps are a state the DNS never visits. In 9 % of the film the correction is
  mostly or fully off, so those humps run on plain Lavalle. That is consistent with the too-thick mean film (1.08).
  The most likely sequence is that the network pushes q down on thick parts at this held-out parameter point, and
  `_sg2` then switches the correction off there. That prevents a crash, but it leaves an unphysical state. The
  near-dry troughs are a side effect. Cause and effect are not yet separated.
- **Seed 3.** The safeguard barely acts, so the overgrown waves come from the closure itself.
- **Common thread.** Nothing in training pins down the closure's large-amplitude behaviour at this point. The OS
  penalty only constrains infinitesimal waves, and the nearby training cases leave room for seeds to land in
  different nonlinear wave states. The band changes where they land.

**Not yet run:**
1. Seed 4, Re120 β90 only, with `_sg` (clamps and taper, no q-envelope fade): does the closure alone drive q down,
   or crash? One CPU job, about 4 h.
2. A priori S of seed 4 against seeds 0–2 on DNS states at Re120 β90, conditioned on wave phase (thick parts against
   troughs). This is cheap.
3. A long periodic box (solitary-like wave) at Re120 Ca0.02 β90, to see whether the periodic set can catch this
   before broadband does.

### 6b. Oracle: phase against shape, and the Level 15 mesh (14 Dec evening)

The pointwise oracle error (h error relative to std h_DNS) grows to 0.6–0.8 by t = 100 while the crest height stays
right. `scripts/structured-closure/oracle_phase.py` splits it into phase and shape:
- **global:** one best-fit x-shift of the whole ROM profile against the DNS;
- **per wavelength (new, `local_align`):** one shift per window of one wavelength (89.8) over 20 < x < 760,
  |shift| ≤ λ/2.

What remains after the shift is the shape error. Reference: the Level 14 oracle DNS (restart at t = 1800).

| | t = 5 | t = 10 | t = 20 | t = 50 | t = 100 |
|---|---|---|---|---|---|
| Lavalle, pointwise / per-wavelength aligned | — / 0.39 | 0.61 / 0.44 | 0.59 / 0.51 | 0.59 / 0.49 | 1.06 / 0.54 |
| Exact DNS corrections | — / 0.11 | 0.17 / 0.16 | 0.20 / 0.20 | 0.19 / 0.15 | 0.55 / 0.38 |
| Full band seed 0 (selected) | — / 0.09 | 0.28 / 0.18 | 0.48 / 0.27 | 0.50 / 0.29 | 0.81 / 0.40 |
| Full band seeds 0–3 (aligned, range) | 0.07–0.09 | 0.16–0.18 | 0.22–0.27 | 0.27–0.29 | 0.28–0.40 |
| Old band seeds 0–2 (aligned, range) | 0.08–0.09 | 0.16–0.17 | 0.23–0.26 | 0.22–0.28 | 0.27–0.36 |

- **One global shift explains little** (seed 0 at t = 100: 0.81 → 0.62). The best global shift is only −3 to +5
  units, but the waves drift by different amounts in different parts of the domain. The per-wavelength shifts span up to
  about −6 to +8 units at t = 100, ahead in some windows and behind in others.
- **Per wavelength, about half the long-time error is phase.** The shape error of the learned models at t = 100
  (0.27–0.40) matches the exact DNS corrections (0.38) and is well below Lavalle (0.54). Up to t ≈ 50 it is
  0.16–0.29, against 0.15–0.20 for the exact corrections and 0.44–0.51 for Lavalle.
- **The two bands are equal on the oracle,** pointwise and after alignment.
- **Caveat.** Shifting each window by up to λ/2 can only lower the error, so the aligned value is a lower bound on
  the shape error. The aligned error of the exact DNS corrections (0.11–0.38) shows how large that floor is.

**Level 15.** The Level 15 run (`length-check/L800_Level15`, mesh study, `docs/results/mesh-sensitivity.md`) stopped
at t = 650. It saved full snapshots every 10 time units only, with no inlet history every 0.01, so it cannot drive an
oracle run as it stands, and it has no data over the oracle's window (t = 1800–1900). What it can give is the DNS's
own uncertainty on the same metric. Level 14 against Level 15 over t = 550–650 (11 snapshots, interpolated to the ROM
grid, 20 < x < 760):

| t | Pointwise | After one global shift | Per-wavelength aligned | Window shifts (L14 behind) | Max h L14 / L15 |
|---|---|---|---|---|---|
| 550 | 0.89 | 0.47 (shift −4.5) | 0.21 | −7.8 … −1.8 | 2.04 / 2.00 |
| 590 | 0.92 | 0.46 (−4.7) | 0.19 | −8.0 … −1.2 | 2.10 / 2.08 |
| 650 | 0.87 | 0.48 (−4.8) | 0.24 | −8.0 … −1.8 | 2.01 / 2.00 |

(All six even-numbered snapshots from t = 550 to 650: pointwise 0.85–0.92, aligned 0.19–0.24.)

- **The two meshes differ pointwise by more than the learned ROM differs from Level 14 at t = 100** (0.85–0.92
  against 0.57–0.81 for the full band, 0.56–0.84 for the old band). It is almost all phase: the Level 14 waves lag, by more downstream (mesh study: crest celerity
  +1.2 % at Level 15).
- **Their shapes agree to about 0.2.** That is the DNS shape uncertainty on this metric, and the learned ROM's shape
  error (0.16–0.29 to t = 50, 0.27–0.40 at t = 100) is about 1–2 times it.
- **The windows differ.** Level 14 and 15 developed independently from t = 0, while the oracle restarts from the DNS
  state, so the two numbers are not the same quantity. They are of the same kind, though: pointwise h errors beyond a
  few wave periods mostly measure phase, which the DNS itself pins down only to this level.
- **For the paper:** report the oracle as shape (aligned) error with the Level 14/15 shape difference as the floor,
  plus the drift as a phase error. Drop the pointwise long-time error as a headline.
- A proper Level 15 oracle would need a Level 15 restart with in-situ profile output over 100 time units (the same
  pipeline as `run_t1800`). It has not been costed or run.

### 6c. Dense restarts and the seed ensemble (15 Dec)

**Dense restarts with the final model.** The ROM restarts from the DNS state of three dense restarts (profiles every
0.01) and runs 10 time units with the DNS inlet (`dense_aposteriori.py`, job 55791994, double precision, all 15 runs
exit 0). Relative h error at t = 10, seed 0 with the range over seeds 0–4 in brackets:

| Case | Lavalle | Full band, seed 0 (seeds 0–4) | at t = 1: Lavalle / seed 0 |
|---|---|---|---|
| Re20 Ca0.01 β45 | 0.280 | 0.107 (0.107–0.169) | 0.060 / 0.012 |
| Re120 Ca0.01 β45 | 0.589 | 0.163 (0.163–0.218) | 0.096 / 0.030 |
| Re40 Ca0.002 β45 | 0.390 | 0.061 (0.047–0.077) | 0.034 / 0.007 |

Every seed beats Lavalle by 2–6 times on all three cases, and seed 0 is the best or near-best. The errors are small
enough that the aligned (shape) error was not computed. csv: `rom/dense/dense_final_osfull.csv`.

**Seed ensemble (running).** Two of five seeds fail at Re120 β90 on broadband (§6a, §8). To test whether averaging
removes the failures, the ROM now accepts an ensemble config, `ensemble = cfg1 ... cfgN`. Each member is a full
FlatMLPClosure with its own `_sg2` safeguard, scaled by 1/N, so the ROM adds the mean of the members' safeguarded S.
The `_sg2` weight depends only on (h, q) and the training envelope, which is the same for all seeds, so this equals
the weight times the mean S.

- **Checks.** On a dense restart (t = 0.5) the new binary with one closure gives a final state identical to the old
  binary's, and so does a 1-member ensemble. Two copies of seed 0 differ from seed 0 alone by 2e-15. A 5-member smoke
  test on Re120 β90 ran 20 time units in 150 s on 4 threads, about 5 times the cost of a single network.
- **Runs.** `mlp_lumped_s0.5_L10_ext22_osfull_ens5_sg2` (seeds 0–4) on the 7 broadband cases, with `fast_mlp = 1`
  (single precision, for cost; seed 0 broadband was within 0.001 per case of double precision). Job 55792727
  (bala1s-b, 16 CPUs, 3 h 40 min, sized to finish before the 05:00 15 Dec maintenance; runs that hit the limit are
  rerun afterwards).
- **What it decides.** If the ensemble matches the DNS at Re120 β90 and stays near seed 0 elsewhere, limitation 3
  reports it as a tested remedy at 5 times the network cost. If not, it is reported as tested and insufficient. Results
  go here when the job finishes.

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
0.046 against 0.034, and two seeds fail at Re120 β90. A 5-seed ensemble average of S is being tested (§6c).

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

**Decided (14 Dec, evening):**

1. **The full band is the final model.** The ROM broadband inlet noise uses the same cutoff as the DNS: every DNS
   `params.in` has `FCUT_DIM = 28.0`, and every ROM `input.txt` has `fcut_dim = 28.0`. The dimensionless cutoffs agree
   (Re120 β90: DNS T0 = 0.0012716, 28 T0 = 0.03560; ROM `fcut_noise` 0.0356). Nothing to rerun.
2. **One model, chosen by a stated rule.** The rule is the best seed on the periodic validation subset, with the
   5-seed mean ± sd reported alongside. For the full band that is **seed 0**: validation growth 0.044 (seeds 0.044–0.108),
   test growth 0.039, and broadband 0.115 (third of five; 5-seed mean 0.128 ± 0.046). Seed 2 is best on broadband
   (0.076), but choosing it would be selecting on the test set.
3. **Merging** is presented as a limitation (§8).
4. **ROM speed-up**: being implemented (`fast_mlp`, see the progress doc).
5. **Denner C6**: report as is, or leave out.
6. **ΔP_x**: one sentence, that it cannot be extracted reliably.
7. **DNS validation**: kept brief.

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
| 55791994 | Dense restarts, full band, seeds 0–4 (15 Dec, §6c) |
| 55792727 | Broadband, 5-seed ensemble (15 Dec, §6c; running) |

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
| Dense restarts | `rom/dense/<closure>/<case>/`, `rom/dense/runs.txt`, `rom/dense/dense_final_osfull.csv`; `ml/structured_closure/dense_aposteriori.py` (`make` copies closures with `fast_mlp = 1`; set 0 for double precision) |
| Ensemble | config key `ensemble` (`FlatMLPClosure`, `main.cpp`, `rhs.cpp`); `broadband.py make --closure <run>_ens5_sg2 --list runs_ens5.txt`; `rom/broadband/mlp_lumped_s0.5_L10_ext22_osfull_ens5_sg2/` (`ensemble.txt` lists the members); old binary `rom/lavalle-cpp/thinfilm.pre_ensemble_20261215` |

`runs/` and `rom/` are under `$THINFILM_STORE/codes/ml-models/structured_closure/`.

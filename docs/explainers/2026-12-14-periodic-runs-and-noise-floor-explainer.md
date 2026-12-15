# Periodic runs, ROM comparison, ablation and noise floor (12–14 Dec 2026)

> **Note (14 Dec, evening): the final model has changed.** "Final model" below means the old final model,
> `mlp_lumped_s0.5_L10_ext22_seed*`, whose OS penalty covers only the forced band (ω ≤ 2 ω_max). Since 14 Dec the final
> model is the full-band OS model, `mlp_lumped_s0.5_L10_ext22_osfull_seed*`. Its periodic growth error is
> 0.074 / 0.073 (val / test), against 0.114 / 0.163 here, and its broadband score is 0.128 ± 0.046, against 0.104 ± 0.034
> here. That decision is under review. The numbers here stay valid for the old band. See
> `2026-12-14-full-band-os-constraint-explainer.md`.

What we ran over the last two days for Paper 1 (updated 14 Dec with the seeded two-wave ROM runs, §6), what came out, and what it means for the paper. The task labels
(A4–A8, C1–C5, D1–D3, P1–P6) are those of `docs/paper-writing/01-plan.md`. Day-by-day notes with job IDs:
`docs/plans/structured-closure-progress.md` (12–14 Dec sections).

**Contents**
1. The short version
2. Why a periodic set
3. The periodic DNS: set-up and checks against Orr–Sommerfeld
4. Two outliers, diagnosed
5. What the saturated waves look like
6. The ROM on the periodic boxes (A7) and the comparison with DNS (A8)
7. The a priori ablation (C)
8. The broadband ablation
9. The broadband noise floor (P5, D)
10. What this means for the paper
11. Known gaps and caveats
12. Where things are

---

## 1. The short version

1. **The periodic DNS is sound.** 26 boxes, all finished. Wave speed within 1 % of Orr–Sommerfeld (OS) in 24/26
   cases and linear growth at 0.92–0.975 of OS in most. The two outliers are a fitting artefact (Re40 Ca0.002) and a
   defective box (Re20 n2, odd aspect ratio); the box rerun at aspect ratio 8 agrees with OS (0.972 growth).
2. **The final model is much better than Lavalle on the periodic boxes.** Mean relative error, validation / test:
   linear growth 0.11 / 0.16 against 0.37 / 0.38; crest height 0.05 / 0.04 against 0.17 / 0.13; crest-aligned
   profile 0.11 / 0.11 against 0.19 / 0.17. Wave speed is within 1–3 % for every closure.
3. **Two weak spots.** Near cut-off (k/k_c ≈ 0.75) it over-predicts growth (up to about 2× the DNS value). In
   two-wave boxes at Re120 and Re200 it merges the two waves far too early (Re120 does not merge in the DNS).
4. **The ablation supports the final model's design choices.** Constraints (flat-film exactness plus the OS penalty)
   matter most, a posteriori and a priori; the extra inputs (q_xx, neighbourhood) do not pay off broadband.
5. **The broadband noise floor is small.** Inlet-noise realisations move the case-mean PDF distance by
   sd ≈ 0.005–0.006. Training seeds move it by sd ≈ 0.034. Error bars should come from training seeds.

---

## 2. Why a periodic set

The broadband held-out tests (7 inlet-forced DNS cases) measure statistics of a noisy, spatially developing film.
They say whether the ROM gets the wave field right on average but cannot isolate *why*. A periodic box removes the
inlet: start from h = 1 + A cos kx, q = h³, and watch one wavelength grow and saturate. That gives three clean
checks with known answers: linear growth rate and speed (against OS), the saturated wave shape, and its speed. The
same initial state runs in the DNS (Basilisk) and the ROM (periodic boundaries added in A5), so the comparison is
direct.

## 3. The periodic DNS: set-up and checks against Orr–Sommerfeld

**Set (A4).** 26 boxes, split 11 validation / 15 test (v2 argument §5):

| Group | Points | k/k_c | Split |
|---|---|---|---|
| P1 wavenumber sweeps | Re20 Ca0.01 β45, Re120 Ca0.01 β45, Re200 Ca0.01 β6.4 | 0.15, 0.3, 0.5, 0.75 | Re120 validation; Re20, Re200 test |
| P2 most-unstable k | Re40 Ca0.04 β45, Re80 Ca0.005 β6.4, Re80 Ca0.01 β90, Re120 Ca0.02 β90, Re80 β45 at Ca 0.005 / 0.02 / 0.04 | k_max | validation |
| P3 shallow incline | Denner fluid C: Re45 Ca0.025 β20, Re77 Ca0.036 β20 | k_max | test |
| P4 edges | Re250 Ca0.01 β45 (above training Re), Re40 Ca0.002 β45 (low Ca) | k_max | test |
| P5 two wavelengths | the three P1 points at k/k_c ≈ 0.5, box holds 2 waves | 0.5 | test |

**Driver and smoke.** `dns/periodic/filmflow_periodic.c`. The smoke run (Re120 k0.30) gave growth 0.0327 against
OS 0.0338 (0.968) and speed 1.710 against 1.718 (0.995), with mass drift 3e-6. The linear fit uses the forced Fourier
mode over the first stretch where the peak-to-peak height stays below 0.25, starting at t = 15 (earlier fits picked
up late nonlinear dips and gave nonsense).

**Full set (job 55497025, bala1s-b).** Originally submitted with a 4-day limit, which the 15–17 Dec maintenance
reservation blocked; cut to 12 h (longest case about 5 h). All 26 finished, no NaN, mass drift ≤ 3.3e-4.

| Check | Result |
|---|---|
| Wave speed DNS/OS | 0.99–1.01 in 24/26 (Re40 Ca0.002 1.028, Re20 n2 1.013) |
| Growth DNS/OS | 0.92–0.975 in 20/26 |
| Low growth ratios | Re20 n2 0.772, Re40 Ca0.002 0.807, Re200 β6.4 k0.149 0.881, Re20 k0.427 0.884, Re200 k0.745 0.910 |

The DNS sits a few per cent below OS throughout, as expected from finite amplitude and grid. The low ratios at
k/k_c 0.15 and 0.75 are cases where growth is slow and the fit window is long, so nonlinear effects enter it. They
are fine for comparing ROM against DNS, which is what A8 does; the two below 0.85 needed a look.

Table: `$THINFILM_DATA/BasC/DNS/periodic/periodic_os_table.txt`.

## 4. Two outliers, diagnosed

**Re40 Ca0.002 k0.140 (growth 0.807): a fitting artefact.** At this low Ca the start-up transient lasts until
t ≈ 20, and modes 2–3 jump at t ≈ 40, both inside the default window (t 15–63). On the clean window t 20–35 the
growth is 0.948 of OS and the speed 1.004. `periodic_compare.py` uses that window for this case.

**Re20 k0.285 n2 (growth 0.772): a defective box.** The DNS box is built from square blocks; this one had aspect
ratio 7. With an odd number of blocks, a shift by half the box (one wavelength) is not a symmetry of the grid, so
modes with an odd number of waves per box are seeded at about 1e-7 from the start. They grow fast (a subharmonic
instability of the forced wave) and the two waves merge into one by t ≈ 60. Separately, the forced mode grew 30 %
slower than its one-wave twin from t = 5. We reran at aspect ratio 8, exactly twice the one-wave box (job 55542712):
growth 0.972, speed 1.001, and the forced mode is identical to the one-wave run (t 5–20: 0.0537 against 0.0536;
aspect ratio 7 gave 0.0371). The odd modes are still seeded (about 1e-6) but grow far more slowly. The aspect-ratio-7
run is discarded; A8 uses the aspect-ratio-8 run. Odd aspect ratios are not a problem elsewhere (the AR 3 and AR 5
boxes agree with OS).

## 5. What the saturated waves look like

From `scripts/periodic/wave_shape.py` (late-time shape metrics) and `plot_final_profiles.py` (crest-aligned late
profiles; for k/k_c 0.15 in `docs/figures/periodic/final_profiles_kkc015.png`, kept out of git):

- **Solitary waves.** Only Re20 k0.085 (k/k_c 0.15) gives a clean, steady solitary wave: one hump on a flat
  substrate at h ≈ 0.67, with capillary ripples ahead. Re120 k0.140 is solitary-like but unsteady. Re200 β6.4 k0.149
  is not solitary: modes 1, 2 and 3 share the energy.
- **No case ends linear.** Every box saturates into a nonlinear wave. The nearest to sinusoidal are the k/k_c 0.75
  boxes, where the saturated amplitude is small.

So the periodic set spans near-sinusoidal waves (k/k_c 0.75), saturated waves (0.3–0.5), and one clean solitary wave
(Re20, 0.15). That range is what the paper needs.

## 6. The ROM on the periodic boxes (A7) and the comparison with DNS (A8)

**A7 (job 55547865).** `scripts/periodic/rom_periodic.py make` writes one ROM run per closure and case, with the
same box length, initial amplitude, end time and output interval as the DNS, dx ≈ 0.2 and no noise. 18 closures
(Lavalle; final model seeds 0–4; ablation rows ΔC, + q_xx, both, λ0, seeds 0–2) × 26 cases = 468 runs, all exit 0.
Smoke: Re120 k0.30, final seed 0 growth 0.0327 against DNS 0.0327; Lavalle 0.0199.

**A8.** `scripts/periodic/periodic_compare.py` fits the ROM exactly as the DNS (same mode, same window rules), then
compares the late saturated wave crest-aligned. Mean |relative error|, validation / test (two-wave boxes seeded,
see below):

| Closure | Linear growth | Crest height h_max | Profile error e_h |
|---|---|---|---|
| Lavalle | 0.37 / 0.38 | 0.17 / 0.13 | 0.19 / 0.17 |
| Final model (5 seeds) | 0.11 / 0.16 | 0.05 / 0.04 | 0.11 / 0.11 |
| ΔC (tgt_mxtw) | 0.13 / 0.17 | | |
| + q_xx | 0.10 / 0.20 | | |
| Both (q_xx + neighbourhood) | 0.07 / 0.14 | | |
| λ0 (flat-exact only, no OS penalty) | 0.32 / 0.44 | | |

Wave speed: 1–3 % error for every closure, Lavalle included. Speed is not where closures differ.

**Seed spread of the growth error.** Mean |growth error| over the cases of each subset, computed per training seed,
then mean ± sd over seeds (range of the per-seed means in brackets; from `rom/periodic/compare.csv`):

| Row | Seeds | Validation | Test |
|---|---|---|---|
| Final | 5 | 0.114 ± 0.036 (0.059–0.147) | 0.163 ± 0.040 (0.113–0.213) |
| Both | 3 | 0.072 ± 0.006 (0.067–0.078) | 0.137 ± 0.054 (0.077–0.182) |
| + q_xx | 3 | 0.099 ± 0.018 | 0.195 ± 0.024 |
| ΔC | 3 | 0.131 ± 0.017 | 0.171 ± 0.084 |
| λ0 | 3 | 0.323 ± 0.131 | 0.437 ± 0.204 |

Only λ0 is clearly separated (worse). On validation "both" leads the final model by 0.042, about 1.2 of the final
model's seed sd, and its three seeds agree closely; but the ranges overlap (final seed 0, 0.059, beats every "both"
seed). Paired by seed (0–2), "both" wins 2 of 3 on validation and 2 of 3 on test, and in each set the seed it loses
is a different one. On test the two overlap fully. + q_xx and ΔC lie within the final model's spread.

**Where the final model goes wrong.**

- *Near cut-off it grows too fast.* Re120 k0.701: 0.024 against DNS 0.014. Re200 k0.745: 0.015 against 0.008.
  Lavalle is nearly neutral there and stays almost flat, which is also wrong, but in the other direction.
- *Re250 (outside the training Re range):* seed spread ±0.012 in growth; the model extrapolates, but not reliably.
- *Re80 Ca0.04:* the back of the saturated wave has the wrong shape.
- *Two-wave boxes at higher Re merge too early* (next paragraph).

**Two-wave boxes: seeding the merging mode.** In the DNS, grid noise seeds mode 1 of a two-wave box (the mode that
lets one wave overtake and absorb the other) at about 1e-6 by t = 1 and 1–3e-5 over t 5–20. The first ROM runs had no
noise, so mode 1 stayed at round-off (about 1e-11) and the ROM could not merge. The ROM now takes `init_sub_amp`
(adds A cos(2πx/L); default 0, bit-identical), and `rom_periodic.py` seeds every two-wave box at 1e-5 (Re20 check:
mode 1 is 3.8e-5 at t = 20 against 3.0e-5 in the DNS). The 54 two-wave runs were redone (job 55667663, all exit 0);
the unseeded comparison is kept as `rom/periodic/compare_nosub.csv`. All two-wave boxes are in the test subset;
growth rates do not change.

When the two waves merge (mode 1 reaching about 0.3–0.5):

| Two-wave box | DNS | Lavalle | Final model (5 seeds) |
|---|---|---|---|
| Re20 Ca0.01 β45 | t ≈ 400–500 | t ≈ 500 | t ≈ 400–550, matches the DNS |
| Re120 Ca0.01 β45 | never: mode 1 levels off at about 0.04 | t ≈ 300–400 | t ≈ 200–300 |
| Re200 Ca0.01 β6.4 | t ≈ 700 | not by t = 700 (mode 1 at 0.08) | t ≈ 300, about 400 time units early |

Saturated wave of the final model, unseeded → seeded:

| Two-wave box | Crest height h_max (DNS) | Profile error e_h |
|---|---|---|
| Re20 | 1.32 → 1.66 (1.74) | 0.29 → 0.06 |
| Re120 | 1.37 → 1.63 (1.42) | 0.05 → 0.38 |
| Re200 | 1.33 → 1.36 (1.32) | 0.12 → 0.16 |

At Re20 every closure improves (Lavalle e_h 0.30 → 0.11). The good unseeded Re120 score was an artefact: it held only
because the ROM could not merge. Test-subset means for the final model move little (crest height 0.042 → 0.036,
e_h 0.096 → 0.106). The seeded runs expose a second failure: at higher Re the final model's merging mode grows far too
fast. Lavalle is also wrong at Re120 (merges, though later) and too slow at Re200.

Figure: `docs/figures/periodic/a8_profiles.png` (local; rebuild with `periodic_compare.py --fig`).

## 7. The a priori ablation (C)

One change at a time from the final model (2 × 64, all inputs, flat-film exact, OS penalty λ = 10, 22-case split),
3 seeds each (job 55497026; the 3 × 128 row rerun at learning rate 2e-3 as job 55539028 because it diverged at 1e-2).
Held-out NRMSE of the lumped target, and the median linear-growth error against OS:

| Row | Held-out NRMSE | Linear error |
|---|---|---|
| **Final** | 0.275 | 0.07 |
| Inputs h, h_x only | 0.405 | 0.24 |
| No h_xx | 0.323 | 0.20 |
| + q_xx | 0.282 | 0.04 |
| + q_xx and neighbourhood ("both") | 0.231 | 0.03 |
| 1 × 16 | 0.351 | 0.07 |
| 2 × 32 | 0.286 | 0.06 |
| 3 × 128 (lr 2e-3) | 0.274 | 0.06 |
| No constraints | 0.406 | 0.47 |
| Flat-exact only (λ0) | 0.308 | 0.37 |

The rows that train on separate targets (mx, tw, mxtw) are on a different scale and are not in this table.
Reading: h_xx and the constraints matter; capacity beyond 2 × 64 buys nothing; the OS penalty is what fixes the
linear growth. "Both" is the best a priori, but see §8.

## 8. The broadband ablation

Same rows on the 7 held-out broadband cases (job 55539051, 84 runs, no crashes). Mean PDF distance (Wasserstein
distance of the h distribution, divided by the DNS std; lower is better), mean over cases, then over seeds:

| Closure | PDF distance |
|---|---|
| Lavalle | 0.230 |
| **Final (5 seeds)** | **0.104** (seeds 0.062–0.148) |
| ΔC | 0.124 |
| Both | 0.152 |
| + q_xx | 0.161 |
| λ0 | 0.174 (0.106–0.245) |

The best a priori row ("both") is worse a posteriori than the final model, and so is + q_xx. Under the stopping rule
P4 neither extra input is adopted. The final model is best on the broadband metric and close to best on the periodic
set (§6).

## 9. The broadband noise floor (P5, D)

**Question.** The broadband ROM is driven by random inlet noise. Is a difference like 0.104 against 0.124 real, or
would another noise realisation swap the order?

**Runs.** The ROM now takes `noise_seed` (D1; default 1, so all earlier runs are unchanged), and `broadband.py`
reads a closure-name suffix `_ns<k>` as "same closure, noise seed k" (D2). Lavalle and final seed 0 were rerun with
seeds 2–5 on all 7 cases (job 55634086, 56 runs, all exit 0, up to 4 h each), giving 5 realisations per case with the
original run.

**Result** (`ml/structured_closure/noise_floor.py`; also as "± noise" rows in `broadband_table.py`):

| | Case-mean PDF distance (5 realisations) | Per-case sd | Crest ratio sd |
|---|---|---|---|
| Lavalle | 0.231 ± 0.005 (0.226–0.240) | 0.005–0.016 | ≤ 0.013 |
| Final seed 0 | 0.068 ± 0.006 (0.062–0.077) | 0.004–0.018 | ≤ 0.025 |

Paired by noise seed, Lavalle minus final is 0.163 ± 0.010 and never below 0.149. Wavelength ratio sd is 0.02–0.06
(Lavalle at Re120 Ca0.02 β90: 0.15, the one noisy wavelength).

**Reading.** The noise floor (sd ≈ 0.006) is about 6× smaller than the spread across the final model's training
seeds (sd 0.034). So the uncertainty in every broadband comparison is set by which network you trained, not by the
inlet noise. The Lavalle-to-final gap is far outside both. The gaps between ablation rows (0.02–0.07) are below or
comparable to the training-seed spread and should be presented as such.

## 10. What this means for the paper

- **The periodic set is a new, clean result section.** Linear growth and speed against OS, then the saturated wave,
  then the profile. The headline: the final model cuts the growth error by about 2.5–3× and the crest-height error by
  about 3× relative to Lavalle, on validation and test alike.
- **State the near-cut-off weakness openly.** The growth over-prediction at k/k_c 0.75 is the clearest failure, and
  a likely cause is that the training data hold few waves this close to cut-off (not yet checked).
- **State the merging weakness too.** In two-wave boxes at Re120 and Re200 the final model merges the waves far too
  early (at Re120 the DNS never merges). It is right at Re20. This is a nonlinear, long-time test that neither the
  training data nor the OS penalty constrains directly.
- **Error bars from training seeds.** Report the final model as the 5-seed mean ± sd; mention the noise floor in one
  sentence (inlet noise contributes sd ≈ 0.006) so readers know it was measured.
- **Ablation conclusion.** Constraints (flat exactness and the OS penalty) are what make the model work a posteriori;
  inputs beyond (h, q, h_x, q_x, h_xx) improve a priori scores without improving the ROM; capacity beyond 2 × 64 adds
  nothing. "Comparable within the seed spread" for the closer rows (plan fallback for P5).
- **Model selection (P6).** On the periodic validation subset "both" is ahead on growth (0.072 ± 0.006 against
  0.114 ± 0.036 over seeds, §6) but behind broadband (0.152 against 0.104). The growth gap only just exceeds one seed
  sd of the final model, the seed ranges overlap, and broadband points the other way, so this is not a clear
  preference: the final model stays as decided on 12 Dec, and the paper shows "both" in the ablation as better on
  periodic growth and worse broadband.

## 11. Known gaps and caveats

- **Merge timing depends on the seed amplitude** (logarithmically). The ROM seed (1e-5) matches the DNS level within
  about 30 % at t = 20, so differences of a few hundred time units are real, but quote merge times as approximate.
  Compare the saturated two-wave states at matching times, not by a single merge time.
- **`wave_shape.py` substrate metric** measures flatness from the deepest ripple trough and under-reports the flat
  thin film ahead of a solitary wave. The solitary/non-solitary calls above were checked on the profiles by eye.
- **Fit windows.** DNS/OS growth ratios at k/k_c 0.15 and 0.75 (0.88–0.91) are partly windowing; ROM and DNS use the
  same windows, so A8 is unaffected, but quote DNS/OS agreement as "0.92–0.975 for most cases".
- **Noise floor measured for two closures only** (Lavalle and final seed 0). Assumed to carry to the ablation rows.
- **Figures are not in git** (`*.png` is ignored); they are rebuilt from the scripts.

## 12. Where things are

| What | Where |
|---|---|
| Periodic DNS cases, OS table, logs | `$THINFILM_DATA/BasC/DNS/periodic/` (`periodic_os_table.txt`, `lists/`) |
| DNS driver | `dns/periodic/` |
| Case set, DNS summary | `scripts/periodic/make_cases.py`, `periodic_summary.py` |
| Wave shape, late profiles | `scripts/periodic/wave_shape.py`, `plot_final_profiles.py` |
| Periodic ROM runs, comparison | `scripts/periodic/rom_periodic.py`, `run_rom_periodic.sh`, `periodic_compare.py`; results `rom/periodic/compare.csv` |
| Broadband runs and table | `ml/structured_closure/broadband.py` (`_ns<k>`), `scripts/structured-closure/broadband_table.py` |
| Noise floor | `ml/structured_closure/noise_floor.py`; `rom/broadband/broadband_noise_floor.csv` |
| Ablation sweep | `ml/structured_closure/run_sweep.sh` (`SWEEP=ablation22`, `LR=`) |
| Figures (local) | `docs/figures/periodic/` |

`rom/...` paths are under `$THINFILM_STORE/codes/ml-models/structured_closure/`.

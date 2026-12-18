# A posteriori evaluation metrics (decided 17 Dec 2026)

The a posteriori ranking of closures is based on the two controlled tests: the periodic boxes and the monochromatic
oracle. In both, the reduced-order solver and the DNS start from the same state, so errors can be compared directly,
including pointwise. The broadband runs become a robustness check. These definitions were fixed before the like-for-like
ΔM_x + ΔT_w runs (jobs 55812412, 55812413) finished.

Script: `scripts/paper/score_controlled.py`; output under `$THINFILM_STORE/codes/ml-models/structured_closure/paper/scores/`.

## 1. Periodic boxes (26)

**Subsets.** Model choices use the validation subset only. The test and extrapolation subsets are reported, never
used to choose.

| Subset | Boxes | Note |
|---|---|---|
| validation | 11 single-wave: Re120 Ca0.01 β45 k 0.14–0.70 (4), Re40 Ca0.04 β45, Re80 β6.4, Re80 β90, Re120 Ca0.02 β90, Re80 Ca0.005/0.02/0.04 β45 | selection |
| test | 8 single-wave: Re20 β45 (4 k), Re200 β6.4 (4 k) | in the training parameter range |
| extrapolation | 4 single-wave: Re250 β45; β20 at Re45 and Re77; Ca0.002 at Re40 | outside the training range (Re, β or Ca) |
| two-wave | 3: Re20 β45, Re120 β45, Re200 β6.4 | merging, secondary instability |

**Per box** (definitions as in `scripts/periodic/periodic_compare.py` and `merging.py`; ROM and DNS fitted the same way):

| Stage | Metric |
|---|---|
| Linear | growth error \|ω_i,ROM / ω_i,DNS − 1\| of the forced mode |
| Saturated amplitude | crest error \|h̄_max,ROM / h̄_max,DNS − 1\|; trough error \|h̄_min,ROM / h̄_min,DNS − 1\| |
| Saturated shape | e_h, e_q: rms of the crest-aligned, time-averaged profile difference / DNS (h̄_max − h̄_min) |
| Speed | \|c_ROM / c_DNS − 1\| of the saturated wave (last 20 % of the run) |
| Secondary instability (two-wave) | σ_sat ratio: growth rate of the box mode on the saturated wave, ROM / DNS; merging time ratio t_merge,ROM / t_merge,DNS (first A₁ ≥ 0.3) |

**Per model.** For each seed: median over the boxes of each subset, and the maximum growth and crest errors. Then
mean ± sd over seeds. Lavalle is the reference row.

## 2. Oracle (Re120 Ca0.01 β45, 10 Hz, held out)

ROM restarted from the Level 14 DNS state at t = 1800 with the DNS inlet, 100 time units, raw closure (no safeguard),
double precision. Sampled every time unit over 20 < x < 760.

| Metric | Definition |
|---|---|
| Aligned error e_al(t) | per-wavelength alignment (`oracle_phase.local_align`, λ = 89.8, shifts ≤ λ/2), rms h error / std h_DNS; reported at t − t₀ = 10, 20, 50, 100 |
| Pointwise error | same without alignment, at the same times |
| Phase drift | slope of the median window shift against time (positive: ROM ahead), divided by the DNS wave speed (cross-correlation of DNS h one time unit apart) → relative speed error in closed loop |
| Crest ratio | max h_ROM / max h_DNS at t − t₀ = 50 and 100 |
| Predictability horizon | first t − t₀ after which e_al stays above 0.24 for 5 consecutive time units; 0.24 is the top of the DNS Level 14 vs Level 15 aligned difference (0.19–0.24). "> 100" if never |

Reference rows: Lavalle and the exact ΔM_x + ΔT_w corrections. The oracle is one case: it is reported, not used to choose.

## 3. Broadband (robustness)

Per model: number of the 7 held-out cases completed to t = 2000 with finite h, and the case-mean PDF distance as a
secondary statistic.

## 4. Selection rule

Target, inputs, λ_lin, band and seed are chosen on the periodic validation subset only. The periodic test,
extrapolation and two-wave subsets, the oracle and the broadband cases are reported once.

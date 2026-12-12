# The Δ study revisited, and space-time correlations of the closure terms (11 Dec 2026)

What we did on 11 Dec and why, with the math written out. Background: the lumped residual and the bursts are in
`2026-12-07-lumped-residual-burst-explainer.md` (§3 target, §4 windows, §8 bursts, §8.7 the Δ study). Code:
`scripts/burst/closure_xt.py`, job script `scripts/burst/run_closure_xt.sh` (commit 7369d32). Results of job
55251925 (completed, 1 h 58 min) are in §9; figures in `docs/meetings/2026-12-11/xt_fig*.png`.

**Contents**
1. Summary
2. What the Δ study did and did not show
3. Why look at space-time correlations
4. Will the closure terms just follow h and q?
5. The analysis
6. Implementation and the smoke test
7. How much data there is for each lag
8. Next steps
9. Results (job 55251925)

---

## 1. Summary

- We went back over the Δ (time-window) study to see what it actually supports. Δ was varied in the
  **diagnostics** only. Every window model was **trained at a single Δ ≈ 0.49**. The conclusion "no gain from a
  time window once the target is spatially filtered" holds, but only for that Δ, and the comparison is "no gain",
  not "worse". A draft appendix sentence with these caveats is now in `docs/paper-writing/00-argument.md` (weak
  point 1).
- New question: **how are the four closure terms ΔM_x, ΔT_w, ΔP_x, ΔD_x (and the lumped S) correlated in space and
  time?** The burst and dense profile data (profiles every 0.01) make this possible.
- The terms are mostly functions of the local wave shape, so their correlations will largely copy those of h. The
  useful part is the **leftover** e = C − Ĉ(local state), and whether adding the **history** of the state helps
  predict C (the memory test).
- `closure_xt.py` does extract → fit → stats → figs. The smoke test passed, and the full run is job 55251925.
- **Result (§9): the closure terms are set by the current local wave shape, and the history of the flow adds
  nothing.** All patterns travel with the waves almost unchanged; they follow the wave slope, not the height; the
  local state explains R² 0.96–1.00 of ΔM_x and ΔT_w and 0.83–0.995 of S; adding the state at t − τ never raises
  R² (−0.002 to −0.013 for τ = 0.02–2). This supports an instantaneous local closure.
- **Caveat:** the in-situ ΔP_x is unreliable in about half the cases (the four-term budget fails there), so ΔP_x is
  left out of the conclusions. ΔM_x, ΔT_w and S do not depend on it.

## 2. What the Δ study did and did not show

The window target over [t − Δ, t + Δ] (explainer 7 Dec, §4) is

$$Y_\Delta = \frac{1}{2\Delta}\Big[\int_{t-\Delta}^{t+\Delta}\mathrm{RHS}_{\mathrm{ROM}}\,d\tau - \big(q(t+\Delta)-q(t-\Delta)\big)\Big],$$

the one-step target S₁ is its Δ → dt limit, and both are filtered with G_0.5.

**Where Δ was varied** (`scripts/burst/delta_qoi.py`, job 54679534; 5 bursts per training case up to Δ = 0.49,
four dense runs up to Δ = 2):

| quantity | result |
|---|---|
| momentum budget residual | raw: 0.012–0.12 at one step → 0.004–0.03 at Δ = 0.49; after G_0.5: almost flat in Δ |
| variance kept, var(S̄₁_Δ)/var(S₁) | 0.98 at Δ = 0.1, median 0.78 at Δ = 0.49 (0.30–0.93; low We loses most) |
| corr(Y_Δ, S̄₁_Δ) | 1.000 at every Δ in 13 of 14 cases; Re10 Ca0.01 stays at 0.79 (extraction-limited) |
| window NRMSE of models that were **already trained** | falls slowly with Δ (lumped σ 0.5: 0.29 → 0.25); rises beyond Δ ≈ 1 |

**Where Δ was fixed.** Every burst model was trained at 2Δ = 0.99 only. The swept settings were the weight λ₁ of
the one-step term (0.1, 1) and σ (0.25, 0.5). We have no training sweep over Δ.

**Corrections to the summary we had been using:**
1. The burst models use a **mixed** loss (window + λ₁ × one-step) and train on the **in-situ burst data**, while
   the lumped models train on the 2D-record data. Two things change at once.
2. "Best window model 0.092 vs 0.080" is the σ 0.5 comparison. **At σ 0.25 the burst models tie** the one-step
   model: broadband PDF distance 0.102–0.104 against 0.107 (`_sg`). The a priori numbers (0.28–0.32 vs 0.27–0.29)
   are scored against the noisy 2D-record target, which §8.3 of the 7 Dec explainer already says is not the
   decisive test.
3. So the defensible sentence is: *"With a σ = 0.5 spatial filter, a time-windowed target at Δ ≈ 0.5 (mixed with
   the one-step loss) gives no a posteriori gain over the one-step target: the filter already removes most of the
   ∂ₜq noise, and the window discards 20–70 % of the closure variance."*

The recommendation is unchanged: use the one-step lumped target with the σ = 0.5 filter, and put the Δ result in an
appendix. If a referee asks about smaller Δ: below Δ ≈ 0.1 the filtered window target is nearly the same as the
one-step target. That comes from the diagnostics, not from a trained model.

## 3. Why look at space-time correlations

Every closure we train is **instantaneous and local**: S_θ(h, q, h_x, q_x, h_xx; Re, Ca, β) at one x and one t.
Space-time correlations test that assumption from the data:

- **How fast and how far a term moves.** If a term rides with the waves (speed ≈ c of h) and keeps its shape, it
  is a function of the wave shape. If it decorrelates faster than h in the moving frame, it carries something the
  wave shape does not.
- **Memory.** A closure that depends on the history of the flow (e.g. the velocity profile lagging the thickness)
  shows up as a part of C that is not explained by the current state but is still correlated over time.
- **The ΔM_x–ΔT_w cancellation** (the reason they have to be modelled together) can be checked at every lag, not
  only at τ = 0.
- **Link to Δ.** The variance a ±Δ window keeps, term by term, shows which terms the window study was smoothing.

## 4. Will the closure terms just follow h and q?

Mostly, yes, and that shapes the analysis.

- The MLP predicts S from the local state with a held-out a priori NRMSE of about 0.27–0.29, i.e. roughly 90 % of
  the variance is a function of the local state.
- The dependence is mostly on **derivatives**: ΔM_x and ΔT_w peak at steep fronts and in the capillary ripples, so
  they follow h_x and h_xx more than h.
- **Linear correlation understates it.** A term that is positive on the front and negative on the back of a wave
  has a near-zero linear correlation with h while being fully set by the wave. The smoke test shows exactly this:
  corr(S, h) = −0.06.
- q is tied to h in the training data (q grows with h), so correlations with q largely repeat those with h.

Consequence: R_CC(ξ, τ) will largely copy R_hh(ξ, τ). The analysis therefore separates the explained part from the
leftover and compares both with h (§5.2–5.3).

## 5. The analysis

Notation: C is one of the five targets {S, ΔM_x, ΔT_w, ΔP_x, ΔD_x}, all on the ROM grid (dx = 0.2), 50 < x < 0.95 L,
filtered with G_0.5 like the lumped target. Sign convention as `data.py`: S ≈ ΔM_x + ΔT_w − ΔP_x − ΔD_x.

### 5.1 Space-time correlation maps

Each field is normalised per x, because the wave statistics develop downstream:

$$a'(x,t) = \frac{a(x,t)-\bar a(x)}{s_a(x)},$$

with ā and s_a² the mean and the mean square about ā over runs and times, both smoothed over 4 h_N in x. Then

$$R_{ab}(\xi,\tau) = \frac{\langle a'(x,t)\,b'(x+\xi,t+\tau)\rangle}{\sqrt{\langle a'^2\rangle\langle b'^2\rangle}},
\qquad |\xi|\le 30,\ \tau\le 0.9\ \text{(bursts)},\ \tau\le 2\ \text{(dense)}.$$

Positive ξ is downstream. The average runs over x, over start times t within each run, and over runs; it is
computed with FFTs in x. Fields: autos of h, q, h_x, the five targets, their leftovers e_C and e_Sθ = S − S_θ (the
trained model's error). Crosses: each target with h, h_x and q; the pairs among the four terms; e_Mx × e_Tw.

Summaries per case and field:
- **ridge**: the peak of R(ξ, τ) followed in τ; its slope is the speed c_ridge (compare with c_h of h), its value
  at τ = 0.1, 0.25, 0.5, 1, 2 says how much of the pattern survives in the moving frame, and T_1/e is when it falls
  below 1/e;
- **Eulerian integral time** T_E = ∫ R(0, τ) dτ up to the first zero (at a fixed point);
- **frozen-wave error**: rms over |ξ| ≤ 10 of R(ξ, τ) − R(ξ − c_h τ, 0) at τ = 0.5. Zero for a pattern that is just
  carried along;
- for crosses: R(0, 0), and the largest |R(ξ, 0)| with its ξ (the phase shift of a term relative to the wave).

### 5.2 Term against state

- Crosses R_{C,h}, R_{C,h_x}, R_{C,q} at every lag.
- **Crest-conditioned averages**: each field averaged in ±10 h_N around crests of h (prominence 0.3, crests ≥ 2 h_N
  apart), in terciles of crest height. These show where on the wave each term sits, which the linear crosses
  cannot.

### 5.3 The leftover part

$$e_C = C - \hat C(h, q, h_x, q_x, h_{xx};\ Re, Ca, \beta).$$

Ĉ is one multi-output MLP (3 × 64, tanh) fitted to all five targets on the bursts, **cross-fitted**: two folds by
run parity, each burst gets the prediction of the model that did not see it. Bursts within 15 time units of a dense
run are left out of training, so the dense runs (which get the mean of the two fold models) are out of sample. The
out-of-fold R² per case and target is written to `fit/local_r2.csv`. For S we also keep e_Sθ from the actual trained
closure.

Reading R_ee:
- e that decorrelates within a few time steps is noise, and an instantaneous closure is enough;
- e that is carried with the waves for a long time is systematic, and the closure misses something about the wave
  history.

### 5.4 The memory test

At lag τ, three models on the **same samples** (rows with t − τ inside the run), out-of-fold R²:

| model | inputs |
|---|---|
| A | local state at (x, t) |
| B | A + local state at (x + cτ, t) and (x − cτ, t) |
| D | B + local state at (x, t − τ) and (x − cτ, t − τ) |

"Local state" is (h, q, h_x, q_x, h_xx), plus (log Re, log Ca, β) once. Why B is the right control: for a wave
carried at speed c without change, the state at (x − cτ, t − τ) equals the state at (x, t), and the state at
(x, t − τ) equals the state at (x + cτ, t). So under a frozen wave D contains nothing that B does not. Then

- **gain_hist = R²_D − R²_B**: what the history adds beyond the wave shape (genuine memory);
- **gain_nbr = R²_B − R²_A**: what a wider spatial view adds (a hint for neighbourhood inputs, not memory).

Bursts: τ = 0.02, 0.05, 0.1, 0.25, 0.5, folds by run. Dense: τ = 0.5, 1, 2, folds by time (first 40 % against the
last 40 % of each run, a 2-unit gap between them), trained on the four runs together.

### 5.5 Window variance per field

var(window average over ±Δ)/var(field) for Δ = 0.05, 0.1, 0.25, 0.49 (and 1, 2 on the dense runs), per field.
This extends §8.7 item 2 of the 7 Dec explainer from S to each term and each leftover.

## 6. Implementation and the smoke test

`scripts/burst/closure_xt.py`, subcommands:

| step | what | output (under `$BASE/closure_xt/`) |
|---|---|---|
| `extract` | per run and profile: the four terms from the in-situ depth integrals, S, S_θ, the inputs, the wave speed c | `fields/<kind>/<case>/run_t<T0>.npz`, a `gate` line per case |
| `fit` | local model and residuals (§5.3), memory test (§5.4) | `fit/local/…`, `fit/local_r2.csv`, `fit/memory.csv` |
| `stats` | maps, ridge summaries, crosses, crest averages, window variance | `stats/<kind>__<case>.npz`, `stats/summary.csv`, `stats/window.csv` |
| `figs` | five figures | `docs/meetings/2026-12-11/xt_fig*.png` |

How the terms are computed from the burst profiles:
- ΔM_x, ΔT_w, ΔP_x, ΔD_x: `extract_closure_terms.closure_set`, the same formulas as the 2D-record pipeline.
- I_p by method b, as `profile_budget.py`: ∂ₓ∫p_l dz − p_l(h) h_x.
- ΔD_x from `u_interface_raw` (median filter over 9 cells, then the pipeline's Savitzky–Golay derivative). The
  pipeline's 2D interface-velocity detection is not available in-situ; the gate checks the four-term sum with and
  without ΔD_x.
- S: bursts use the one-step pair, as `build_window_targets`. The dense runs have no t − dt state, so they use a
  centred difference over neighbouring profiles (Δ = 0.01, which §2 shows is equivalent after G_0.5).
- S_θ: `mlp_lumped_s0.5_L10_seed0` evaluated as the ROM does (c0-corrected h_xx, minus its flat-film value).

Three fixes from testing: the per-x std is taken about the smoothed mean (a separately smoothed std blew up on
short samples, R(0, 0) = 586); maps are divided by the zero-lag variances so that R_aa(0, 0) = 1; the wave-speed
lag search has at least 4 lags.

**Smoke test** (one burst, Re120 Ca0.01 β90, 10 profiles; provisional):

| check | value |
|---|---|
| time per profile | 0.2 s (full extraction ≈ 3 CPU-h) |
| corr(ΔM_x + ΔT_w − ΔP_x − ΔD_x, S) | 0.962 (0.963 without ΔD_x) |
| rms(S − four-term sum)/rms S | 0.55 (the sum is larger in rms, as found before: S is 10–40 % smaller) |
| rms S / ΔM_x / ΔT_w / ΔP_x / ΔD_x | 0.227 / 0.589 / 0.363 / 0.134 / 0.002 |
| corr(S_θ, S) | 0.992 |
| wave speed c | 1.93 |
| R_{Mx,Tw}(0, 0) | −0.78 (the cancellation) |
| R_{S,h}(0, 0) | −0.06 (sign change across the wave, §4) |
| R_SS(0, τ = 0.07), R_hh(0, 0.07) | 0.63, 0.98 |

The last row already hints at the main question: at a fixed point S loses its correlation much faster than h. The
ridge (moving frame) and e_C maps will show whether that is just the shorter scale of S (it lives on the ripples)
or genuine change.

ΔD_x is two orders of magnitude below the other terms in this case.

## 7. How much data there is for each lag

| data | cases | length | usable lags |
|---|---|---|---|
| bursts | 14 training cases, 470 bursts (Re120 Ca0.01 β6.4 has 18) | 1 time unit, profiles every 0.01 | good to τ ≈ 0.5, usable to 0.9 |
| dense runs | Re10 Ca0.01 β45, Re20 Ca0.01 β45 (held-out), Re40 Ca0.002 β45, Re120 Ca0.01 β45 (held-out) | 10 time units | τ ≤ 2 (5 possible) |

Within a dense run τ = 2 is well sampled (about 8 time units of pairs × 3,500 x points × many waves). The limit is
the spread of cases: τ > 1 rests on 4 cases, one of them extraction-limited (Re10 Ca0.01). To get τ ≤ 2 on the
training cases: 3-time-unit bursts, about 5 per case (`dns/production/setup_burst_runs.py --duration 3`, roughly
200 CPU-h). `closure_xt.py` reads longer bursts without changes. Decide after the first results.

## 8. Next steps

Done: job 55251925, figures, results (§9). Still open:

1. **Fix the in-situ ΔP_x** (§9.1): compute it as the 2D-record pipeline does (`px_v2_fields`: Gaussian
   derivatives of I_p,liq and of P_Lav with the same filter, exact curvature), check it against the 56 bursts that
   have a 2D snapshot at T0 + 1, then rerun extract, fit and stats (CPU only, about 2 h).
2. A line in the progress doc and in the argument doc (weak points / "what the paper does not claim").
3. For the paper: one paragraph that the closure is instantaneous and local by evidence (§9.6), with fig 1 or
   fig 5 and fig 4.
4. Optional: 3-time-unit bursts for τ ≤ 2 on the training cases (§7). The dense runs already show no memory up to
   τ = 2, so this is low priority.

## 9. Results (job 55251925)

Completed in 1 h 58 min, no errors. Data: 470 bursts in 14 training cases and the 4 dense runs. Outputs under
`$BASE/closure_xt/` (`fit/local_r2.csv`, `fit/memory.csv`, `stats/summary.csv`, `stats/window.csv`); log
`structured_closure/logs/closure_xt_55251925.out`. Figures in `docs/meetings/2026-12-11/`:

| figure | shows |
|---|---|
| `xt_fig1_R_<case>.png` | R(ξ, τ) of h, S and the four terms (dense Re120 β45, Re40 Ca0.002, Re20; burst Re200 β6.4) |
| `xt_fig2_ridge.png` | correlation along the moving ridge against τ, all cases |
| `xt_fig3_residual.png` | the same for the leftover parts e_C |
| `xt_fig4_memory.png` | memory test: gain_hist and gain_nbr against τ |
| `xt_fig5_crest.png` | crest-conditioned averages (top tercile) of the targets and of e_C |

### 9.1 The budget gate, and the in-situ ΔP_x

corr(ΔM_x + ΔT_w − ΔP_x − ΔD_x, S) and the rms of each target, per case:

| case | corr(sum, S) | rms S | rms ΔM_x | rms ΔT_w | rms ΔP_x | rms ΔD_x | corr(S_θ, S) |
|---|---|---|---|---|---|---|---|
| Re10 Ca0.01 β45 | 0.42 | 0.107 | 0.166 | 0.118 | 1.511 | 0.009 | 0.68 |
| Re10 Ca0.1 β45 | 0.60 | 0.158 | 0.462 | 0.332 | 3.146 | 0.038 | 0.94 |
| Re20 Ca0.06 β90 | 0.75 | 0.276 | 0.770 | 0.504 | 0.940 | 0.021 | 0.92 |
| Re40 Ca0.01 β90 | 0.89 | 0.237 | 0.625 | 0.389 | 0.368 | 0.006 | 0.98 |
| Re40 Ca0.02 β6.4 | 0.56 | 0.029 | 0.055 | 0.041 | 2.133 | 0.002 | 0.97 |
| Re40 Ca0.1 β45 | 0.58 | 0.095 | 0.299 | 0.213 | 0.645 | 0.008 | 0.93 |
| Re50 Ca0.01 β45 | 0.82 | 0.161 | 0.435 | 0.275 | 0.509 | 0.004 | 0.97 |
| Re80 Ca0.02 β45 | 0.81 | 0.186 | 0.466 | 0.293 | 0.319 | 0.003 | 0.98 |
| Re120 Ca0.005 β90 | 0.96 | 0.204 | 0.528 | 0.323 | 0.113 | 0.002 | 0.99 |
| Re120 Ca0.01 β6.4 | 0.47 | 0.025 | 0.077 | 0.056 | 1.025 | 0.001 | 0.98 |
| Re120 Ca0.01 β90 | 0.96 | 0.170 | 0.445 | 0.278 | 0.116 | 0.002 | 0.99 |
| Re200 Ca0.005 β6.4 | 0.47 | 0.028 | 0.082 | 0.057 | 0.625 | 0.001 | 0.98 |
| Re200 Ca0.01 β45 | 0.89 | 0.109 | 0.285 | 0.181 | 0.122 | 0.001 | 0.99 |
| Re200 Ca0.02 β6.4 | 0.35 | 0.024 | 0.073 | 0.056 | 0.632 | 0.001 | 0.97 |
| dense Re10 Ca0.01 β45 | 0.41 | 0.040 | 0.081 | 0.066 | 1.372 | 0.006 | 0.91 |
| dense Re20 Ca0.01 β45 | 0.72 | 0.086 | 0.212 | 0.143 | 0.972 | 0.006 | 0.95 |
| dense Re40 Ca0.002 β45 | 0.73 | 0.071 | 0.182 | 0.116 | 0.350 | 0.001 | 0.91 |
| dense Re120 Ca0.01 β45 | 0.83 | 0.088 | 0.245 | 0.158 | 0.214 | 0.002 | 0.99 |

- The sum tracks S (0.89–0.96) only where ΔP_x is small. In the β6.4 cases, both Re10 cases and Re40 Ca0.1 the
  in-situ ΔP_x is 0.6–3 in rms while S is 0.02–0.16, and the correlation drops to 0.35–0.6.
- The failing cases are those where S is small. A pressure-integral error of a few per cent of the full momentum
  balance (which §8.7 of the 7 Dec explainer shows closes to 0.004–0.03 in-situ) is then far larger than the
  closure. The in-situ ΔP_x uses I_p from unfiltered x-derivatives of ∫p_l dz and p_l(h) h_x, and P_Lav from
  Savitzky–Golay derivatives, filtered only afterwards. The 2D-record pipeline (`px_v2_fields`) differentiates
  both sides with the same Gaussian filter and uses the exact curvature. That is the likely cause; it is not yet
  checked (§8 item 1).
- **Consequence:** the ΔP_x maps and crosses below are not used for conclusions. ΔM_x, ΔT_w and S are extracted
  independently of it. The local fit is multi-output with standardised targets, so ΔP_x shares the network but not
  the scale of the loss; its effect on the other residuals should be small.
- ΔD_x is negligible: rms 0.001–0.04 against 0.02–3 for the other terms.
- corr(S_θ, S) = 0.91–0.99 except Re10 Ca0.01 (0.68), the known extraction-limited case.

### 9.2 The patterns travel with the waves almost unchanged

Median over cases [min, max]; "ridge" is the peak of R(ξ, τ) followed in τ, T_E the integral time at a fixed point.

| field | bursts: ridge speed | ridge τ = 0.5 | T_E | dense: ridge τ = 1 | ridge τ = 2 | T_E |
|---|---|---|---|---|---|---|
| h | 1.91 [1.56, 2.77] | 1.00 [0.99, 1.00] | 0.85 | 0.89 | 0.77 [0.75, 0.80] | 1.33 |
| S | 2.01 [1.56, 2.95] | 0.94 [0.60, 0.98] | 0.59 | 0.78 | 0.65 [0.59, 0.77] | 0.52 |
| ΔM_x | 2.06 [1.61, 3.05] | 0.99 [0.97, 1.00] | 0.70 | 0.88 | 0.79 [0.74, 0.83] | 0.86 |
| ΔT_w | 2.06 [1.63, 2.98] | 0.99 [0.97, 1.00] | 0.71 | 0.89 | 0.80 [0.72, 0.83] | 0.90 |
| e_S | 2.04 [1.52, 2.75] | 0.81 [0.25, 0.91] | 0.28 | 0.75 | 0.62 [0.57, 0.65] | 0.65 |
| e_Mx | 2.07 [1.54, 3.20] | 0.94 [0.60, 0.99] | 0.43 | 0.85 | 0.72 [0.67, 0.74] | 0.90 |
| e_Tw | 2.01 [1.53, 3.17] | 0.95 [0.67, 0.99] | 0.45 | 0.85 | 0.72 [0.68, 0.74] | 0.75 |
| e_Sθ = S − S_θ | 2.02 [1.54, 2.90] | 0.85 [0.40, 0.90] | 0.36 | 0.75 | 0.54 [0.51, 0.61] | 0.56 |

(Median wave speed from h: 1.96 on the bursts, 2.30 on the dense runs.)

- Every field moves at the wave speed (ridge speed ≈ c_h) and keeps its pattern: on the bursts the ridge stays at
  0.94–1.00 up to τ = 0.5, and the frozen-wave error at τ = 0.5 is 0.01–0.02 (median). On the dense runs ΔM_x and
  ΔT_w decorrelate along the ridge exactly as h does (0.79–0.80 against 0.77 at τ = 2). Fig 1 shows the same: the
  ridges lie on ξ = c_h τ up to τ = 2.
- At a fixed point the terms decorrelate sooner than h (T_E 0.6–0.7 against 0.85 on the bursts) because they are
  narrower in x: they live on the fronts and the ripples. It is the passing of a shorter pattern, not change.
- S keeps a little less than the separate terms (0.65 against 0.79 at τ = 2), consistent with the ∂ₜq noise in it.

### 9.3 The terms follow the wave slope, not the height

| cross | bursts R(0, 0) | dense R(0, 0) | peak of R(ξ, 0), bursts |
|---|---|---|---|
| ΔM_x × ΔT_w | −0.98 [−1.00, −0.96] | −0.90 [−0.93, −0.83] | −0.98 at ξ = 0 |
| S × h | −0.08 [−0.22, 0.01] | 0.02 | −0.42 at ξ = +2.7 |
| S × h_x | −0.42 [−0.64, −0.15] | −0.27 | −0.46 at ξ = +0.5 |
| ΔM_x × h | −0.07 | −0.10 | −0.53 at ξ = +2.9 |
| ΔM_x × h_x | −0.59 [−0.70, −0.51] | −0.37 | −0.67 at ξ = +0.8 |
| ΔT_w × h_x | +0.68 [+0.47, +0.83] | +0.34 | +0.71 at ξ = +0.6 |
| e_Mx × e_Tw | −0.36 [−0.49, −0.26] | −0.50 [−0.81, −0.31] | −0.36 at ξ = 0 |

- The zero-lag correlation with h is near zero, with h_x it is strong: the terms are odd about the crest. The crest
  averages (fig 5) show it directly: ΔM_x and S are positive about 2 h_N in front of the crest (on the steep front)
  and negative about 2 h_N behind it; ΔT_w is the mirror image of ΔM_x. The peak of R(ξ, 0) with h at ξ ≈ +3 is
  the same statement: the term at x is set by the hump about 3 h_N downstream.
- The ΔM_x–ΔT_w cancellation holds at −0.98 (bursts) and at every lag (fig 1), so it is a property of the wave, not
  of one instant. Even their leftovers partly cancel (−0.36 to −0.50): what the local model misses in one it
  partly misses with the opposite sign in the other.

### 9.4 The current local state explains almost everything

Cross-fitted R² of the local model (5 inputs + Re, Ca, β):

| | S | ΔM_x | ΔT_w | ΔD_x |
|---|---|---|---|---|
| bursts, 13 cases | 0.83–0.995 | 0.96–1.00 | 0.97–1.00 | 0.88–0.99 |
| burst Re10 Ca0.01 | 0.51 | 0.99 | 0.99 | 0.99 |
| dense Re10, Re20, Re120 | 0.91–0.97 | 0.985–0.997 | 0.98–0.999 | 0.93–0.99 |
| dense Re40 Ca0.002 | 0.63 | 0.90 | 0.94 | 0.29 |

- ΔM_x and ΔT_w are almost exactly functions of the local state. S is lower because of the ∂ₜq noise and,
  in Re10 Ca0.01, the extraction (S_θ, trained on the 2D record, also reaches only 0.68 there).
- Dense Re40 Ca0.002 is the one run outside the training range (no burst case has Ca < 0.005), so its lower R² is
  extrapolation, not memory.

### 9.5 The leftover part is also carried with the waves

- e_S keeps 0.91 of its correlation at τ = 0.1 and 0.81 at τ = 0.5 along the ridge; e_Sθ (the trained closure's
  error) 0.95 and 0.85. About 10 % of the leftover decorrelates at once: the ∂ₜq noise.
- Window variance (bursts, median) shows which part a ±Δ window removes:

  | field | Δ = 0.05 | 0.1 | 0.25 | 0.49 |
  |---|---|---|---|---|
  | h | 1.00 | 1.00 | 0.99 | 0.96 |
  | S | 0.97 | 0.94 | 0.85 | 0.76 |
  | ΔM_x, ΔT_w | 1.00 | 0.99 | 0.96 | 0.86–0.87 |
  | e_S | 0.89 | 0.82 | 0.67 | 0.43 |
  | e_Sθ | 0.94 | 0.86 | 0.71 | 0.51 |

  The Δ = 0.49 window keeps 76 % of S but only 43 % of its leftover: it removes mostly the fast part (noise and
  short ripple structure), which is why it did not help training (§2).
- A leftover that persists along the ridge is not by itself memory: any fitting error of a function of the wave
  shape is a function of the wave shape too, and is carried along with it. The memory test decides.

### 9.6 The memory test: the history never helps

Out-of-fold R² of A (local), B (+ neighbours at x ± cτ) and D (B + history at t − τ). Gains:

| data | τ | gain_hist = D − B: S / ΔM_x / ΔT_w / ΔD_x | gain_nbr = B − A: S / ΔM_x / ΔT_w / ΔD_x |
|---|---|---|---|
| bursts | 0.02 | −0.003 / −0.002 / −0.002 / −0.002 | −0.002 / −0.001 / −0.001 / +0.002 |
| bursts | 0.05 | −0.003 / −0.002 / −0.003 / 0.000 | +0.005 / −0.001 / 0.000 / +0.004 |
| bursts | 0.1 | −0.004 / −0.002 / −0.001 / 0.000 | +0.005 / +0.001 / 0.000 / +0.002 |
| bursts | 0.25 | −0.005 / −0.003 / −0.003 / 0.000 | +0.007 / −0.002 / −0.001 / +0.005 |
| bursts | 0.5 | −0.006 / −0.005 / −0.004 / −0.001 | −0.006 / −0.010 / −0.009 / +0.006 |
| dense | 0.5 | −0.005 / −0.002 / −0.002 / −0.001 | +0.024 / 0.000 / −0.001 / +0.001 |
| dense | 1 | −0.005 / −0.002 / −0.003 / +0.001 | +0.023 / −0.001 / −0.002 / −0.001 |
| dense | 2 | −0.013 / −0.010 / −0.008 / −0.006 | +0.016 / −0.005 / −0.006 / −0.004 |

(Baseline R²_A: S 0.95, ΔM_x 0.98–0.99, ΔT_w 0.99, ΔD_x 0.99.)

- **gain_hist ≤ 0.001 everywhere**, for every target and lag from 0.02 to 2. The small negative values are the cost
  of extra inputs at fixed training effort; a real memory effect would be positive. The history of the flow adds
  nothing to what the current wave shape already gives.
- A wider spatial view helps S slightly (+0.005 on the bursts, +0.016–0.024 on the dense runs) and the separate
  terms not at all. That is a hint that neighbourhood inputs could help the lumped model a little; it is not
  memory.
- Noise level: differences of about ±0.01 in R² are within the run-to-run variation of this fitting, so the
  statement is "no gain within ±0.01".

### 9.7 What this means

- **For the closure:** an instantaneous, local closure S_θ(h, q, h_x, q_x, h_xx; Re, Ca, β) is supported by the data
  over 0.02 ≤ τ ≤ 2. The terms are slaved to the local wave shape, mostly to its slope, and their errors are too.
- **For the paper:** one paragraph and one figure (fig 1 or fig 5 with fig 4): "the closure terms move with the
  waves and are fixed by the local state (R² 0.96–1.00 for ΔM_x and ΔT_w); adding the state up to two time units
  earlier does not improve the prediction". This answers the referee question "why not a closure with memory?".
- **For the Δ study:** consistent with §2. A time window removes mainly the fast leftover, not structure the model
  could learn.
- **Limits:** ΔP_x pending its fix; τ > 1 rests on 4 dense runs, one outside the training range; the gains are
  measured with one network size and training budget.

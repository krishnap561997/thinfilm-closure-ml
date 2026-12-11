# The Δ study revisited, and space-time correlations of the closure terms (11 Dec 2026)

What we did on 11 Dec and why, with the math written out. Background: the lumped residual and the bursts are in
`2026-12-07-lumped-residual-burst-explainer.md` (§3 target, §4 windows, §8 bursts, §8.7 the Δ study). Code:
`scripts/burst/closure_xt.py`, job script `scripts/burst/run_closure_xt.sh` (commit 7369d32). Job 55251925 was
running when this was written; no results yet beyond the smoke test (§6).

**Contents**
1. Summary
2. What the Δ study did and did not show
3. Why look at space-time correlations
4. Will the closure terms just follow h and q?
5. The analysis
6. Implementation and the smoke test
7. How much data there is for each lag
8. Next steps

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

1. When job 55251925 ends: check the log
   (`structured_closure/logs/closure_xt_55251925.out`, grep `gate`, `local R²`, `memory`), then run
   `python scripts/burst/closure_xt.py figs`.
2. Read in this order: the gate (does the four-term sum still track S on all cases; is ΔD_x negligible everywhere),
   the ridge of h against the ridge of each term, the e_C ridges, the memory gains.
3. Add the results to this explainer and a line to the progress doc.
4. Depending on the results: longer bursts (§7); and for the paper, one paragraph on whether an instantaneous local
   closure is justified (a small gain_hist supports it).

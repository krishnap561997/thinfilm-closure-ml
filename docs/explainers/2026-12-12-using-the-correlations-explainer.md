# Using the space-time correlations to improve the lumped MLP (12 Dec 2026)

What the 11 Dec correlation study implies for the ML closure, and what we plan to try. Evidence:
`2026-12-11-closure-spacetime-correlations-explainer.md` §9. Plan with tasks, gates and costs:
`docs/plans/comoving-target-neighbourhood-plan.md`. Idea 1's gate has been run (§3.5: mixed, training not
pursued); Idea 2's a priori probe passed (§4.4); the stability-penalty check is next.

**Contents**
1. What we learned, in five lines
2. What to drop
3. Idea 1: average the target along the waves, not at a fixed point
4. Idea 2: a wider neighbourhood in x
5. Ideas 3 and 4 (not planned yet)
6. A note on ΔP_x

---

## 1. What we learned, in five lines

1. **No memory.** Adding the state up to 2 time units earlier never improves the prediction of S, ΔM_x or ΔT_w
   (R² change −0.013 to +0.001).
2. **Frozen patterns.** In the frame moving with the waves every term keeps its pattern (correlation 0.94–1.00 over
   0.5 time units on the bursts; ΔM_x and ΔT_w lose correlation over 2 time units exactly as h does).
3. **Slope, not height.** The terms correlate with h_x (±0.6–0.7), not with h (≈ 0); they sit on the steep front
   and the ripples ahead of the crest.
4. **Local.** The local state explains R² 0.96–1.00 of ΔM_x and ΔT_w and 0.83–0.995 of S.
5. **The unexplained part of S has a fast, noisy piece.** About 10 % of e_S decorrelates within 0.1 time units
   (∂ₜq noise). The rest is carried with the waves; it sits on the front and the ripples.

## 2. What to drop

- **History inputs or recurrent models** (LSTM, lagged states, neural ODE memory): point 1.
- **Fixed-point time windows** (the burst/window targets, 7–9 Dec): at Δ = 0.49 a window at fixed x keeps 76 % of
  S but only 43 % of e_S. It removes noise, but also real pattern, because the waves move through the window. That is
  why it gave no gain.

## 3. Idea 1: average the target along the waves, not at a fixed point

### 3.1 Why

The noise in S comes from ∂ₜq and decorrelates in about 0.1. The signal is a pattern that moves at speed c and
barely changes for 0.5 or more (point 2). A window at fixed x mixes different parts of the wave. A window that moves
with the wave sees the same part of the wave throughout, so it should average the noise away and keep the signal.

### 3.2 The target

Along the line X(s) = x₀ + c s, t = t₀ + s, the chain rule gives dq/ds = ∂ₜq + c ∂ₓq. Integrating the q-equation
∂ₜq = RHS_ROM − S along the line from s = −Δ to Δ:

$$Y^{c}_\Delta = \frac{1}{2\Delta}\int_{-\Delta}^{\Delta} S\,ds
 = \frac{1}{2\Delta}\int_{-\Delta}^{\Delta}\big[\mathrm{RHS}_{\mathrm{ROM}} + c\,\partial_x q\big]\,ds
 - \frac{q(X(\Delta),t_0+\Delta) - q(X(-\Delta),t_0-\Delta)}{2\Delta}.$$

- It is exact; no approximation is made in deriving it.
- Only the last term involves a time difference, and it is divided by 2Δ, not by dt. With dt ≈ 0.001–0.003 and
  2Δ = 0.5, its noise is 100–500 times smaller than in the one-step target.
- The model side is the same average of S_θ along the line, (1/2Δ) Σ_k w_k S_θ(u(X(s_k), t₀ + s_k)). Storing the
  inputs already interpolated along the line keeps the data layout of the existing window loss, so `train.py
  --target burst` can train on it unchanged.
- The fixed-x window of 7 Dec is the case c = 0.

### 3.3 What can go wrong

- **One c per case.** Large solitary waves travel faster than small ones, so with one c some waves drift through the
  window. The correlation study measures this: the ridge correlation at τ = 0.5 is 0.94 median but 0.60 in the
  worst case. If the gate fails, a local c(x, t) is the next step.
- **Fewer training cases.** Bursts exist only for the 14 training cases (the extended split has 25).
- **The old confound.** The earlier burst models also trained on different data (in-situ bursts against the 2D
  record). This time the plan includes a control: the one-step target on the same burst data.

### 3.4 How we decide

A cheap gate before any training (plan §A2): the co-moving window should keep ≥ 90 % of the variance of S but much
less of e_Sθ. Then 14 short training runs and the usual a posteriori tests (broadband, dense restarts, oracle,
uniform film / comb / OS).

### 3.5 Gate result (job 55423988, 12 Dec)

`scripts/burst/comoving_gate.py`: 10 bursts per training case and the 4 dense runs, on the training points (x > 50,
stride 8, G_0.5). For each Δ, the window is averaged at fixed x (c = 0, the 7 Dec window) and along the waves (c = the
case's wave speed). Output `$BASE/closure_xt/comoving_gate.csv`; log `structured_closure/logs/comoving_gate_55423988.out`.

Median over the 14 burst cases (fixed | moving):

| Δ | S variance kept | e_Sθ variance kept | corr(Y, line average of S₁) | NRMSE of S_θ against Y |
|---|---|---|---|---|
| 0.1 | 0.98 \| 0.97 | 0.91 \| 0.87 | 1.000 \| 0.990 | 0.246 \| 0.252 |
| 0.25 | 0.92 \| 0.96 | 0.72 \| 0.87 | 1.000 \| 0.991 | 0.233 \| 0.255 |
| 0.49 | 0.78 \| 0.95 | 0.46 \| 0.84 | 1.000 \| 0.991 | 0.205 \| 0.254 |

(NRMSE of S_θ against the one-step S₁ on the same runs: 0.262.)

Dense runs, Δ = 0.49 (fixed | moving), and the model's NRMSE against S₁:

| run | S kept | e_Sθ kept | NRMSE against Y | against S₁ |
|---|---|---|---|---|
| Re10 Ca0.01 β45 | 0.44 \| 0.94 | 0.42 \| 0.92 | 0.567 \| 0.462 | 0.573 |
| Re20 Ca0.01 β45 (held-out) | 0.60 \| 0.94 | 0.37 \| 0.87 | 0.299 \| 0.289 | 0.382 |
| Re40 Ca0.002 β45 | 0.89 \| 0.99 | 0.46 \| 0.92 | 0.361 \| 0.447 | 0.501 |
| Re120 Ca0.01 β45 (held-out) | 0.84 \| 0.97 | 0.59 \| 0.88 | 0.134 \| 0.181 | 0.160 |

Against the gate:
- **Pattern kept: pass.** The moving window keeps 94–99 % of S (91–99 % even at Δ = 1, where the fixed window keeps
  17–74 %). One wave speed per case is good enough.
- **Noise removed selectively: fail.** It removes ~5 % of the variance of S and ~16 % of the model error. The model
  error is mostly systematic and travels with the waves (11 Dec §9.5), so a window cannot remove it. The noise in
  the one-step target is small next to that error, and a network fitted to many samples already averages unbiased
  noise.
- **Consistency: pass** (corr 0.990–0.999; the small loss is interpolation along the line).
- **Held-out dense: mixed.** Re20 0.382 → 0.289, Re120 β45 0.160 → 0.181.

The gain is in the low-We, noisy or extraction-limited cases (dense Re10 Ca0.01 0.573 → 0.462). The fixed window's
lower error numbers are misleading: it also removes 22–56 % of S.

**Decision:** the 14-run training sweep (plan §A3) is not run. Optional: two runs (the one-step control on the burst
data and the moving window at Δ = 0.25, seed 0) if a direct answer is wanted; expect at most a gain at low We. The
lever is the systematic error on the fronts and ripples: Idea 2 (next) and Idea 3.

## 4. Idea 2: a wider neighbourhood in x

### 4.1 Why

In the memory test, adding the state at x ± cτ (a neighbourhood ~0.5–1 h_N wide) raised R² for S by +0.005 on
the bursts and by +0.016–0.024 on the dense runs. The terms also correlate most strongly with the wave shape about
3 h_N downstream (§9.3 of the 11 Dec explainer). The current inputs are pointwise: h, q and Gaussian derivatives at
σ 0.5.

### 4.2 Variants

- **Multi-scale:** h_x, q_x, h_xx also at a wider σ (1.5). The ROM already has the operator; one more call.
- **Offsets:** h and q at x ± 1, 2, 3 h_N (integer shifts on the ROM grid).

The flat-film exactness carries over: subtract N at the flat state with every offset value equal to h (and h³ for
q) and every derivative zero. The OS penalty needs the linearisation of the new inputs: an offset a gives a factor
e^{ika}, a Gaussian derivative at σ gives ik e^{−k²σ²/2}.

### 4.3 Why only a probe first

The evidence is a small a priori gain, for S only. The older neighbour-stencil MLP for the ΔC targets
(`docs/results/dpx-closure.md`) brought no clear gain either. Changing the ROM (C++ FlatMLPClosure, export, OS
linearisation, safeguard) costs one to two days. So the plan trains the variants a priori first (12 short runs) and
touches the ROM only if the gain is several times the seed spread.

### 4.4 Probe result (job 55429987, 12 Dec)

`ml/structured_closure/nbr_probe.py`: the lumped flat-film-exact MLP (64 × 2, tanh; same subtraction, weighting,
optimiser and 100 epochs as `train.py --model mlp --target lumped`), **without the OS penalty** for every variant,
trained on the 15 development cases and scored on the 7 held-out cases against the 2D-record lumped target. All
variants use the same 4.6 M training and 2.2 M held-out points. The wider derivatives use σ = 1.0 (cached) instead of
the planned 1.5. Results: `$BASE/runs_nbr/<variant>_seed<s>/metrics.json`; `nbr_probe.py --summary`.

| variant | inputs | held-out NRMSE (mean ± sd, 3 seeds) | training NRMSE |
|---|---|---|---|
| base | h, q, h_x, q_x, h_xx (σ 0.5) + Re, Ca, β | 0.327 ± 0.012 | 0.187 |
| ms | + h_x, q_x, h_xx at σ 1.0 | 0.297 ± 0.022 | 0.149 |
| off | + h, q at x ± 1, ± 2, ± 3 h_N | 0.298 ± 0.038 | 0.145 |
| **both** | ms + off | **0.258 ± 0.008** | 0.145 |

Per held-out case (seed mean, base → both): Re20 0.47 → 0.38; Re40 Ca0.04 0.33 → 0.20; Re80 Ca0.005 β6.4
0.85 → 0.79; Re80 β90 0.14 → 0.081; Re120 β45 0.13 → 0.074; Re120 Ca0.02 β90 0.15 → 0.13; Re200 β6.4
0.21 → 0.17.

- **Gate passed.** "both" lowers the held-out error by 0.069, about 6× the base's seed spread (gate: 3×), and
  improves every held-out case. In R² terms about 0.89 → 0.93.
- **It is information, not luck.** The training error falls just as clearly (0.187 → 0.145, tiny spread). The two
  kinds of input add to each other: each alone gives about −0.03 with a large spread.
- **Caveats.** (1) No OS penalty: this base (0.327) is worse than the current OS-trained lumped model (0.289), so
  the gain must be re-measured with the penalty on. (2) A priori only, against the noisy 2D-record target. (3) Three
  seeds.

**Next (plan B2, step 1):** the linearisation of the new inputs in the OS penalty, then base and "both" retrained
with λ_lin = 10 (3 seeds each). Only if the gain holds: the ROM implementation and the a posteriori tests.

### 4.5 With the OS penalty (job 55433409, 12 Dec)

**The linearisation.** For the OS penalty, the closure's linear response to a normal mode δh e^{i(kx−ωt)} is now
written for any input. An input at offset a contributes e^{ika}. A derivative at width σ contributes its Gaussian
factor G_σ(k) = e^{−k²σ²/2}. The long-wave coefficients (a, b, c in the drift D) are summed over all inputs. The
derivatives of the network at the flat state come from autograd, with the flat-film subtraction included. For the 8
base inputs this gives the same penalty as `train.py`: 2.0514974594e-01 both ways, relative difference 4e-15
(`nbr_probe.py --selftest`). The penalty uses the same OS points as `train.py`: every case in
`os_dispersion.json` whose parameters are not held out.

| variant (λ_lin = 10) | held-out NRMSE (3 seeds) | training NRMSE | final OS loss |
|---|---|---|---|
| base | 0.288 ± 0.006 | 0.192 | 3.2e-4 |
| both | **0.242 ± 0.009** | 0.151 | 4.2e-5 |

| held-out case (seed mean) | base L10 | both L10 |
|---|---|---|
| Re20 Ca0.01 β45 | 0.361 | 0.331 |
| Re40 Ca0.04 β45 | 0.244 | 0.152 |
| Re80 Ca0.005 β6.4 | 0.815 | 0.786 |
| Re80 Ca0.01 β90 | 0.117 | 0.069 |
| Re120 Ca0.01 β45 | 0.124 | 0.068 |
| Re120 Ca0.02 β90 | 0.152 | 0.119 |
| Re200 Ca0.01 β6.4 | 0.204 | 0.167 |

- **The probe reproduces production.** Base with the penalty (0.288) matches the current lumped OS model (0.289).
- **The gain holds.** With the penalty the neighbourhood lowers held-out error by 0.046 (16%, about 5 times the
  spread between seeds). Without the penalty it was 0.069, but the penalty alone already brings base from 0.327 to
  0.288. It also helps "both" (0.258 → 0.242).
- **Every held-out case improves.** The largest gains are on the β45 cases and Re80 β90. Re80 Ca0.005 β6.4 stays
  poor (0.79), as for every model.
- **The extra inputs make the dispersion constraint no harder to meet.** The final OS loss of "both" is about 7
  times lower than for base.
- **Caveat:** still a priori. Next: the ROM implementation and the a posteriori tests
  (`docs/plans/nbr-inputs-rom-plan.md`).

### 4.6 q_xx as an extra input (job 55452510, 12 Dec)

**Why.** The extended linear fit (`docs/results/orr-sommerfeld.md`, "Extended fit: q_xx and h_xxx") showed that a
q_xx term in the closure's linear part fixes the short-wave OS fit: 84 of 85 cases under 10% growth error over the
full band, against 52 without it. h_xxx was ruled out, because it cancels up to 130% of capillarity.

**What.** Two new input variants:
- `train.py --nbr qxx`: the 8 base inputs plus q_xx at the local σ 0.5, from cache v2 with the zero-sum c0
  correction (`data.load_qxx`);
- `--nbr both_qxx`: q_xx plus the "both" neighbourhood inputs.

In the OS penalty, q_xx contributes −ω k² G_σ(k) to the linear response (`losses.disp_general`). This term matches
the extended-fit polynomial.

**Runs.** `SWEEP=qxx`: lumped target, σ 0.5, λ_lin = 10, seeds 0–2 for each variant. The settings otherwise equal
those of base and "both".

| variant (λ_lin = 10, 3 seeds) | held-out NRMSE | training NRMSE | final OS loss | held-out k_i error mean / max |
|---|---|---|---|---|
| base | 0.290 ± 0.003 | 0.193 | 3.2e-4 | 0.078 / 0.155 |
| base + q_xx | 0.290 ± 0.015 | 0.191 | 1.3e-4 | 0.053 / 0.108 |
| both | **0.248 ± 0.009** | 0.151 | 4.0e-5 | **0.036** / 0.100 |
| both + q_xx | 0.262 ± 0.011 | 0.151 | 4.5e-5 | 0.047 / 0.142 |

| held-out case (seed mean NRMSE / k_i error) | base | base + q_xx | both | both + q_xx |
|---|---|---|---|---|
| Re20 Ca0.01 β45 | 0.345 / 0.029 | 0.335 / 0.024 | 0.327 / 0.013 | 0.337 / 0.015 |
| Re40 Ca0.04 β45 | 0.235 / 0.033 | 0.233 / 0.031 | 0.165 / 0.025 | 0.195 / 0.020 |
| Re80 Ca0.005 β6.4 | 0.851 / 0.055 | 0.871 / 0.042 | 0.798 / 0.033 | 0.805 / 0.033 |
| Re80 Ca0.01 β90 | 0.119 / 0.048 | 0.116 / 0.029 | 0.075 / 0.014 | 0.079 / 0.015 |
| Re120 Ca0.01 β45 | 0.124 / 0.108 | 0.117 / 0.061 | 0.073 / 0.020 | 0.084 / 0.026 |
| Re120 Ca0.02 β90 | 0.147 / 0.137 | 0.147 / 0.101 | 0.119 / 0.079 | 0.125 / 0.142 |
| Re200 Ca0.01 β6.4 | 0.208 / 0.134 | 0.213 / 0.082 | 0.176 / 0.067 | 0.212 / 0.079 |

**On the base model, q_xx gives only the predicted linear gain:**
- The OS loss is 2.5 times lower, and the held-out growth error is about a third lower.
- The held-out NRMSE does not change. The seed spread grows from 0.003 to 0.015.

**On top of "both", q_xx is redundant:**
- The held-out NRMSE gets worse, 0.248 → 0.262, worse in 7 of 7 cases, and the OS loss does not fall.
- The likely reason: the offset inputs enter the linear response with factors e^{ika}, so they already give the
  short-wave freedom that q_xx would add.
- "both" alone fits OS better (growth error 0.036) than base + q_xx (0.053).

**Decision:** q_xx is not ported to the ROM. `export_mlp.py` refuses q_xx models, and the variants stay in the code
as a documented negative result. The neighbourhood plan (`docs/plans/nbr-inputs-rom-plan.md`, S2–S5) continues
with "both".

### 4.7 "both" in the ROM: implementation, checks and first a posteriori results (12 Dec)

**Training and export (plan S1–S2).** `train.py --nbr both` (λ_lin 10, development split, 3 seeds,
`mlp_lumped_nbrboth_s0.5_L10_seed{0,1,2}`) gives held-out NRMSE 0.240 / 0.246 / 0.257 (0.248 ± 0.009), against
0.290 ± 0.003 for production seeds 0–2. `train.py --nbr none` reproduces the production seed 0 to four digits (0.2889).
`export_mlp.py` writes the 23 input names and the keys `sigma2`, `offsets`. `safeguard.py` adds the σ 1 clip ranges.
Offset h and q use `clip_h` / `clip_dq`, and the envelope and fade stay on the local (h, q).

**C++ (plan S3).** FlatMLPClosure computes the σ 1 derivatives with `gauss_deriv_hN` and the offset h, q by linear
interpolation. Where x + a falls outside the interior, the index is clamped to the first or last interior cell. The
N0 table is unchanged, since the flat reference still depends only on the local h. Checks
(`scripts/structured-closure/flatmlp_check.py`, tool `tools/flatmlp_check`, 3 ROM states):

| check | result |
|---|---|
| C++ vs numpy replica, plain and `_sg2`, "both" and base | max difference 5e-14 to 9e-14 of rms S |
| C++ vs PyTorch | about 1e-8 (12 digits in the export) |
| waves amplified 3× (5.5% of cells clamped) | 2e-14 |
| production config, old vs new binary, 2 time units | h, q bit-identical |
| cost | 0.096 vs 0.079 s per step (+21%) |

**ROM tests (plan S4, job 55452081, `_sg2`).** The uniform film stays exact (max|h − 1| = 0 at t = 100, all
seeds). Comb growth error against OS, median / max over 3 seeds:

| comb | "both" | Lavalle |
|---|---|---|
| Re 20 | 0.008–0.009 / 0.017–0.022 | 0.027 / 0.097 |
| Re 120 | 0.008–0.020 / 0.052–0.097 | 0.25–0.34 / 0.39–0.41 |
| Re 200 | 0.012–0.031 / 0.069–0.116 | 0.40–0.44 / 0.52–0.53 |

The ROM also follows the model's own linearisation (median 0.006–0.015), so the OS penalty works through the
offset inputs.

**Oracle** (Re120 Ca0.01 β45, 100 time units; h error relative to the DNS wave amplitude, mean of 3 seeds; "both" at
`_sg2`, production plain, where the safeguard is inactive on these states):

| model | t = 5 | t = 20 | t = 100 | mean over 0–100 |
|---|---|---|---|---|
| production | 0.11 | 0.40 | 1.09 | 0.69 (seeds 0.46–0.80) |
| "both" | 0.14 | 0.49 | 1.14 | 0.76 (seeds 0.43–1.01) |
| Lavalle | 0.54 | 0.59 | 1.07 | 0.69 |

**Dense restarts** (job 55456986, plain configs; h error relative to the DNS wave amplitude, mean of 3 seeds,
production / "both"):

| case | t = 2 | t = 5 | t = 10 |
|---|---|---|---|
| Re20 Ca0.01 β45 (held out) | 0.041 / **0.026** | 0.095 / **0.067** | 0.154 / **0.127** |
| Re120 Ca0.01 β45 (held out) | 0.055 / 0.059 | 0.136 / 0.238 | 0.273 / 0.474 |
| Re40 Ca0.002 β45 (extended, not trained on) | 0.017 / 0.043 | 0.051 / 0.101 | 0.106 / 0.165 |

- **Re 20:** "both" is better at every time.
- **Re 120:** "both" is fine to t = 2, then the crests grow too tall. ROM max h reaches 2.3–2.9 against about 1.9–2.0
  in the DNS, while production stays at 1.84–1.95. The oracle runs are at the same parameters and show the same
  trend.
- **Re40 Ca0.002:** "both" is about 2.5× worse from t = 0.5. *Correction (12 Dec):* this is not a training case. It
  is one of the extended cases (We 0.08), outside both models' 15-case training split. A priori both models are poor
  there: NRMSE 0.830 for production seed 0, 0.837 for "both" seed 0. The gap is therefore in how the two models
  extrapolate.
- **Interpolation mismatch: ruled out** (`scripts/structured-closure/offset_interp_check.py`). Training points are
  8 DNS cells (0.39 h_N) apart, so training interpolates the offsets linearly over 2.56, 5.12 and 7.68 points. In the
  ROM (dx 0.2) they fall exactly on cells. We evaluated "both" seed 0 on the training points twice: with the training
  offsets, and with offsets from the full-resolution DNS (what the ROM sees). The offset values differ by only
  0.1–2% of std h. NRMSE is unchanged (±2%) on most of the 22 cases: Re120 β45 0.068 → 0.067, Re120 β90
  0.116 → 0.118, Re40 Ca0.002 0.837 → 0.837. The largest rises are +14–15% on Re10 and Re40 at Ca0.1, both training
  cases. So the Re120 crest overshoot is not an a priori input mismatch. It more likely builds up through feedback
  from the neighbourhood inputs during the rollout (not tested).

**Reading so far:** the a priori gain (−15% NRMSE) carries over at Re 20 and reverses at Re 120 and at low We. The
7-case broadband runs (job 55456985) decide plan S5: not adopted (§4.9).

### 4.8 Side check: does the OS penalty help a posteriori? (broadband, 12 Dec)

The penalty is part of every model above, so we checked that it pays off in the ROM, not only a priori. We used
broadband runs already on disk (7 held-out cases, t_end 2000, `broadband_table.py`) and computed no new runs. The
metric is the PDF distance on h: the Wasserstein distance between ROM and DNS h PDFs, divided by the DNS std.

**Lumped s0.5 models, `_sg2` safeguard, 5 seeds each.** All 70 runs reach t_end; none crash. Seed means:

| | Re20 | Re40 | Re80b6 | Re80b90 | Re120b45 | Re120b90 | Re200b6 | mean |
|---|---|---|---|---|---|---|---|---|
| Lavalle | 0.136 | 0.195 | 0.106 | 0.316 | 0.293 | 0.277 | 0.291 | 0.230 |
| λ_lin 10 (production) | **0.035** | **0.093** | 0.159 | **0.115** | **0.088** | **0.216** | 0.144 | **0.121** |
| λ_lin 0 | 0.148 | 0.333 | **0.127** | 0.387 | 0.191 | 0.363 | **0.078** | 0.232 |

- **The penalty halves the a posteriori error** (0.121 against 0.232) and wins 5 of 7 cases. Every λ_lin 10 seed
  (means 0.081–0.203) beats every λ_lin 0 seed (0.165–0.322).
- **Without the penalty the model is no better than Lavalle** on average (0.232 against 0.230). Single cases are
  erratic (0.55–0.84 at Re80 β90 and Re120 β90).
- **λ_lin 0 wins only the two β 6.4 cases** (Re80 Ca0.005, Re200).
- **An older result pointed the other way.** The older s0.25 non-lumped single seed (job 54653955) had λ_lin 0
  ahead on the 6 cases it survived (0.093 against 0.145). But it crashed on Re40 Ca0.04, plain and safeguarded,
  because its waves overgrew. Across 5 seeds of the lumped models that apparent advantage disappears.

**Reading:** the OS penalty improves the ROM's accuracy as well as its robustness. Keep λ_lin = 10.

### 4.9 "both" on broadband: all 21 runs (job 55456985, 12 Dec)

7 held-out cases, t_end 2000, `_sg2` safeguard, 3 seeds. The metric is the PDF distance on h (as in §4.8),
compared seed by seed against production seeds 0–2. All 21 runs reached t_end; none crashed or drained.

| seed | Re20 | Re40 | Re80b6 | Re80b90 | Re120b45 | Re120b90 | Re200b6 | mean |
|---|---|---|---|---|---|---|---|---|
| production 0 | 0.015 | 0.043 | 0.070 | 0.098 | 0.048 | 0.115 | 0.179 | 0.081 |
| production 1 | 0.043 | 0.127 | 0.250 | 0.060 | 0.135 | 0.651 | 0.154 | 0.203 |
| production 2 | 0.042 | 0.080 | 0.202 | 0.265 | 0.067 | 0.117 | 0.089 | 0.123 |
| both 0 | 0.060 | 0.153 | 0.094 | 0.083 | 0.063 | 0.141 | 0.390 | 0.141 |
| both 1 | 0.049 | 0.078 | 0.066 | 0.161 | 0.101 | 0.474 | 0.053 | 0.140 |
| both 2 | 0.054 | 0.171 | 0.091 | 0.183 | 0.072 | 0.653 | 0.501 | 0.246 |
| **seed mean, production** | **0.033** | **0.083** | 0.174 | **0.141** | 0.083 | **0.294** | **0.141** | **0.136** |
| **seed mean, both** | 0.054 | 0.134 | **0.084** | 0.142 | **0.079** | 0.423 | 0.315 | 0.176 |

- **"both" is worse overall.** Its seed-mean error is 0.176 against 0.136 (+29%), and it wins 8 of 21 matched
  (seed, case) pairs. The medians are level (0.094 against 0.098).
- **It is lower on only 2 of 7 cases.** It clearly wins Re80 β6.4 (0.084 against 0.174). Re120 β45 is a tie
  (0.079 against 0.083), and so is Re80 β90 (0.142 against 0.141).
- **It is not consistent across seeds.** Pairs won per seed: 1, 5 and 2 of 7. Against production seed 0 (the best
  seed) it is worse on 6 of 7 cases.
- **Some cases fail badly.** At Re200 β6.4, seeds 0 and 2 give 0.39 and 0.50 against 0.18 and 0.09, and seed 2's
  crests are 18% too tall. At Re120 β90, seed 2 gives 0.65 against 0.12. Both fit the crest overshoot seen in the
  dense restarts at Re 120 (§4.7).
- **Re20 is worse on broadband** (0.054 against 0.033), although the short dense restarts favoured "both" there.
  Short-time accuracy does not predict long-time statistics.

**Plan S5 decision: "both" is not adopted.** It fails the rule (lower seed-mean error on most cases): it is lower on
2 of 7 cases and higher on average by 29%. Production (`mlp_lumped_s0.5_L10`, `_sg2`) stays the paper-1 model. The
a priori gain of the neighbourhood inputs (−15% NRMSE, §4.5) does not survive the rollout. The interpolation
mismatch is ruled out (§4.7). Feedback from the neighbourhood inputs that grows crests is the remaining explanation;
it is untested.

## 5. Ideas 3 and 4 (not planned yet)

- **Train where the errors are.** The model error is carried with the waves and sits on the front and the ripples
  (fig 5 of 11 Dec). An error that travels with a wave builds up a posteriori. Options: weight the loss or the
  sampling by |h_x| or by the ripple region; add h_xxx as an input. The crest-conditioned error is also a sharper
  diagnostic than global NRMSE. A small change, best tried after Idea 1.
- **Cover more of the parameter space.** The closure is a function of the local state, so accuracy depends on which
  states the training data contains, not on how finely time is sampled. The burst-trained local model drops to
  R² 0.63 on the dense Ca 0.002 run, outside the burst cases' range. New (Re, Ca, β, wavenumber) DNS, e.g. the
  periodic runs proposed for validation (argument doc, decision 5), would also be good training data. Long lead
  time.

## 6. A note on ΔP_x

The in-situ ΔP_x of `closure_xt.py` fails the budget in about half the cases (11 Dec §9.1). It does not affect
Ideas 1–2, which use the lumped S. On the cause: the I_p formula is the same as the 2D-record pipeline's. But
`docs/results/dpx-closure.md` already found that a ΔP_x built with Savitzky–Golay h_xxx is mostly short-wave noise
amplified by 1/We, which is why the pipeline moved to `delta_Px_ML_v2` (Gaussian derivatives, exact curvature).
`closure_xt.py` uses the Savitzky–Golay h_xxx (through `closure_set`). That is the likeliest cause, to be checked
against the 2D snapshots of the bursts before rerunning.

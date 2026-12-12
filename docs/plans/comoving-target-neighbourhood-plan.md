# Co-moving window target and neighbourhood inputs for the lumped MLP

Status: **proposed 12 Dec 2026, not started.** Reasoning: `docs/explainers/2026-12-12-using-the-correlations-explainer.md`.
Evidence: `docs/explainers/2026-12-11-closure-spacetime-correlations-explainer.md` §9.

## 1. Goal

Beat the current lumped model (`mlp_lumped_s0.5_L10`, broadband `_sg2` PDF distance: seed 0 0.081, seed mean
0.121 ± 0.049) a posteriori, with two changes the correlation study points to:

- **A (target):** a lumped target averaged along the line x = x₀ + c s, s ∈ [t − Δ, t + Δ], which follows the waves.
  The ∂ₜq noise is averaged out while the wave-bound pattern is kept. A fixed-x window did not help because it also
  removes the pattern.
- **B (inputs):** information from a wider neighbourhood in x than the five local inputs: a second, wider
  derivative scale, or h and q at a few offsets.

Both keep the closure instantaneous (no history inputs; the memory test found none worth having).

**Success:** a mean broadband PDF distance over 3 seeds below the lumped seed mean by more than one seed standard
deviation, or a clear gain on the dense restarts and the oracle with the broadband no worse. In both cases: no new
crashes, and the uniform-film, comb and OS results unchanged.

## 2. Part A: the co-moving window target

### A1. Target (new builder, `pipeline/burst/build_comoving_targets.py`)

For each burst and each centre time t₀ with t₀ ± Δ inside the burst, per training point x₀:

$$Y^{c}_\Delta(x_0,t_0) = \frac{1}{2\Delta}\int_{-\Delta}^{\Delta}\big[\mathrm{RHS}_{\mathrm{ROM}} + c\,\partial_x q\big](x_0+cs,\,t_0+s)\,ds
  - \frac{q(x_0+c\Delta,\,t_0+\Delta) - q(x_0-c\Delta,\,t_0-\Delta)}{2\Delta},$$

which equals (1/2Δ)∫S ds along the line, because dq/ds = ∂ₜq + c∂ₓq there. Every term but the end-point
difference is free of ∂ₜ. That difference is divided by 2Δ instead of dt, so its noise is ~2Δ/dt times smaller.
Model side: (1/2Δ) Σ_k w_k S_θ(u(x₀ + c s_k, t₀ + s_k)).

- **Grid:** ROM grid, filtered with G_0.5 as the lumped target. Values off the grid are found by linear
  interpolation in x, and the inputs are interpolated the same way.
- **Data layout:** write the inputs already shifted along the line, so the arrays keep the layout of
  `build_window_targets` (nb, nk, nx). `train.py --target burst` can then read them with a new `--burst_tag`
  instead of a new loss.
- **c:** one value per case, the wave speed from `closure_xt` (1.55–2.95). A local c(x, t), from the local
  cross-correlation, is an option if the gate fails because waves of different sizes travel at different speeds.
- **Δ:** 0.1, 0.25, 0.49. Δ was never swept in training before.

### A2. Gate (cheap, before any training)

On the burst data and the 4 dense runs (reuse `closure_xt` fields, a `comoving` subcommand or a small script):

| check | wanted |
|---|---|
| variance of S kept by the co-moving window | ≥ 0.9 at Δ = 0.49 (fixed-x window: 0.76) |
| variance of e_Sθ = S − S_θ kept | well below the S value (fixed-x: 0.51), i.e. mostly noise removed |
| corr(Y^c_Δ, co-moving average of S₁) | ≈ 1 (as the fixed-x window, §8.7 of the 7 Dec explainer) |
| held-out dense Re20, Re120 β45: NRMSE of the current lumped model against Y^c_Δ | lower than against S₁ |

The last row also gives a cleaner held-out a priori metric than the 2D-record target, for Part B as well.

If the S variance kept is < 0.85 at Δ = 0.25, stop here: the pattern is not frozen enough with one c per case. Try
a local c(x, t) once, then report.

### A3. Training (`run_sweep.sh`, new `SWEEP=comoving`, GPU, one array `%2`)

| run | data | loss | purpose |
|---|---|---|---|
| control | in-situ bursts | one-step S₁ only (λ_win = 0) | same data as the window runs: fixes the old burst-vs-2D-record confound |
| comoving Δ 0.1 / 0.25 / 0.49 | in-situ bursts | co-moving window, λ₁ = 0 | the new target alone |
| comoving best Δ + λ₁ 0.1 | in-situ bursts | window + one-step | as the old burst models |

σ 0.5, λ_lin 10 (OS), seeds 0–2 for the control and the best co-moving setting, seed 0 for the Δ scan.
About 14 runs × 3.5 min.

### A4. Evaluation

- **A priori:** held-out cases against the 2D-record lumped target (as before, noisy) and the held-out dense runs
  against Y^c_Δ (A2).
- **A posteriori:** broadband `_sg2`, 7 held-out cases (`broadband.py`, CPU on bala1s-b), plus dense restarts and
  the oracle; uniform-film, comb and OS (`rom_tests.py`). Export with `export_mlp.py` and the safeguard as for
  `_sg2`.
- **Decision:** keep the co-moving target if it meets §1 against the control and against the 2D-record lumped
  seeds.

## 3. Part B: neighbourhood inputs

The evidence is weak: a priori gains of +0.005 (bursts) to +0.024 (dense) in R² for S, none for the separate
terms. The old neighbour-stencil MLP (`docs/results/dpx-closure.md`, half-width 0.88 h_N) was for the ΔC targets
and did not help ΔP_x. So B starts with an a priori probe; the ROM is changed only if the probe passes.

### B1. A priori probe (no ROM change)

Train the flat MLP on the lumped target (2D record; the co-moving target too if A passes) with:

| variant | extra inputs |
|---|---|
| base | h, q, h_x, q_x, h_xx at σ 0.5 (current) |
| multi-scale | + h_x, q_x, h_xx at σ 1.5 |
| offsets | + h, q at x ± 1, ± 2, ± 3 h_N (ROM-grid shifts of 5, 10, 15 cells) |
| both | multi-scale + offsets |

The flat-film reference must stay exact: N(state) − N(flat), with the flat state h at every offset, h³ for q, and
zero derivatives.

Metric: held-out NRMSE, seeds 0–2 per variant (12 runs). **Gate:** a gain larger than 3× the seed spread of the
base (seeds 0/1 differ by 0.001 at σ 0.5) and, if A passed, the same sign against Y^c_Δ on the dense runs.

### B2. If the probe passes: ROM and constraints

- **`train.py` / `data.py`:** the new inputs. **OS penalty (`losses.py`):** the linearisation of an offset input
  is e^{ika} δh; that of a σ-derivative is ik e^{−k²σ²/2} δh (as now, with the second σ).
- **`export_mlp.py`:** the input list and the offsets/σ in the closure file.
- **`rom/lavalle-cpp` FlatMLPClosure:** compute the extra inputs (integer-cell shifts with clamped ends; a second
  `gauss_deriv_hN` call). Check C++ against Python S on a snapshot (machine precision), then uniform film, comb, OS.
- **Safeguard:** the q-band envelope stays on the local (h, q). Clamp the extra inputs to their training ranges as
  the others.
- **Evaluation:** as A4.

## 4. Order, cost and limits

1. A1 + A2 (one CPU job, < 1 h) → decision.
2. B1 (12 GPU runs, ~45 min as an array `%2`), in parallel with A3.
3. A4 for the survivors of A3 (broadband ~21 runs on bala1s-b).
4. B2 only if B1 passes; ROM work ~1–2 days.

GPU: at most 2 jobs at a time (arrays `%2`). CPU on bala1s ≤ 64; broadband on bala1s-b.

**Limits:** bursts exist for the 14 training cases only, so A trains on 14 cases, against 25 in the extended
split. If A wins on the 14 cases, the extended cases need bursts (`setup_burst_runs.py`, ~0.5–1 CPU-h each) before
the final model. The broadband seed spread (± 0.049) is large; decisions use seed means.

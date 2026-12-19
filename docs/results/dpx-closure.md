# ΔP_x with the stencil MLP (validation data)

Can a neighbour-stencil MLP predict the pressure-gradient correction ΔP_x as well as ΔM_x and ΔT_w? On validation data it cannot: pooled R² is 0.70 for ΔP_x against 0.99 for the other two, and it is about 0 in three cases. This write-up has no figures; the numbers come from `metrics.csv` of the run below.

## Setup

- **Model:** `ml/thinfilm_mlp`, neighbour-stencil MLP, 4 hidden layers × 64, half-window J = 6 with stride 3 (half-width 0.88 h_N), trained on all four corrections (ΔD_x, ΔM_x, ΔP_x, ΔT_w) for 100 epochs, seed 42. Run: `$THINFILM_STORE/codes/ml-models/thinfilm_mlp/runs/sweep_01/corrections_j6_s3/`.
- **Data:** the validation split of the 20 development cases (`eval_val/metrics.csv`, from `evaluate.py --split val`). This is not held-out data. R² and NRMSE (RMSE / std of the truth) are per case.

## Results

Pooled: ΔP_x R² 0.704, NRMSE 0.544; case average R² 0.626, NRMSE 0.563. For comparison, pooled R² is 0.992 (ΔM_x), 0.993 (ΔT_w) and 0.978 (ΔD_x).

| Case | Re | Ca | β | We | R² ΔP_x | NRMSE ΔP_x | R² ΔM_x | R² ΔT_w |
|---|---|---|---|---|---|---|---|---|
| Re40 Ca0.002 β45 | 40 | 0.002 | 45 | 0.08 | 0.007 | 0.996 | 0.991 | 0.978 |
| Re10 Ca0.005 β45 | 10 | 0.005 | 45 | 0.05 | 0.001 | 1.000 | 0.954 | 0.954 |
| Re80 Ca0.005 β45 | 80 | 0.005 | 45 | 0.4 | 0.672 | 0.572 | 0.997 | 0.997 |
| Re120 Ca0.005 β45 | 120 | 0.005 | 45 | 0.6 | 0.706 | 0.542 | 0.997 | 0.998 |
| Re120 Ca0.005 β90 | 120 | 0.005 | 90 | 0.6 | 0.528 | 0.687 | 0.998 | 0.998 |
| Re200 Ca0.005 β6.4 | 200 | 0.005 | 6.4 | 1 | 0.481 | 0.720 | 0.978 | 0.988 |
| Re10 Ca0.01 β45 | 10 | 0.01 | 45 | 0.1 | 0.029 | 0.986 | 0.979 | 0.988 |
| Re40 Ca0.01 β90 | 40 | 0.01 | 90 | 0.4 | 0.731 | 0.518 | 0.998 | 0.998 |
| Re50 Ca0.01 β45 | 50 | 0.01 | 45 | 0.5 | 0.679 | 0.567 | 0.997 | 0.998 |
| Re80 Ca0.01 β45 | 80 | 0.01 | 45 | 0.8 | 0.468 | 0.729 | 0.988 | 0.992 |
| Re120 Ca0.01 β6.4 | 120 | 0.01 | 6.4 | 1.2 | 0.716 | 0.533 | 0.987 | 0.991 |
| Re120 Ca0.01 β90 | 120 | 0.01 | 90 | 1.2 | 0.816 | 0.429 | 0.996 | 0.997 |
| Re200 Ca0.01 β45 | 200 | 0.01 | 45 | 2 | 0.729 | 0.521 | 0.990 | 0.992 |
| Re40 Ca0.02 β6.4 | 40 | 0.02 | 6.4 | 0.8 | 0.621 | 0.616 | 0.981 | 0.989 |
| Re80 Ca0.02 β45 | 80 | 0.02 | 45 | 1.6 | 0.924 | 0.276 | 0.996 | 0.997 |
| Re200 Ca0.02 β6.4 | 200 | 0.02 | 6.4 | 4 | 0.837 | 0.404 | 0.972 | 0.985 |
| Re20 Ca0.06 β90 | 20 | 0.06 | 90 | 1.2 | 0.950 | 0.224 | 0.987 | 0.990 |
| Re10 Ca0.1 β45 | 10 | 0.1 | 45 | 1 | 0.983 | 0.132 | 0.993 | 0.996 |
| Re40 Ca0.1 β45 | 40 | 0.1 | 45 | 4 | 0.927 | 0.269 | 0.989 | 0.987 |
| Re120 Ca0.1 β45 | 120 | 0.1 | 45 | 12 | 0.712 | 0.537 | 0.963 | 0.956 |

- **R² is about 0 in three cases**, all with We ≤ 0.1: Re40 Ca0.002 β45 (0.007), Re10 Ca0.005 β45 (0.001) and Re10 Ca0.01 β45 (0.029). There the model learns nothing about ΔP_x.
- **R² is at least 0.9 in only four cases**: Re80 Ca0.02 β45 (0.924), Re20 Ca0.06 β90 (0.950), Re10 Ca0.1 β45 (0.983) and Re40 Ca0.1 β45 (0.927). The other 13 cases lie between 0.47 and 0.84 (median over all 20: 0.71).
- **It is not just Ca.** Spearman correlation of R² with log Ca is 0.73, with log We 0.69, with log Re 0.06 and with β 0.19 (20 cases). `project-status.md` quotes 0.65 and 0.31 for log Ca and log Re from an earlier calculation on a slightly different case set; I have not reconciled the two. Re120 Ca0.1 β45 (We = 12) reaches only 0.71.
- **ΔM_x and ΔT_w are predicted in every case** (R² 0.954–0.998 for both), so the problem is specific to ΔP_x.

## What it suggests

- ΔP_x contains the capillary pressure term, which depends on the third derivative of h; its failure at low Ca (strong surface tension) suggests the stencil in (h, q) does not carry enough information. The curvature input in `ml/thinfilm_mlp/augment_curvature.py` correlates better with ΔP_x but has not been evaluated on this split; a memory (non-Markovian) term is untested.
- **Part of the failure may be noisy targets rather than a model limit.** The three R² ≈ 0 cases include the one where the one-step ∂ₜ and the momentum budget do not close (Re10 Ca0.01 β45, see `budget-check.md`), and the mesh study found the extracted ΔP_x not mesh-converged (relative difference 0.87 between level 14 and 15, 0.44 after smoothing; see `mesh-sensitivity.md`).
- ΔP_x also has the most high-frequency content in time of the corrections (`oracle-a-posteriori.md`, fig04). In the oracle the run with all four terms stops at the outlet; ΔP_x has not been shown to be harmful in the interior.

## Extraction (10 Nov 2026)

Is part of the failure the target? `pipeline/extract_closures/dpx_diagnostics.py` (job 50636699) recomputed ΔP_x on 2D snapshots of 6 cases (t = 100–1900; fewer where runs stop early) and on the mono L14/L15 runs (t = 550–650), with ∫₀ʰ∂ₓp computed three ways: (a) the pipeline (∂ₓp on every row, including rows cut by the interface), (b) the Leibniz form on the liquid pressure, ∂ₓ∫₀ʰp_l dz − p_l(h)h_x, with p_l(h) extrapolated from fully liquid cells, (c) ∂ₓp integrated over fully liquid cells only. Output: `ClosureData/dpx_diagnostics/`. Numbers below are medians over snapshots.

- **The stored ΔP_x is mostly short-wave noise from the Lavalle h_xxx term.** The RMSE-selected Savitzky–Golay window is always the smallest (m = 11, about 0.5 h_N), and 1/We amplifies the noise in h_xxx. In five of six cases 49–92% of the raw ΔP_x variance is at wavelengths below 1 h_N. In Re10 Ca0.1 the raw ΔP_x varies 6.5× more than ∫∂ₓp (0.97× after a 0.5 h_N filter). The high R² there is probably partly the MLP reproducing h_xxx from the h stencil.
- **Method a carries the interface pressure jump.** Variance at wavelengths below 0.25 h_N: 0.51 (a) against 0.16 (b) for Re10 Ca0.01. Methods b and c agree within 1–5% after a 0.5 h_N filter; a differs by 20–70% raw.
- **b closes the momentum budget better where it can be checked (We ≥ 0.4).** DNS-grid residual ||∂ₜq − RHS||/||∂ₜq||, a → b: Re120 Ca0.01 0.078 → 0.043 raw, 0.019 → 0.009 at σ = 0.5; mono L14 0.073 → 0.024, 0.016 → 0.008. Exception Re10 Ca0.1 (a slightly better: 0.022 against 0.027 at σ = 0.5).
- **No method closes the budget for We ≤ 0.1** (Re10 Ca0.005, Re10 Ca0.01, Re40 Ca0.002): momentum residual 0.15–0.6 even at σ = 0.5, while the mass residual drops to about 0.001 after smoothing. The cause cannot be isolated with a one-step ∂ₜ.
- **Mesh (crest-aligned L14 vs L15):** filtered ΔP_x differs by 0.41 (σ = 0.5) and 0.26 (σ = 1), the same as κ, which depends on h only (0.37, 0.29). The two meshes have different capillary ripples (transient window, DT mismatch, +1.2% celerity), so this test cannot judge the extraction (`scripts/mesh_study/compare_dpx_mesh.py`).

**Chosen:** `delta_Px_ML_v2` = −G_σ(I_p,liq) − [h κ_x/We − cosβ/Fr² h h_x + q_xx/Re]_σ with method b and a Gaussian filter of σ = 0.5 h_N (analytic derivatives, exact curvature). σ = 1 closes the budget no better and removes about 90% of a 3 h_N capillary ripple (σ = 0.5: about 40%). Stored with `int_px_dy_liq`, `p_liq_interface`, `kappa_s`, `kappa_x_s` in the closure files (`extract_closure_terms.py`, appended to the 22 existing files and extracted for 7 new runs with data past t = 1500; jobs 50638701–50638730).

## v2 ablation: filtered curvature inputs (12 Nov 2026)

Setup:
- Target `delta_Px_ML_v2`, with a 4×64 functional MLP (pointwise inputs, no stencil) and seed 42, trained for 100 epochs.
- 18 development cases; the We ≤ 0.1 cases are left out.
- 19 input groups: A, B, C, F, G and H, each at σ = 0.25, 0.5 and 1 h_N, plus A_sg (`ml/functional_mlp/sweep_config_dpx.json`).
- Sweep: `$THINFILM_STORE/codes/ml-models/functional_mlp/runs/dpx_v2_sweep01/layers4_width64`. Training array 50649593; evaluation arrays 50933081–85 and 50933682.
- Summary: `scripts/eval_sweep_summary.py <sweep>`.

| Group | Val R² | Val NRMSE | Held-out R² | Held-out NRMSE | R² We 0.2 | R² We 0.4 | R² We 0.8–2.4 |
|---|---|---|---|---|---|---|---|
| G_s0p5 (A + h_xxx + q_xx) | 0.897 | 0.321 | 0.808 | 0.439 | 0.72 | 0.33 | 0.94–0.98 |
| H_s0p5 (A + κ_x/We) | 0.896 | 0.322 | 0.815 | 0.430 | 0.74 | 0.32 | 0.94–0.98 |
| F_s0p5 (A + h_xxx) | 0.893 | 0.327 | 0.775 | 0.474 | 0.71 | 0.32 | 0.79–0.97 |
| A_sg (old SG derivatives) | 0.846 | 0.392 | 0.714 | 0.535 | 0.69 | 0.31 | 0.61–0.93 |
| A_s1 | 0.718 | 0.531 | 0.463 | 0.733 | 0.58 | 0.11 | 0.19–0.68 |

All values are pooled except the per-We columns. The held-out cases by We are:
- We 0.2: Re20 Ca0.01 β45
- We 0.4: Re80 Ca0.005 β6.4
- We 0.8: Re80 Ca0.01 β90
- We 1.2: Re120 Ca0.01 β45
- We 1.6: Re40 Ca0.04 β45
- We 2: Re200 Ca0.01 β6.4
- We 2.4: Re120 Ca0.02 β90

What the results show:
- **The gate fails.** The best held-out pooled NRMSE is 0.43; the gate is 0.25, which is equivalent to R² ≥ 0.94. Low-We R² reaches only 0.72 and 0.33, against a gate of 0.8.
- **The curvature inputs work where We ≥ 0.8.** Held-out R² there is 0.94–0.98 for G, H and F at σ = 0.5, against 0.61–0.93 for A_sg.
- **The third derivative is the input that matters.** G, H and F (h_xxx or κ_x) beat B and C (second derivative only), and those beat A.
- **σ = 0.5 is the best filter width** for G, H and F. σ = 1 is worst for every group.
- **G and H are equivalent.** Adding q_xx to F (giving G) helps in the We 1.6 and 2.4 cases.
- **Low We fails in training and held-out cases alike.** In validation for G_s0p5, Re20 Ca0.02 β6.4 (We 0.4) has R² 0.29 and Re40 Ca0.005 β45 (We 0.2) has 0.50. All other validation cases are at 0.88 or above. In those two cases the Markovian inputs explain little of ΔP_x, whatever the filter. This matches the budget not closing at low We: it is either extraction error in the target or memory. The dense-profile budget check (jobs 50644567–70) should tell which.

### Figures

Made with `scripts/figures/dpx-closure/make_dpx_figures.py` and stored in `figures/dpx-closure/`. All are for held-out cases. The best cases are Re120 Ca0.01 β45 and Re80 Ca0.01 β90; the worst are Re80 Ca0.005 β6.4 and Re20 Ca0.01 β45. The models compared are G_s0p5, H_s0p5, F_s0p5 and A_sg.

- `fig01_extraction_strategies.png`: ΔP_x from the DNS by method a/b/c, raw and filtered, and the old target against v2 (Re120 Ca0.01 β45, t = 1500, 400 < x < 600).
  - The three I_p methods agree away from the sharp troughs.
  - The raw ΔP_x is dominated by grid-scale spikes; filtering with σ = 0.5 keeps the wave-scale signal.
- `fig02_r2_vs_We.png`: per-case R² against We.
  - Left: the input groups at σ = 0.5.
  - Middle: the filter width, for G and A.
  - Right: validation and held-out cases for G_s0p5. The low-We failure appears in training cases too.
- `fig03`–`fig06`: snapshots at t = 1500 for the best cases, in the linear region (x < 100) and the nonlinear region (400 < x < 600).
- `limit01`–`limit04`: the same for the worst cases.
  - In the nonlinear window even Re80 Ca0.005 β6.4 reaches window R² 0.92–0.98.
  - In the linear window the DNS ΔP_x has isolated spikes of 0.3–0.5 that no model predicts. Some sit at the edges of an exactly flat h plateau (x ≈ 46–57, h = 0.978), and others have no feature in h at all.
- `fig07_crest_average.png`: crest-aligned averages over about 800–1000 solitary waves (t > 1000, x > 150). Every model reproduces the mean ΔP_x around the crest and capillary ripples in all four cases. The RMS error is well below the RMS of the DNS signal.
- `fig08_truth_vs_pred.png`: 2D histograms of prediction against DNS.
  - G and H lie on the 1:1 line in the best cases, with slope 0.96–1.03. A_sg is visibly damped (slope 0.86–0.91).
  - Every case has a horizontal band at prediction ≈ 0: DNS events the model cannot see. This band dominates the worst cases.
- `fig09_spectra.png`: wavenumber spectra of ΔP_x.
  - In the best cases the error of G_s0p5 is 1–2 decades below the signal at the wave scale. In the worst cases it is comparable to the signal over 1/λ < 0.3.
  - Beyond λ = 1 h_N the predictions keep short-wave power that the filtered target does not have. It is small in absolute terms.
- `limit05_error_map.png`: x–t map for Re80 Ca0.005 β6.4. **The error is almost entirely at x < 250**, as intermittent spikes at every time.
- `limit06_lag_correlation.png`: correlation of the G_s0p5 error with lagged and shifted inputs.
  - There is no correlation with inputs at earlier times, but 10-unit sampling cannot resolve wave passage.
  - The error is anti-correlated with the DNS ΔP_x at the same point (−0.6 for We 0.4). That is, the model misses an amplitude component.
  - The error has a correlation length of about 1–2 h_N, and no correlation with upstream h or κ_x.

**Where the low-We error comes from.** Split at x = 250, R² for G_s0p5:

| Case | x < 250 | x ≥ 250 | Share of squared error from x < 250 |
|---|---|---|---|
| Re120 Ca0.01 β45 | 0.94 | 0.99 | 0.21 |
| Re80 Ca0.01 β90 | 0.80 | 0.98 | 0.39 |
| Re80 Ca0.005 β6.4 | 0.00 | 0.92 | 0.96 |
| Re20 Ca0.01 β45 | 0.14 | 0.86 | 0.59 |

So the low-We failure is mostly a short-wave component in the nearly flat upstream film, not the solitary waves. Downstream of x = 250 the Markovian model with h_xxx or κ_x inputs is at R² 0.86–0.99.

**Hypothesis, not yet tested.** h_N is about 20.5 cells, so in the nearly flat upstream film the interface sits close to a cell face. There the fully liquid top cell (h − 1.5Δ) can switch from column to column, and p_l(h) and ∂ₓ∫p_l jump with it. The flat h plateau at 20.0 cells points the same way.

To test it, compare ΔP_x against the position of the interface within its cell, (h mod Δ)/Δ, at x < 250, and use the dense-profile runs to see whether the spikes persist in time (physical) or flicker (extraction). If they are extraction, re-score with x < 250 excluded or with a fixed-depth liquid fit before going to memory models.

## The near-flat-film spikes are a DNS artefact (3 Dec 2026)

Scripts: `scripts/dpx_despike/spike_diag.py` (diagnosis), `scripts/dpx_despike/despike_test.py` (despike test on the
mesh study). Figures: `docs/results/figures/dpx-despike/`.

- **Where:** every short spike in the liquid-pressure integral I_p in the near-flat film sits exactly where the interface
  crosses a cell face (floor(h/Δ) changes between columns). Binned by the interface position in its cell, the
  band-passed I_p is 3–5× its mean within 0.1Δ of a face and 0.05–0.3× mid-cell, in all six data sets tested
  (mesh study L14 and L15; dense broadband runs Re10 Ca0.01, Re20 Ca0.01, Re40 Ca0.002, Re120 Ca0.01; We 0.08–1.2).
- **Shape:** sharp at the crossing (about 2000× the median at level 14), decaying over about 1 h_N on either side,
  like the Poisson response to a point disturbance at the interface.
- **In time:** in the linear region the band-passed I_p changes sign between 0.01-apart outputs (lag-0.01
  correlation −0.25 and −0.47 in two cases); on the nonlinear waves it stays correlated (0.83–1.0 to lag 1).
- **Not the extraction:** the DNS pressure jumps at the crossings in every liquid row, the wall row included
  (near-face/mid-cell rms ratio about 10 at every depth), while h is smooth. A fit window continuous in h
  (`ip_liquid_leibniz_blend`, method d in `dpx_diagnostics.py`) changes nothing; nor does removing the column value
  p_l(h) (the error varies with depth).
- **Local despiking fails:** replacing I_p over ±1 h_N around isolated crossings (`despike_face_crossings`) lowers the
  level-14 linear-region rms by 15% but raises level 15 (crossings cluster in the troughs and are skipped; the
  window ends sit in the spike tails). Mesh agreement in the linear region: L15/L14 rms 6.7 (v2) → 8.7.
- **On the waves** ΔP_x v2 has the same rms at both levels: the problem is confined to the near-flat film.

**Likely DNS causes (to test, see Open items):** (i) surface tension from the CLS-VOF level-set curvature
(`two-phase-clsvof.h`, `d.sigmaf`, `distance_curvature`): the curvature/force stencil shifts by one cell when the
interface crosses a face (consistent with the 1/We scaling); (ii) gravity as a body force (`av.x[] += G[0]`;
`reduced.h` commented out), whose discrete hydrostatic balance across a density jump is exact only when the interface
is on a face; (iii) the Poisson tolerance `TOLERANCE = 1e-4`.

## Four-term flat MLP: first ROM tests (3 Dec 2026)

Flat-film-exact MLP with the same constraints as `mlp_s0.5_L10_seed0` (flat film exact, OS loss λ_lin 10), trained
on S = ΔM_x + ΔT_w − ΔP_x − ΔD_x instead of ΔM_x + ΔT_w (`train.py --target`, `data.py extra_target`; sweep
`run_sweep.sh SWEEP=all`, job 53997609). Targets: `all_v1` = raw ΔP_x (`delta_Px_ML`), `all_v2` = ΔP_x v2,
`all_v2t` = v2 tapered to zero where the local wave amplitude a < 0.05 (full above 0.10; a = rms over t of h − ⟨h⟩_t,
5 h_N running mean). Runs `mlp_<target>_s<σ>_L10_seed0`; ROM tests `rom_tests.py analyse` (job 53999391).
Broadband on the 7 test cases (job 53999419) was still running at the time of writing.

Oracle a posteriori (Re120 Ca0.01 β45 10 Hz, from the DNS state at t = 1800, DNS inlet): relative rms error in h
(|h_ROM − h_DNS| / std(h_DNS), 20 < x < 760; ≳ 1.4 = out of phase):

| model | +1 | +2 | +5 | +10 | +20 | +50 | +100 | max h at +100 (DNS 2.08) |
|---|---|---|---|---|---|---|---|---|
| Lavalle | 0.115 | 0.260 | 0.536 | 0.606 | 0.590 | 0.585 | 1.066 | 1.43 |
| oracle ΔT_w + ΔM_x | 0.060 | 0.095 | 0.150 | 0.172 | 0.199 | 0.192 | 0.550 | 2.04 |
| `mlp_s0.5_L10_seed0` (ΔM_x + ΔT_w) | 0.064 | 0.101 | 0.165 | 0.212 | 0.331 | 0.392 | 0.615 | 2.23 |
| all_v1 σ 0.25 | 0.021 | 0.046 | 0.157 | 0.242 | 0.563 | 1.251 | 1.544 | 2.23 |
| all_v1 σ 0.5 | 0.050 | 0.116 | 0.228 | 0.228 | 0.714 | 1.235 | 1.573 | 2.00 |
| all_v2 σ 0.25 | 0.029 | 0.050 | 0.223 | 0.392 | 0.767 | 1.258 | 1.567 | 2.46 |
| all_v2 σ 0.5 | 0.026 | 0.041 | 0.166 | 0.392 | 0.500 | 1.178 | blew up at +55 | – |
| all_v2t σ 0.5 | 0.028 | 0.048 | 0.204 | 0.476 | 0.527 | 1.239 | 1.640 | 2.74 |

- **Short times better, long times worse.** The four-term models halve the error over the first 1–2 time units
  (instantaneous wave shape closer to the DNS), but lose the phase by +20 to +50 and over-predict the crests (v2:
  2.5–2.7 against 2.1). `mlp_s0.5_L10_seed0` stays best from +5 on.
- **Uniform film:** all five stay exactly uniform (max|h − 1| = max|q − 1| = 0 at t = 100).
- **Comb growth** (B.6 comb inlet, Ca0.01 β45; ROM growth error against OS, median/max):

  | model | Re 20 | Re 120 | Re 200 |
  |---|---|---|---|
  | Lavalle | 0.024/0.097 | 0.269/0.410 | 0.359/0.531 |
  | `mlp_s0.5_L10_seed0` | 0.015/0.041 | 0.068/0.379 | 0.090/0.312 |
  | all_v1 σ 0.25 | 0.018/0.041 | 0.056/0.399 | 0.086/0.320 |
  | all_v1 σ 0.5 | 0.043/0.085 | 0.223/0.909 | 0.115/0.312 |
  | all_v2 σ 0.25 | 0.017/0.040 | 0.059/0.410 | 0.090/0.331 |
  | all_v2 σ 0.5 | 0.020/0.037 | 0.062/0.383 | 0.089/0.313 |
  | all_v2t σ 0.5 | 0.015/0.037 | 0.060/0.385 | 0.095/0.313 |

  All but all_v1 σ 0.5 match `mlp_s0.5_L10_seed0` within ±0.01 in the median: the four-term target leaves the linear
  response unchanged. all_v1 σ 0.5 is worse at every Re (max 0.91 at Re 120, worse than Lavalle).
- **OS fit (training logs, held-out cases):** v2 and v2t keep it (k_i error 0.11 at Re120 Ca0.01 β45 against 0.10 for
  `mlp_s0.5_L10_seed0`), so ΔP_x v2 does not cost the linear constraint. all_v1 σ 0.5 loses it (k_i error 0.40 at
  Re120 Ca0.01 β45, 0.39 at Re120 Ca0.02 β90; linear coefficients change sign): the raw ΔP_x noise pulls the model off OS.
- **Hardest held-out case:** Re80 Ca0.005 β6.4, where ΔP_x v2 is largest: NRMSE 0.47–0.71 for v2/v2t against 0.34 for
  `mlp_s0.5_L10_seed0` (NRMSE is relative to each model's own target, so only a rough comparison).
- **The taper (A) changes little:** v2t and v2 σ 0.5 behave alike in every test; v2t does not blow up but is not more accurate.

One oracle case only: the broadband runs on the 7 test cases decide whether the four-term target is worth pursuing.

## Pressure rebuilt from the velocity field: also spiky (18 Dec 2026)

Idea: replace the DNS pressure by the y-momentum balance integrated down from the interface,
p = p_l(h) + cosβ/Fr² (h − y) − ∫_y^h N dy′ with N = −(v_t + u v_x + v v_y) + ∇²v/Re, so the non-hydrostatic part
of I_p is I_N = −∂ₓ∫_0^h y N dy. Script `scripts/dpx_despike/velocity_spike_diag.py` (job 55879295,
`run_velocity_spike_diag.sh`; same 8 data sets as `run_dpx_diagnostics.sh`; v_t from the `_minus` state, one solver
step). Output `$THINFILM_DATA/BasC/DNS/param_space/ClosureData/dpx_diagnostics/velspike/`. Test as in the section
above: band-passed field (G_0.5 − G_2), rms near a cell face (interface phase < 0.1 or > 0.9) over rms mid-cell
(0.4–0.6), linear film; ≈ 1 = insensitive to the interface position.

| median over liquid rows (7 spiky cases) | p_x | u, v, derivatives, advection | v_t | N | I_p (v2) | I_N |
|---|---|---|---|---|---|---|
| near-face / mid-cell rms | 7–96 | 1–5 (up to 14 at Re10) | 13–63 | 13–91 | 8–90 | 11–43 |

- **v_t carries the spike** as strongly as p_x in every case: the projection step puts the pressure error into the
  velocity. ∇²v also spikes in the top liquid row (up to 33). I_N is as spiky as I_p (worse at Re10 Ca0.005, 32 vs 11;
  better only in mono L14, 43 vs 90).
- **At low We the spike is the signal:** in the near-flat film the band-passed rms of I_N and I_p is 1.1–2× that on the
  nonlinear waves (Re10 Ca0.005, Re10 Ca0.01, Re40 Ca0.002).
- **Re10 Ca0.1 (We 1.0) shows no spikes in any field, p included** (ratios ≈ 0.9; short linear window x 20–45).
- **On the waves I_N does not reproduce the DNS pressure:** correlation with D = I_p − I_static is −0.6 to +0.4, rms
  ratio 0.3–1.5. The v_t and advection parts anticorrelate (−0.7 vs +0.7 against D for We ≥ 1.2; for travelling
  waves v_t ≈ −c v_x), so I_N is a small difference of noisy terms. A sign error was not ruled out.
- **Conclusion:** the spike is in the DNS dynamics, not added by the extraction; no single-snapshot reconstruction
  removes it. Remaining routes need new DNS: time-averaging in the wave frame from frequent 2D output (tried first,
  decided 18 Dec), or the DNS fix (Open items).

## Time filtering of I_p: works at We 1.2, fails at low We (18 Dec 2026)

Script `scripts/dpx_despike/time_filter_dpx.py` (job 55880895, `run_time_filter_dpx.sh`) on the 4 dense-profile
restarts (I_p every 0.01, 1000 profiles). Top-hat filter of width T, Eulerian or in a wave frame moving at c measured
from h (c 2.3–2.5 near-flat, 1.7–2.7 on the waves). Output `.../ClosureData/dpx_diagnostics/tfilter/`.

| case (We) | spike ratio raw → wave T 0.5 | band rms left (linear film) | change of G_0.5(I_p) on the waves |
|---|---|---|---|
| Re120 Ca0.01 (1.2) | 13.3 → 1.5 (2.0 at T 0.2) | 8 % | 0.8 % |
| Re40 Ca0.002 (0.08) | 72 → 16 | 6 % | 51 % (67 % at T 0.02) |
| Re20 Ca0.01 (0.2) | 10.6 → 10.4 | 66 % | 3 % |
| Re10 Ca0.01 (0.1) | 16.3 → 14.8 | 79 % | 23 % |

- **We 1.2:** the spike flickers and averages out within 0.2–0.5; the wave-frame filter keeps the waves.
- **Re40 Ca0.002:** 94 % of the noise flickers and is removed, but the rest stays face-locked (ratio ~15), and the
  flickering part is also on the nonlinear waves (half of the smoothed I_p there).
- **Re10, Re20:** the spike is static in time; filtering cannot separate it.
- **Budget (Eulerian window form):** linear-film residual 0.4–0.6 (Re10) and 0.5–2.0 (Re40) at every T; closes on the
  waves (0.02–0.15) and everywhere at Re120 (0.03). The wave-frame residuals are inflated by the small ‖LHS‖ along
  the wave and not comparable.
- **Reading:** the spike becomes static as We falls, consistent with a surface-tension discretisation error (cause
  (i), CLS-VOF curvature) in equilibrium with the flow; Re10 Ca0.1 (We 1.0) has none. Time filtering is not a fix at
  low We; the DNS fix (Open items) is next, tested on a low-We case.

## DNS fix: balanced-force VOF surface tension removes the flat-film spike only (18 Dec 2026)

_Corrected later on 18 Dec: see the next section. VOF + `tension.h` removes the spike where the film is flat or gently
sloped, but not the error in the steep regions of the solitary waves, which comes from the extraction. The solver
change is not pursued._

Plan and runs: `docs/plans/dpx-dns-fix-plan.md`; sources `dns/tests/dpx_fix/`; runs
`$THINFILM_DATA/BasC/DNS/dense/dpx_fix/Re020_Ca0_010_theta45/`. Restarts of Re20 Ca0.01 β45 from `dump-001500`.

- **Stage 0 (0.05 time units, four variants):** `reduced.h` gravity and `TOLERANCE` 1e-6 leave the near-flat spike
  unchanged (rms within 0.1 % of the base): gravity and the Poisson tolerance are not the cause. Plain VOF with
  `tension.h` (balanced-force, height-function curvature) instead of CLS-VOF with `integral.h` cuts it to 1–15 %
  within 0.01 of the restart.
- **Stage 1 (VOF + `tension.h`, 10 time units, job 55882310) against the dense baseline `run_t1500_budget`:**

  | | CLS-VOF + integral.h | VOF + tension.h |
  |---|---|---|
  | near-face / mid-cell ratio (near-flat film) | 10.6 | 1.26 |
  | band rms near-flat / on the waves | 0.093 | 0.009 |
  | budget residual, b, Δ 0.01 (raw / σ 0.5) | 0.145 / 0.034 | 0.024 / 0.018 |
  | budget residual, near-flat film (Eulerian, T 0.1) | 0.104 | 0.075 |
  | one-step budget residual, b (raw) | – | 0.026 |
  | wall time, 16 CPUs | 2238 s | 836 s |

  Wave statistics over t 1502–1510 (`scripts/dpx_despike/wave_stats_dpx_fix.py`): mean, std, skewness, crest mean and
  p90, wavelength within 0.5 %; PDF distance 0.0008 std; envelope error 0.002. Pointwise drift grows linearly to 0.9 %
  of std h at +10 (max |Δh| 0.037, steep fronts). Smoothed I_p on the waves differs by 5–14 %. Time filtering now
  changes little (wave frame T 1: band rms 0.94), so the remaining I_p is smooth.
- **Reading:** the face-crossing spike comes from the CLS-VOF integral surface-tension formulation, which is not
  balanced-force; the one-step momentum budget now closes. One case, restarted from a CLS-VOF state: the waves are
  inherited. Stage 2 tests wave inception and the linear regime on periodic boxes against OS.

## Re-assessment: the remaining error on the solitary waves is in the extraction (18 Dec 2026)

Periodic boxes (`dns/periodic`, CLS-VOF L7; `periodic_vof`, VOF + `tension.h` L7 and L8), Re20 Ca0.01 k 0.285 (We 0.2),
column profiles every 0.1; figures `docs/results/figures/dpx_fix/dpx_profile_periodic_Re020_Ca0_010*.png`
(`scripts/dpx_despike/plot_dpx_profile_periodic.py`, `--mesh`, `--xlim`). ΔP_x = −I_p − P_x,Lav with I_p in the v2
liquid-pressure form; noise = raw ΔP_x minus a spectral low-pass at k 8.

- **The face ratio overstated the fix.** It measures the 0.5–2 h_N band (G_0.5 − G_2) and was about 1.0 with VOF. On
  the raw profile VOF still has face-crossing spikes: at t = 40, 95 % (L7) and 73 % (L8) of the spikes sit within 0.1 Δ
  of a face, near-face / mid-cell residual rms 5–9 (CLS-VOF 20). They are about 150× smaller than with CLS-VOF (median
  0.0019 vs 0.29), shrink with the mesh (L8 0.0011) and smooth out, so the near-flat linear-stage ΔP_x (rms 0.0003,
  2 % of I_p, proportional to the wave amplitude) is recovered with VOF and lost with CLS-VOF (smoothed rms 0.023).
- **No gain on the steep parts of the solitary wave.** Noise rms by local slope, t = 250:

  | region (share of box) | CLS-VOF L7 | VOF L7 | VOF L8 |
  |---|---|---|---|
  | \|h_x\| < 0.02 (11 %) | 0.049 | 0.0014 | 0.0005 |
  | 0.02–0.1 (58 %) | 0.0089 | 0.0033 | 0.0022 |
  | 0.1–0.3: trough, capillary region (31 %) | 0.0125 | 0.0138 | 0.0117 |

  In the steep region the noise is the same for both solvers and barely drops with the mesh. Low-passed (k < 8)
  ΔP_x of the two solvers agrees there to 5 %, so neither is better.
- **The steep-region noise comes from ∂ₓ∫₀ʰ p_l dy.** Steep-region noise of its parts (VOF L7): ∂ₓ`int_pl_dy` 0.0137,
  p_l(h) h_x 0.0006; CLS-VOF the same. `int_pl_dy` sums fully liquid cells up to h − 1.5Δ plus an extrapolated top
  segment; on a steep slope the number of full cells changes every few columns and the integral steps. The direct
  form `int_px_dy` (method a) is as noisy there (0.0115).
- **The 7 % gap between `int_px_dy` and the liquid forms is an error of `int_px_dy` (method a).** On the t = 250
  snapshots (`dpx_diagnostics.ip_methods`), low-passed (k < 8) I_p: a differs from b by 11 % (rel. L2) on all three
  runs (CLS L7, VOF L7, VOF L8), while the three liquid-only forms b (v2 Leibniz), c (∂ₓp only where the whole 5-point
  stencil is liquid) and d (v3, b blended so it is continuous in h) agree with each other to 0.1–0.4 %. The 5-point
  x-stencil of a crosses the interface near the top of steep columns and picks up the capillary pressure jump; jump/Δ
  over a layer of thickness Δ does not shrink with the mesh. a is not used for ΔP_x (v2 uses b) but is stored in the
  profiles; do not use it.
- **Steep-region noise of the liquid forms (2D snapshots, t = 250):** 0.008–0.009 (CLS L7 and VOF L7), 0.007 (VOF L8);
  d is marginally the lowest. It lies above k ≈ 8, where ΔP_x carries no mesh-converged signal, so a k < 8 low-pass
  removes it; low-passed ΔP_x agrees between L7 and L8 to 5 % and between CLS-VOF and VOF to 5 %.
- **Spectral content.** On the saturated wave ΔP_x is mesh-converged below k ≈ 8 (L7/L8 difference 5 %, 8 %, 21 % in
  k 0–2, 2–4, 4–8) and pure noise above (93–100 %). G_0.5 removes 60 % of the peak (0.049 vs 0.118); a k < 8 low-pass
  or G_0.1 keeps it with the same L7/L8 agreement (5–6 %).
- **Decision (Krishna, 18 Dec):** the solver change is dropped, since it brings no improvement on the solitary waves,
  the region of interest. Fix the extraction instead, on the existing CLS-VOF data: on the solitary waves the liquid
  I_p forms are consistent, so the work is the filter (G_0.5 is too wide) and the CLS-VOF spikes in the flat film. The lumped target is not the way
  forward: the lumped-sum model drifts faster than the ΔM_x + ΔT_w model, whose predictive behaviour is preferred, so
  a clean ΔP_x is still wanted.

## Caveats

- One seed, one network, pointwise inputs.
- The first section (stencil MLP, old target) uses validation data of the development cases only.
- One seed, one stencil, one model class; the target is the extracted ΔP_x including its grid-scale noise.

## Open items

- **Fix the ΔP_x extraction (18 Dec decision).** Liquid I_p forms already agree to < 0.5 % (method a is the outlier).
  Remaining: a filter that keeps the k < 8 signal (G_0.5 removes 60 % of the peak), and the CLS-VOF face-crossing
  spikes in the flat film, using the VOF periodic runs as the reference. Then linear-stage ΔP_x against OS, and the
  training targets regenerated.
- **DNS fix (tested 18 Dec, dropped).** VOF + `tension.h` removes the flat-film spike only (sections above); not
  pursued.

1. Low We (≤ 0.4): decide between extraction error and memory, using the dense-profile budget check, then the Step 3 memory diagnostic.
2. A memory term (Step 4), since the Markovian gate fails at low We.
4. ΔP_x is required for Paper 1's comprehensive passive-gas model (decision of 10 Nov), even though the oracle with ΔT_w + ΔM_x only is stable for 100 time units without it.

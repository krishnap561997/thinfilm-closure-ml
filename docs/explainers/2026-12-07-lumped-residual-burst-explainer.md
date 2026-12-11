# The lumped Lavalle residual and the burst restarts (7 Dec 2026; updated 11 Dec)

What we did on 7 Dec and why, with the math written out. The plan is in `docs/plans/lumped-burst-plan.md`, the
task log in `docs/plans/structured-closure-progress.md` (section "Lumped Lavalle residual target").

**Contents**
1. The idea in one paragraph
2. The model and the closure we are learning
3. The lumped residual: definition and how it is computed
4. Why the one-step ∂ₜq is noisy, and what a time window does
5. The integral-form loss, and why it is consistent with an RK solver
6. The network and its constraints (flat film, Orr–Sommerfeld)
7. What we found today
8. The burst restarts
9. Where this is going

---

## 1. The idea in one paragraph

So far the ML target has been the set of physical closure corrections ΔMₓ, ΔT_w, ΔPₓ, ΔDₓ, each extracted from the
2D DNS and each with its own errors (the pressure integral near the interface, the wall shear, ∂ₜq from one solver
step). The ROM only ever sees their sum. The new approach learns that sum directly: the **lumped residual** of the
Lavalle q-equation, *as the ROM discretises it*, is

$$S = \mathrm{RHS}_{\mathrm{ROM}}(h, q) - \partial_t q ,$$

evaluated on DNS states. Nothing has to be split into physical terms; ∂ₜq is the only DNS-derived quantity besides
h and q themselves. Its weak point is ∂ₜq, which is noisy when it comes from one time step. The burst restarts
fix that: short DNS restarts with h(x), q(x) written every 0.01, so ∂ₜq can be replaced by a difference over a
window of width 2Δ.

## 2. The model and the closure we are learning

Nusselt scaling (h_N, u_N), Re = u_N h_N/ν, Ca = μu_N/σ, We = Re·Ca, Fr² = Re sinβ/3, Λ = 3.

The exact depth-integrated equations (passive gas, ∂_z u|_h = 0) are

$$\partial_t h + \partial_x q = 0,$$

$$\partial_t q + \underbrace{\partial_x\!\int_0^h u^2\,dz}_{M_x}
  = \underbrace{-\int_0^h \partial_x p\,dz}_{P_x} - \underbrace{\tfrac{1}{Re}\,\partial_z u|_0}_{T_w}
  + \underbrace{\tfrac{1}{Re}\int_0^h \partial_{xx} u\,dz}_{D_x} + \frac{\Lambda}{Re}\,h .$$

Lavalle et al. (2015) close Mₓ, Pₓ, T_w, Dₓ to first order, which gives the ROM

$$\partial_t q = \underbrace{-\partial_x\!\Big(\frac{q^2}{h} + P(h)\Big) + \frac{1}{Re}\Big(\Lambda h - \frac{3q}{h^2}\Big)
  + \frac{h\,h_{xxx}}{We} + \frac{2}{Re}\,q_{xx}}_{\mathrm{RHS}_{\mathrm{Lav}}(h,q)},
\qquad P(h) = \frac{\cos\beta}{2Fr^2}h^2 + \frac{2\Lambda^2}{225}h^5 .$$

The ML-augmented ROM is

$$\partial_t q = \mathrm{RHS}_{\mathrm{Lav}}(h, q) - S_\theta(h, q, h_x, q_x, h_{xx};\ Re, Ca, \beta),$$

with the sign convention of `ml/structured_closure/data.py`: the ROM adds −S. In terms of the physical
corrections ΔC = C_DNS − C_Lav,

$$S = \Delta M_x + \Delta T_w - \Delta P_x - \Delta D_x = -S_{ML}.$$

The old targets (`mxtw`, `all_v2`, …) build S from the extracted ΔC. The new target (`lumped`) builds S from the
residual in §3.

## 3. The lumped residual: definition and how it is computed

### 3.1 The ROM discretisation, replicated in Python

"RHS_ROM" means the right-hand side *as `lavalle-cpp` computes it*, not the continuous RHS_Lav. The replica is
`check_momentum_budget.rom_rhs_q`:

- **Grid:** ROM cells dx = 0.2. DNS h, q, h_x are restricted conservatively (cell averages) from the DNS grid.
- **Hyperbolic part:** flux F(h, q) = q²/h + P(h), MUSCL reconstruction with the minmod limiter, Rusanov flux
  $$\hat F_{i+1/2} = \tfrac12\big(F(U_L)+F(U_R)\big) - \tfrac12\,c_{i+1/2}\,(q_R - q_L),\qquad
    c = \max_{L,R}\Big|\frac{q}{h} \pm \sqrt{P'(h)}\Big| ,$$
  where q/h ± √P′(h) are the eigenvalues of the flux Jacobian. Contribution −(F̂_{i+1/2} − F̂_{i−1/2})/dx.
- **Capillarity (Noble–Vila form):** with r = √(h/We) h_x and φ = h^{3/2}/√We at faces,
  $$\mathrm{cap} = \partial_x\big[\varphi\,\partial_x (r/h)\big]
   = \frac{1}{We}\,\partial_x\big[h^{3/2}\partial_x(h^{-1/2}h_x)\big] = \frac{h\,h_{xxx}}{We},$$
  (expand: h^{3/2}∂ₓ(h^{-1/2}h_x) = h h_xx − ½h_x², and its x-derivative is h h_xxx). Discretised with two
  centred differences.
- **Source and viscous terms:** (Λh − 3q/h²)/Re and 2q_xx/Re (three-point Laplacian).

### 3.2 The target

For a 2D DNS snapshot pair (t − dt, t) — the 2D record stores each snapshot together with the previous solver
step — on the ROM grid:

$$S^{\text{1-step}}(x_i, t) = G_w * \Big[\tfrac12\big(\mathrm{RHS}_{\mathrm{ROM}}(t) + \mathrm{RHS}_{\mathrm{ROM}}(t-dt)\big)
   - \frac{q(t) - q(t-dt)}{dt}\Big],$$

G_w is a Gaussian of standard deviation w = 0.5 h_N, and the result is interpolated back to the training x
points (`data.lumped_target`, cache `data/targets/lumped_w0p5_*`). The average of the two RHS evaluations makes
the difference quotient and the RHS centred at the same time t − dt/2 (second order in dt).

What this buys:

1. **No term-by-term extraction.** Errors in Pₓ (interface-cell pressure), T_w and Dₓ do not enter; only h, q and
   ∂ₜq do.
2. **The discretisation error of the ROM is in the target.** The Rusanov dissipation, the minmod limiter and the
   dx = 0.2 truncation error are part of RHS_ROM, so S learns to compensate for them. This is a feature (the
   closure fits the solver it runs in) and a constraint (change the ROM grid or scheme and the target must be
   rebuilt).

## 4. Why the one-step ∂ₜq is noisy, and what a time window does

### 4.1 Noise

Suppose q from the DNS carries an error ε(x, t) (interface reconstruction, the depth integral over a VOF column,
adaptive-mesh changes) that is roughly uncorrelated from step to step, with size ε₀. Then

$$\frac{q(t) - q(t-dt)}{dt}\quad\text{has an error of size}\quad \frac{\sqrt2\,\varepsilon_0}{dt}.$$

The solver step is dt ≈ 0.001–0.003, so a tiny ε₀ becomes a large error in ∂ₜq. The budget check showed this:
for strongly capillary, low-We cases (Re10 Ca0.01, We = 0.1) the one-step budget does not close at all.

### 4.2 The window

Integrate the q-equation over [t − Δ, t + Δ]:

$$\boxed{\;q(t+\Delta) - q(t-\Delta) = \int_{t-\Delta}^{t+\Delta}\big[\mathrm{RHS}_{\mathrm{ROM}}(\tau) - S(\tau)\big]\,d\tau\;}$$

The left side has error √2 ε₀, divided by 2Δ instead of dt: with 2Δ = 1 and dt = 0.003 that is ~300× smaller.
The RHS integral averages its own high-frequency noise too. The windowed budget check on the dense runs
(`profile_budget.py`, profiles every 0.01, method b, σ 0.5) confirms it:

| case | We | residual at Δ = 0.01 | at Δ = 1 |
|---|---|---|---|
| Re120 Ca0.01 β45 | 1.2 | 0.008 | — (already closed) |
| Re40 Ca0.002 β45 | 0.08 | 0.043 | 0.016 |
| Re20 Ca0.01 β45 | 0.2 | 0.034 | 0.030 |
| Re10 Ca0.01 β45 | 0.1 | 0.13 | 0.07 |

(residual = ‖LHS − ∫RHS‖/‖LHS‖, median over windows; raw, unfiltered: Re10 0.46 → 0.24, Re40 0.18 → 0.035).

### 4.3 What the window costs: it is a low-pass filter in time

The window equation is exact, but it only tells us the *time average* of S:

$$\frac{1}{2\Delta}\int_{t-\Delta}^{t+\Delta} S(\tau)\,d\tau = (B_\Delta * S)(t),\qquad
  \hat B_\Delta(\omega) = \frac{\sin(\omega\Delta)}{\omega\Delta}.$$

A wave of wavelength λ and speed c makes S oscillate at ω = 2πc/λ at a fixed x. For capillary ripples
(λ ≈ 2–5 h_N, c ≈ 3) ω ≈ 4–9; at Δ = 0.5, ωΔ ≈ 2–5 and |sinc| ≤ 0.45, falling to ~0.2. So the window constrains
the slow, large-wave part of S well and the fast ripple part of S weakly. Put differently: the window is
informative about S on structures whose passing time λ/c is longer than 2Δ; the ripple passing time is 0.7–1.7.
This is why we keep a one-step term (§5.3).

## 5. The integral-form loss, and why it is consistent with an RK solver

### 5.1 The loss

From the boxed equation, the data give

$$Y(x, t) = \frac{1}{2\Delta}\Big[\int_{t-\Delta}^{t+\Delta}\mathrm{RHS}_{\mathrm{ROM}}(\tau)\,d\tau
   - \big(q(t+\Delta) - q(t-\Delta)\big)\Big],$$

and the model predicts the same quantity by evaluating the network on every profile in the window and integrating
with the trapezoid rule over the profile times τ_k (spacing 0.01):

$$\widehat Y_\theta(x, t) = \frac{1}{2\Delta}\sum_k w_k\, S_\theta\big(\mathbf u(x, \tau_k)\big),\qquad
  \mathbf u = (h, q, h_x, q_x, h_{xx}),$$

$$\mathcal L_{\mathrm{int}} = \big\langle\,(\widehat Y_\theta - Y)^2\,\big\rangle_{x,\ \text{windows}} .$$

Dividing by 2Δ keeps the loss in units of S, so it can be compared with and mixed with the one-step loss.

### 5.2 Why this does not conflict with RK2/RK4

The concern was: the ROM needs S at an *instant* (each RK stage evaluates S at a stage state), but the loss
constrains a time average. There is no conflict, because S_θ is still a function of the instantaneous state.
An RK step of the augmented ROM approximates

$$q^{n+1} - q^n = \int_{t_n}^{t_{n+1}}\big[\mathrm{RHS}_{\mathrm{ROM}} - S_\theta\big](\mathbf u(\tau))\,d\tau
  \approx \Delta t\sum_s b_s\big[\mathrm{RHS}_{\mathrm{ROM}} - S_\theta\big](\mathbf u^{(s)}),$$

i.e. the same integral as in the loss, with RK quadrature in place of the trapezoid rule. The loss asks that
∫S_θ along the DNS trajectory equals the measured residual integral; the solver computes ∫S_θ along the ROM
trajectory. Two remarks:

- **Rejected alternative.** Fitting S_θ(window-mean state) to the window-mean residual would be inconsistent:
  S is nonlinear, so S(⟨u⟩) ≠ ⟨S(u)⟩ (Jensen), and the network would learn a biased function. We do not do this.
- **What remains: teacher forcing.** In training the states are the DNS states; in the ROM they are the ROM's own,
  which drift away from the DNS. This is the same for every a priori target, one-step or windowed. The fix is the
  rollout loss (§9), decided for after the integral loss is evaluated.

### 5.3 The one-step term (decision 5)

To pin the fast part of S that the window filters out (§4.3), the loss gets a second term from each burst
profile's own pair (t − dt, t) — the profiles store every field at t and at the previous solver step:

$$\mathcal L_1 = \Big\langle\big(S_\theta(\mathbf u(\tau_k)) - S^{\text{1-step}}_k\big)^2\Big\rangle,\qquad
  S^{\text{1-step}}_k = G_w * \Big[\tfrac12\big(\mathrm{RHS}_{\mathrm{ROM}}(\tau_k) + \mathrm{RHS}_{\mathrm{ROM}}(\tau_k - dt_k)\big)
  - \frac{q(\tau_k) - q(\tau_k - dt_k)}{dt_k}\Big],$$

the Δ → dt limit of the same equation. The target is centred at τ_k − dt_k/2 but the network is evaluated at
u(τ_k) only (not the average over both states): an O(dt) time offset, dt ≈ 0.001–0.003, far below the 0.5 h_N
filter scale. Total loss

$$\mathcal L = \lambda_{\mathrm{win}}\,\mathcal L_{\mathrm{int}} + \lambda_1\,\mathcal L_1 + \lambda_{\mathrm{lin}}\,\mathcal L_{\mathrm{OS}},\qquad
  \lambda_{\mathrm{win}} = 1,\quad \lambda_1 \in \{0.1, 1\} \text{ (swept; §8.2)},\quad \lambda_{\mathrm{lin}} = 10.$$

We chose the bursts' own pairs over the old 2D-snapshot pairs because they are the same states, the same
extraction (in-situ column integrals) and the same x points as the window term, so the two terms cannot disagree
because of different data pipelines; the one-step term is noisy but only weakly weighted.

## 6. The network and its constraints

### 6.1 Flat-film exactness by construction

$$S_\theta = N_\theta(h, q, h_x, q_x, h_{xx};\ Re, Ca, \beta) - N_\theta(h, h^3, 0, 0, 0;\ Re, Ca, \beta),$$

N a tanh MLP (2 × 64). On any uniform Nusselt film (h const, q = h³, all gradients 0) S_θ = 0 exactly, for any
weights. The ROM itself is exact there: Λh − 3q/h² = 3h − 3h = 0, and all x-derivatives vanish. So a flat film stays
flat in the augmented ROM (the "uniform" ROM test confirms this).

A consequence used below: differentiating S_θ(h, h³, 0, 0, 0) = 0 with respect to h gives
S_h + 3h² S_q = 0, i.e. **S_h = −3 S_q** at the base state h = q = 1.

### 6.2 Orr–Sommerfeld dispersion constraint

Linearise the augmented ROM about h = q = 1 with perturbations ∝ e^{i(kx − ωt)}, δq = (ω/k)δh from mass
conservation. The Lavalle part gives (multiplied by k)

$$F_{\mathrm{Lav}}(k,\omega) = \frac{i}{We}k^4 + \Big(\frac{2\omega}{Re} + iG\Big)k^2 + \Big(2i\omega - \frac{9}{Re}\Big)k
  + \frac{3\omega}{Re} - i\omega^2,\qquad G = -0.6 + \frac{3\cot\beta}{Re}.$$

The closure adds its linearisation δS = S_h δh + S_q δq + S_{h_x} δh_x + S_{q_x} δq_x + S_{h_xx} δh_xx. With
S_h = −3S_q the zeroth-order part becomes S_q(ω/k − 3)δh, i.e. a term a(ω − 3k) after multiplying by k. The
gradient inputs are Gaussian-filtered derivatives, so their terms carry Ĝ(k) = e^{−k²σ²/2}:

$$F(k,\omega) = F_{\mathrm{Lav}} + a(\omega - 3k) + \hat G(k)\big(i b\,k^2 + i c\,\omega k - d\,k^3\big)$$

(`losses.disp_F`; a, b, c, d are combinations of the Jacobian entries of N, computed with autograd). The OS loss
takes the OS spatial roots k_j(ω) over the forced band, computes the first-order root error dk = −F(k_j)/∂ₖF(k_j)
of the augmented relation, and penalises Re dk/Re k_j and Im dk/max|Im k| plus the long-wave coefficient error,
at 78 (Re, Ca, β) points. This makes the linear growth and phase speed of the augmented ROM match OS, which the
data alone do not guarantee.

## 7. What we found today

### 7.1 The lumped target versus the extracted terms (a priori)

`scripts/structured-closure/lumped_check.py`: correlation of S_lumped with S_all_v2 is 0.92–0.99 in 18 of 22
cases; S_lumped has 10–40 % smaller rms (less extraction noise). Weak correlation where the extraction is least
reliable: Re10 Ca0.1 (0.51), Re40 Ca0.1 (0.72), Re20 Ca0.06 β90 (0.82), Re200 Ca0.02 β6.4 (0.86).

### 7.2 A bug in the dense profile runs

Basilisk runs events scheduled at the same step in file order. In `filmflow_restart_profiles.c` the event
`save_previous (i++)`, which copies h → h_m etc., came before `output_profiles`, so every profile wrote
h_m = h (and time_minus = time). Moving `save_previous` after `output_profiles` fixed it (verified: time 1500.05,
time_minus 1500.0467, |q − q_m| ≈ 0.011). Older dense runs are fine for windowed differences, useless for one-step
∂ₜ (recorded in CLAUDE.md).

### 7.3 A posteriori

Models: flat MLP, σ (input filter width) 0.5 or 0.25, OS weight 10, trained on the 1-step lumped target from the
2D record (15 development cases, t ≥ 300 every 10, x in (50, 0.95L) every 8th cell, 4.65 M points).

Dense restarts (ROM from the DNS state, 10 time units), h error at t = 10:

| case | lumped σ 0.5 | lumped σ 0.25 | baseline `mlp_s0.5_L10_seed0` | all_v2 σ 0.5 |
|---|---|---|---|---|
| Re20 | **0.114** | 0.210 | 0.136 | 0.509 |
| Re120 | 0.238 | **0.213** | 0.302 | 0.342 |
| Re40 Ca0.002 | **0.083** | 0.097 | 0.219 | 0.268 |

Oracle (monochromatic Re120): lumped σ 0.5 error 0.031/0.125/0.224/0.395/0.394/0.725 at t = 1/5/10/20/50/100 against
the baseline's 0.064/0.165/0.212/0.331/0.392/0.615 — better early, worse late; max h 2.12 vs DNS 2.08 (baseline
2.23). Comb test: same as the baseline. Uniform film: exact.

Broadband held-out: lumped σ 0.5 is the most accurate where it survives (e.g. Re20 h-PDF error 0.016) but blew up
in 3 runs (Re40 Ca0.04 at t 274, Re120 Ca0.02 β90 at t 333, Re200 β6.4 at t 395). These were first missed:
NANSTOP makes `thinfilm` exit 1, but `run_broadband.sh` still reports COMPLETED. σ 0.25 survives all 7 but is less
accurate. Jobs running: the safeguarded (`_sg`) lumped broadband runs and a second seed.

**Reading:** the lumped target is at least as good as the physical-term targets and clearly better than all_v2,
which supports learning the sum. The blow-ups and the late oracle drift are the reasons for the burst data
(cleaner target, especially at low We) and later the rollout loss (teacher forcing).

## 8. The burst restarts

A **burst** is one short DNS restart from one saved dump of a production broadband case:

- `filmflow_restart_profiles` from dump-T0, run T0 → T0 + 1, a 1D profile every 0.01 → 100 files
  (T0 + 0.01 … T0 + 1.00; no profile at T0 itself), ~2.2 MB each;
- 8 fields per column, each at t and at t − dt: h, q, ∫u², ∫∂ₓp, ∂_z u|₀, u at the interface, ∫p_liq, p_liq at the
  interface (h, q are enough for the lumped target; the rest keeps the term-by-term budget check possible);
- no dumps; a 2D snapshot at T0 + 1 only for T0 = 300, 800, 1300, 1800 (~10 %) to check profiles against the
  closure-file pipeline.

Per burst: one window (2Δ = 0.99) per x point for 𝓛_int, and 100 one-step pairs for 𝓛₁.
Totals: 14 development cases × T0 = 300, 350, …, 2000 → **470 bursts** (18 dumps missing, 3 skipped because the
dump may have been written by an unforced 10 Nov restart; Re080 Ca0.01 β45 dropped because its whole source record
after t = 350 is unforced, decisions.md 7 Dec), ~500–1000 CPU-h, ~100 GB. Held-out cases are not used.

Why these numbers: a burst of 0.2 (the first idea) caps Δ at 0.1, where the raw residual is still 4–14 %; the
budget keeps improving up to Δ ≈ 0.5–1. T_PROF = 0.002 would be about one file per solver step (5× the storage)
with no gain for Δ ≥ 0.05.

### 8.1 Smoke test (one burst per case at T0 = 1000, job 54587691)

`scripts/burst/check_bursts.py` checks each burst: 100 profiles, t − dt ≠ t (the bug fix), inlet forcing
continuous with the source run, profiles equal to the 2D snapshot, and the momentum budget (method b, σ 0.5,
x > 50) at 1 step and Δ = 0.1, 0.25, 0.45. Result:

- All 15 ran in 1.5–4 min on 16 CPUs (~0.5–1 CPU-h), 100 profiles each, t − dt ≠ t, profiles equal to the 2D
  snapshot to machine precision.
- **Re080 Ca0.01 β45 failed the inlet check** (relative difference 40.9 against ~1e-6 elsewhere). Its source record
  after t = 350 is a pre-fix restart without forcing (inlet RMS 0.002–0.004 against 0.025). Dropped from the bursts
  (decisions.md, 7 Dec): **470 bursts in 14 cases**. Its 2D-record training data is still in use; open.
- **The in-situ one-step budget already closes:** residual 0.004–0.03 at one step in 13 of 14 cases. Windows help
  mainly where the one-step value is high: Re200 Ca0.005 β6.4 0.040 → 0.007, Re40 Ca0.02 β6.4 0.026 → 0.012 (by
  Δ = 0.1). Re10 Ca0.01 stays at 0.135 → 0.111: extraction-limited, not ∂ₜ-limited. The 2D-record one-step noise
  was therefore largely from extracting the integrals from 2D snapshots after the fact, not from dt itself.

Gate S passed; the remaining 456 bursts run as job 54589198.

### 8.2 Targets and loss as implemented (tasks 3–5)

`pipeline/burst/build_window_targets.py` writes per case `data/burst/w0p5_x50_st8/<case>.npz` (~6 MB per burst):
inputs h, q, D_G(σ) h_x, q_x, h_xx for σ = 0.5 and 0.25 at every profile and training point (x > 50, x < 0.95 L,
every 8th DNS cell), the window target Y (§5.1) with its trapezoid weights w_k (Σw_k = 1), and S1_k (§5.3) per profile.
The capillary variable uses the closure-file h_x (Savitzky–Golay), exactly as the 2D-record lumped target.

Check on the smoke-test bursts — compare Y with the time average of the one-step targets:

$$\frac{\mathrm{rms}\big(Y - \sum_k w_k S^{\text{1-step}}_k\big)}{\mathrm{rms}\,Y} = 0.002\text{–}0.02 \text{ in 13 cases};\quad 1.33 \text{ for Re10 Ca0.01}.$$

Why: Σ_k w_k (q_k − q_{m,k})/dt_k is the trapezoid integral of the one-step ∂ₜq, and it equals q(τ_last) − q(τ_first)
whenever the one-step ∂ₜq is clean. So **the window term adds information only where the one-step ∂ₜq is noisy**
(here Re10 Ca0.01, where rms Y = 0.039 against rms S1 = 0.097, i.e. most of S1 is noise); elsewhere the 100 S1
values per x carry what Y carries and more. S1 at T0 + 0.01 against the 2D-record lumped target at T0: corr ≥ 0.99
in 11 cases, 0.92 (Re40 Ca0.02 β6.4), 0.70 (Re200 Ca0.005 β6.4), −0.48 (Re10 Ca0.01): the same noisy cases.

`train.py --target burst` (with `data.load_burst`, which applies the zero-sum c0 correction to h_xx):

- **One-step term:** every 10th profile (`--one_every`; neighbours 0.01 apart are nearly identical), mean square
  error normalised per case by rms(S1)², equal weight per case.
- **Window term:** each step draws B = 2048 random (case, burst, x) samples, evaluates S_θ at every 2nd profile
  (`--win_every 2`: 51 points, spacing 0.02, trapezoid weights recomputed), forms Σ_k w_k S_θ and compares with Y,
  normalised per case by rms(Y)².
- **Evaluation:** held-out cases have no bursts and are scored against the 2D-record lumped target; the final
  metrics also give the window NRMSE per training case.
- **Sweep (`SWEEP=burst`):** σ ∈ {0.5, 0.25} × λ₁ ∈ {0.1, 1}, λ_win = 1, λ_lin = 10, 2 h GPU, 2 at a time. λ₁ = 1 is
  in the sweep because of the finding above: the in-situ one-step target is clean in most cases.

### 8.3 The full set, the targets and the first training (8 Dec)

**Bursts.** All 456 remaining bursts (job 54589198) finished: 100 profiles each, t − dt ≠ t, exit 0. Two Re050 Ca0.01
bursts (T0 = 1300, 1800) first failed the inlet check, but the bursts were fine. The source `inlet_signal.dat` of
that case holds three appended segments (original run 0–1070, the unforced 10 Nov restart 1050–4819, the forced
rerun from 1000), and the checker's exact-time de-duplication interleaved them. Against the rerun alone both bursts
agree to ~1e-7. `check_profile_restart.load_inlet` now lets the latest segment override everything after its start
time; all 56 snapshot bursts pass.

**Targets** on all 470 bursts (job 54636880, 17 min). The same picture as the smoke test:

| | 12 cases | Re40 Ca0.02 β6.4, Re200 Ca0.005 β6.4 | Re10 Ca0.01 |
|---|---|---|---|
| corr(Y, Σ_k w_k S1_k) | 1.000 | 1.000 | 0.756 |
| corr(S1 at T0 + 0.01, 2D-record lumped at T0) | 0.99–0.999 | 0.94, 0.93 | 0.37 |

So the window target differs from the averaged one-step targets only in Re10 Ca0.01.

**First training sweep** (job 54639667, `SWEEP=burst`, 100 epochs, 3.5 min each). Held-out NRMSE against the
2D-record lumped target, mean over the 7 held-out cases:

| σ | 1-step lumped, seed 0 / 1 | burst, λ₁ = 0.1 | burst, λ₁ = 1 |
|---|---|---|---|
| 0.5 | 0.289 / 0.288 | 0.316 | 0.289 |
| 0.25 | 0.273 / 0.269 | 0.285 | 0.276 |

The window is fitted well (training-window NRMSE 0.04–0.09, 0.12–0.14 for Re40 Ca0.02 β6.4), but the held-out a
priori error is not better than the 1-step lumped model. This metric is scored against the noisy 2D-record target, so
it is not the decisive test; the broadband a posteriori runs are.

**Longer training with early stopping** (job 54644156, 400 epochs). `train.py --val_bursts 5 --patience 5` holds out
every 5th burst of each training case as a validation set (the held-out cases are the test set and are never used
for stopping) and keeps the best-validation weights. Two findings:

1. **Early stopping fires during the high-learning-rate phase.** OneCycle over 400 epochs keeps the rate near its
   peak for the first ~200 epochs; the validation loss jumps by ±30 % between checks there, and the λ₁ = 0.1 runs
   stopped at epochs 90 and 140 with weights from that phase. A minimum epoch count (or a plateau schedule) is needed.
2. **Longer training hurts the held-out cases.** σ 0.5, λ₁ = 1 kept improving on training and validation bursts to
   epoch 320, while its held-out NRMSE rose to ~0.38 (0.289 at 100 epochs). σ 0.25, λ₁ = 1 stopped at epoch 240
   with 0.289. Validation bursts come from the training cases, so they measure overfitting in time, not loss of
   generalisation across cases.

**Broadband a posteriori** (job 54643510; 4 burst models × plain/`_sg` × 7 held-out cases; running at the time of
writing). The first 12 runs to finish are all crashes (NaN, `crash_states.h5`) of plain, unsafeguarded models at
t = 120–1100 (the Re20 and the σ 0.25 λ₁ 0.1 crashes came in after the analysis below; Re20 is in §8.5):

| model (plain) | crashed on (crash time) |
|---|---|
| σ 0.5, λ₁ 0.1 | Re20 Ca0.01 (770), Re40 Ca0.04 (141), Re120 Ca0.01 β45 (263), Re120 Ca0.02 β90 (356), Re200 β6.4 (570) |
| σ 0.5, λ₁ 1 | Re40 Ca0.04 (120), Re80 Ca0.01 β90 (351), Re120 Ca0.02 β90 (212), Re200 β6.4 (262), Re120 Ca0.01 β45 (665) |
| σ 0.25, λ₁ 0.1 | Re80 Ca0.01 β90 (1100) |
| σ 0.25, λ₁ 1 | Re120 Ca0.02 β90 (254) |

The σ 0.5 burst models fail in 5 of 7 cases, the 1-step lumped σ 0.5 models in 3 (seed 0) and 4 (seed 1): burst
training does not make the plain closure more stable. The comparison that decides this line of work is the
safeguarded (`_sg`) runs against the 1-step lumped `_sg` runs, which have not finished yet.

### 8.4 Why the plain runs crash: troughs too deep, not waves too large

**At the crash** (`scripts/structured-closure/crash_diag.py`, the first 10 runs). Every run fails the same way: a trough
drains to a near-dry spot, h ≈ 0.005–0.03 with q ≈ 0, far below the training data (0.1st percentile of h: 0.278;
the DNS minima of these cases are 0.22–0.44). There the closure is evaluated outside its range (0.3–40 % of the
cells out of range in h at the last state), the closure itself is small (|S| ≤ 0.4) while Lavalle's drag 3q/h²
reaches 10–300, and the run ends in an explosion of q at the dry spot. Where the crash file catches the onset, the
minimum goes from ~0.2–0.3 to < 0.02 in 2–19 time units; in 6 runs the dry spot already persisted for more than
the 20 stored time units.

**Before the crash** (`scripts/structured-closure/crash_amplitude.py`: per 100 time units, 20 < x < 760, the 99.9th
and 0.1st percentiles of h, std h and the 90th percentile of the crest heights, against the DNS of the same case;
the inlet phases differ, so only statistics compare). The waves do **not** overgrow first. What departs from the
DNS first is the trough depth:

| run, window | min h: DNS / crashed / Lavalle | max h: DNS / crashed | crest p90: DNS / crashed |
|---|---|---|---|
| Re120 Ca0.02 β90 (σ 0.5, λ₁ 1), t 100–200 | 0.50 / 0.25 / 0.51 | 1.88 / 1.71 | 1.83 / 1.51 |
| Re120 Ca0.02 β90 (σ 0.25, λ₁ 1), t 100–200 | 0.50 / 0.27 / 0.51 | 1.88 / 1.62 | 1.83 / 1.48 |
| Re80 Ca0.01 β90 (σ 0.5, λ₁ 1), t 100–300 | 0.40–0.30 / 0.21–0.19 / 0.27–0.19 | 1.93–2.14 / 1.62–1.92 | 1.87–1.96 / 1.43–1.58 |

- std h matches the DNS to ~10–20 %, so the wave energy is about right; crests are at or below the DNS, troughs
  much deeper: the **wave shape** is wrong, not its size. Max h and std jump (to 2.7–3.7) only once min h ≈ 0.01,
  i.e. as a consequence of the dry spot.
- Plain Lavalle also has troughs at or below the DNS minimum in several cases (0.17–0.26 in Re80 β90, Re120 β45)
  with far too small waves (max h 1.2–1.7 against 1.9–2.7). The closure lifts the amplitude to the DNS level but
  keeps the too-deep troughs, which then reach h < 0.2, where there is no training data.
- Some runs follow the DNS in all four statistics for a long time and then dry out within one window (σ 0.5 λ₁ 0.1
  on Re200 β6.4 to t = 500, crash at 570; σ 0.5 λ₁ 1 on Re120 Ca0.01 β45 to t = 500): single rare troughs rather
  than a gradual drift.
- The 1-step lumped model collapses the same way in the same cases (Re200 β6.4 at t ≈ 300, Re120 Ca0.02 β90 at
  t ≈ 300–400).

Caveats: before t ≈ 300 the film is still spinning up, each window is one realisation, and the finding rests on
10 crashes in 5 cases at 100-unit resolution.

**Consequences for the fix.** Clamping h or q in the ROM state would break conservation and hide a wrong wave
shape (the DNS never goes below h ≈ 0.2). An amplitude or power penalty would not target it either, since the wave
energy is about right. The quantity to correct is the trough minimum: (i) the `_sg` safeguard (input clamp to the
training range, taper of S to zero between h = 0.25 and 0.15) as the runtime guard, which acts just where these
troughs leave the data; (ii) a training term on the trough region (the thinnest points, the capillary minima ahead
of the crests); (iii) the rollout loss (§9), which sees troughs deepen along a trajectory.

### 8.5 Two more crashes: a pile-up behind a dry patch, and the first safeguarded crash

**Burst σ 0.5, λ₁ 0.1 on Re20 Ca0.01 β45 (plain, t = 769.5).** Same start as §8.4, different end. A stretch
x = 692–740 near the outlet is near-dry (h down to 0.023, q ≈ 0) and almost stationary over the last 20 stored
time units; 8.7 % of the cells are below the training range in h. Fluid arriving from upstream piles up against it:
at x ≈ 670–680 the film goes from h ≈ 0.7 to a hump of h ≈ 4.5 (q ≈ 3.5; training maximum h 2.34) within one time
unit (t 767.7 → 768.7), and the steep front of that hump goes non-finite at x = 671. The run blows up at the pile-up,
not at the thinnest cell.

**`mlp_s0.25_L0_seed0_sg` on Re40 Ca0.04 β45 (safeguarded, t = 611.2; job 54653955).** The first `_sg` run to
crash. This model was trained without the OS constraint (λ_lin = 0); its plain twin crashed at t = 98. Here the
mechanism is the one §8.4 ruled out for the burst models: **the waves overgrow from the start**.

| t | DNS crest p90 / min h / std | `_sg` L0 crest p90 / min h / std |
|---|---|---|
| 0–100 | 1.54 / 0.59 / 0.056 | 2.50 / 0.12 / 0.108 |
| 100–200 | 1.98 / 0.47 / 0.23 | 2.99 / 0.036 / 0.58 |
| 200–600 | ≈ 2.0 / 0.43–0.46 / 0.36 | ≈ 3.1 / 0.03 / 0.73–0.81 |

- Lavalle and `mlp_s0.25_L10_seed0_sg` (same σ, λ_lin = 10) keep min h at 0.31–0.52 in the same case and survive.
- For ~500 time units the film is broken into near-dry spots and pools: at the last state 24 % of the cells are below
  the h clamp (0.209), 2 % above it (2.73), h from 0.012 to 3.27. Near x = 654 a pool (h ≈ 1.85, backflow q down to
  −0.28) sits beside a dry spot (h ≈ 0.011) with |h_x| ≈ 2.6, almost unchanged from t ≈ 591 to 610.
- At t ≈ 610.4 a wave (h ≈ 3, q ≈ 2.9) arrives from x ≈ 640, hits the pool edge and goes non-finite at x ≈ 654.
  At h = 0.012 the taper (0.15–0.25) has set S = 0, so the base Lavalle equations were stepping the near-dry edge
  alone. (`crash_diag.py` prints the raw network output, not the safeguarded S.)

**What the two add to §8.4.**
1. The model is the root cause in every crash so far, in two ways: too-deep troughs (burst and lumped models, with
   the OS constraint) or too-strong wave growth (L0, without it). Both drive the film below the training range.
2. The safeguard stops the network extrapolating but cannot repair a state that is already wrong; here it delayed
   the crash from t = 98 to 611. A ROM that lives with near-dry spots eventually meets a configuration the base
   solver cannot step.
3. So no state clamp: keep λ_lin > 0, and correct the trough depth in training (trough term or rollout loss).

### 8.6 The burst broadband result (job 54643510, 55 of 56 runs)

**Survival.** 12 of the 27 finished plain runs crashed (the σ 0.5 models in 5 of 7 cases each); some plain survivors
are far off (PDF distance 0.995 on Re40, 1.07 with crests ×1.5 on Re80 β90). **27 of 28 `_sg` runs survived.**

**Accuracy** (`broadband.py analyse`, t ≥ 1000; PDF distance of h against the DNS / crest ratio):

| closure | Re20 | Re40 Ca0.04 | Re80 β6.4 | Re80 β90 | Re120 β45 | Re120 Ca0.02 β90 | Re200 β6.4 | mean |
|---|---|---|---|---|---|---|---|---|
| Lavalle | 0.136 | 0.195 | 0.106 | 0.316 | 0.293 | 0.277 | 0.291 | 0.230 |
| lumped σ 0.5 `_sg` | **0.016** | 0.042 | 0.070 | 0.099 | 0.048 | 0.111 | 0.173 | **0.080** |
| lumped σ 0.25 `_sg` | 0.103 | 0.085 | 0.127 | **0.059** | 0.052 | 0.149 | 0.177 | 0.107 |
| burst σ 0.5 λ₁ 0.1 `_sg` | 0.101 | 0.663 | **0.068** | 0.114 | 0.177 | 0.206 | 0.281 | 0.230 |
| burst σ 0.5 λ₁ 1 `_sg` | 0.039 | 0.315 | 0.117 | 0.164 | 0.081 | crash (1664) | 0.137 | 0.142 (6) |
| burst σ 0.25 λ₁ 0.1 `_sg` | 0.052 | **0.037** | 0.076 | 0.144 | 0.112 | 0.165 | **0.128** | 0.102 |
| burst σ 0.25 λ₁ 1 `_sg` | 0.043 | 0.084 | 0.077 | 0.248 | **0.038** | **0.061** | 0.174 | 0.104 |

- **The burst targets do not beat the 1-step lumped model.** At σ 0.25 they tie with it (0.102–0.104 against
  0.107); at σ 0.5 they are worse (0.142, 0.230 against 0.080). The burst σ 0.25 λ₁ 1 model is the best closure on
  the two Re 120 cases, but no burst model is better on average.
- **Troughs** (0.1st percentile of h for t ≥ 1000; DNS 0.23–0.44): the lumped and burst σ 0.25 `_sg` runs keep the
  minimum at 0.19–0.45, like Lavalle. The burst σ 0.5 `_sg` runs still dig too-deep troughs: Re40 Ca0.04 0.06–0.08
  with 9–16 % of the cells below h = 0.2, and λ₁ 0.1 also on Re120 β45 (0.056) and Re120 β90 (0.069). The taper keeps
  these runs alive; it does not restore the trough depth.

**The one `_sg` crash is a new failure: the film drains out.** `mlp_burst_s0.5_o1_sg` on Re120 Ca0.02 β90 follows
the DNS statistics to t ≈ 1000. A dry spot then forms near the outlet (x ≈ 690), the mean flow rate over
20 < x < 760 falls from 1.0 and reverses (mean q −2.9 at t ≈ 1330), the film flows out through the inlet, and mean h
falls from ~1.2 to 0.1; at the crash (t = 1664) 96–98 % of the cells are below the h clamp.

**What drives the drain-out: the safeguard's clamp corner.** `scripts/structured-closure/drain_diag.py` rebuilds the
safeguarded S exactly as `FlatMLPClosure` applies it and compares −S_sg with Lavalle's q-RHS terms (t = 900–1400):

- Until t ≈ 1000 the domain mean of −S_sg is ~0. While mean q falls (t ≈ 1140–1320) it is −0.013 to −0.12, against
  +0.007 to +0.046 for gravity minus drag; flux, viscous and capillary terms average ~0.
- In wet backflowing cells (h > 0.25, q < 0) gravity minus drag gives +0.07 to +0.09 and −S_sg −0.06 to −0.30.
- These cells are thick, slow pools: median h ≈ 2.85–2.94, q ≈ −3 to −6, so q − h³ ≈ −27 against the clamp
  −14.59. 58–71 % are clamped in h (> 2.73) and 70–87 % in q − h³. Wet cells above the h clamp grow from 1.5 %
  (t 1040) to 20 % (1240) and 67 % (1400).
- At the clamp corner the network's sign flips. Force −S at h = 2.73, zero gradients:

  | q − h³ | 0 | −2 | −5 | −10 | −14.59 (clamp) |
  |---|---|---|---|---|---|
  | −S | 0 | +0.08 | +0.26 | +0.48 | **−0.50** |

  Up to −10 the closure pushes a slow film forward, as it should; at the clamp (the 0.1st percentile of the training
  data) it pushes backward with ~0.5, more than gravity minus drag at h ≈ 2.9 (drag ∝ 1/h²).

The loop: a backflowing pool is clamped to the corner, the corner pushes it backward, it gets faster and thicker and
stays at the corner, and the film leaves through the inlet. Clamping each input to its own range evaluates the
network at a combination (h = 2.73, q − h³ = −14.59) at the edge of the data, where it is unreliable. Safer: fade the
closure to zero whenever any input leaves its range (as the thin-film taper does), or clamp (h, q − h³) jointly.

### 8.7 How the window half-width Δ changes the targets

`scripts/burst/delta_qoi.py` (job 54679534): 5 bursts per training case (Δ ≤ 0.49) and the four dense profile runs
(10 time units, Δ ≤ 2; Re20 and Re120 β45 are held-out cases). Window targets for any Δ come from
`build_window_targets.build_runs(rhs=True)` (the full-burst Y matches the stored training Y to ≤ 1.3e-6).
Figures: `docs/meetings/2026-12-08/delta_fig*.png` (not in git).

1. **Budget closure (fig 1).** The raw momentum residual falls with Δ, from 0.012–0.12 at one step to 0.004–0.03 at
   Δ = 0.49. After the G_0.5 filter it is almost flat in Δ: the filter already removes most of the ∂ₜ noise. The
   exceptions are Re10 Ca0.01 (0.12 → 0.08) and the dense Re40 Ca0.002 run (0.05 → 0.016).
2. **What the window removes (fig 2).** var(S̄1_Δ)/var(S1) is 0.98 at Δ = 0.1 and a median 0.78 at Δ = 0.49
   (0.30–0.93 by case; the low-We cases lose the most). The frozen-wave estimate Σ P(k) sinc²(ckΔ)/Σ P(k), with c
   from the burst cross-correlation (1.6–2.9), follows the measured curves to ~0.05–0.1. So §4.3's "the window
   weakly constrains the ripple part" is quantified: at our Δ a fifth of the S variance (up to 70 % at low We) is
   seen only by the one-step term.
3. **Window against averaged one-step target (fig 3).** corr(Y_Δ, S̄1_Δ) = 1.000 at every Δ in 13 of 14 cases;
   Re10 Ca0.01 stays at 0.79 for every Δ, so its mismatch is in the extraction, not in ∂ₜ.
4. **Models (fig 4).** The window NRMSE of every model falls only slowly with Δ (lumped σ 0.5: 0.29 → 0.25 on the
   training cases). On the held-out dense cases the lumped σ 0.5 model is best at every Δ (0.20–0.27); burst σ 0.5
   λ₁ 1 is worst (~0.6). Beyond Δ ≈ 1 all NRMSEs rise because Y_Δ itself shrinks.

**Reading.** With the σ 0.5 filter the one-step target is already nearly as clean as the window target in 13 of 14
cases, and the window throws away 20–70 % of the S variance. That explains why the window loss adds little (§8.3)
and why the burst models do not beat the 1-step lumped model a posteriori (§8.6).

### 8.8 The safeguard fix (`_sg2`): fade out of the training data instead of clamping

**Why the clamp fails.** In the training data the flow rate is tied to the thickness: for h > 1, q never falls below
~0.7 and grows with h (q ≈ 0.8–1.7 at h ≈ 1, 3.5–8.3 at h ≈ 2.55). A clamp on each input separately cannot see this
band, so a state far outside it (h 2.9, q −3) is moved to a point inside the per-input ranges but outside the data.

**The fix.** Keep the clamps and the thin-film taper, and multiply S by a smooth weight that is 1 inside the data
and 0 outside, so those cells run plain Lavalle:
- q band: q_lo(h) ≤ q ≤ q_hi(h), the 0.1 / 99.9 percentiles of q in h bins of 0.1 with ≥ 100 training points
  (0.25 ≤ h ≤ 2.55); the weight is smoothstep(1 − d/0.5), d = distance of q outside the band;
- thick film: the weight falls from 1 at h = 2.73 (top of the h clamp) to 0 at 2.98.

Code: `FlatMLPClosure` keys `env_h`, `env_qlo`, `env_qhi`, `env_dq`, `fade_h`; `safeguard.py` writes them for closure
names ending in `_sg2`. Offline: the weight is below 1 in 0.09 % of the training and 0.08 % of the held-out DNS
cells. Replaying the drain-out snapshots, the closure force in wet backflowing cells goes from −0.14 to −0.86 to ~0.

**Broadband (jobs 54844092 and 54867823, 21 runs; `rom/broadband/broadband_sg2.csv`).** PDF distance:

| closure | Re20 | Re40 c0.04 | Re80 β6.4 | Re80 β90 | Re120 β45 | Re120 β90 | Re200 | mean |
|---|---|---|---|---|---|---|---|---|
| Lavalle | 0.136 | 0.195 | 0.106 | 0.316 | 0.293 | 0.277 | 0.291 | 0.230 |
| lumped σ 0.5 `_sg` | 0.016 | 0.042 | 0.070 | 0.099 | 0.048 | 0.111 | 0.173 | 0.080 |
| lumped σ 0.5 `_sg2` | 0.015 | 0.043 | 0.070 | 0.098 | 0.048 | 0.115 | 0.179 | **0.081** |
| ΔC MLP σ 0.5 `_sg` | 0.052 | 0.307 | 0.042 | 0.077 | 0.063 | 0.064 | 0.264 | 0.124 |
| ΔC MLP σ 0.5 `_sg2` | 0.052 | 0.298 | 0.042 | 0.057 | 0.063 | 0.064 | 0.264 | 0.120 |
| burst σ 0.5 λ₁ 1 `_sg` | 0.039 | 0.315 | 0.117 | 0.164 | 0.081 | crash | 0.137 | 0.142 (6) |
| burst σ 0.5 λ₁ 1 `_sg2` | 0.038 | 0.042 | 0.117 | 0.163 | 0.081 | 0.067 | 0.134 | 0.092 |

- No crashes. The drain-out case runs to t = 2000 (0.067, crest ratio 0.91).
- Where the old safeguard already worked, the results move by ≤ 0.01 (largest: lumped Re200 0.173 → 0.179).
- The burst model's too-deep troughs on Re40 are gone: h p0.1 (t ≥ 1000) 0.06 → 0.38, wet cells below 0.2:
  16 % → 0; PDF distance 0.315 → 0.042. Its Re120 β90 trough is still thin (p0.1 0.09, 0.1 % of cells below 0.2).
  The lumped and ΔC models keep p0.1 at 0.22–0.43 on all cases (DNS 0.23–0.44).
- The lumped σ 0.5 model stays the best closure (0.081). `_sg2` replaces `_sg` as the safeguard of the reported
  model.

### 8.9 Oracle case, linear waves, seed 1, and models without the OS constraint (9 Dec)

Figures: `docs/meetings/2026-12-09/` (not in git): `oracle_snapshots(_noOS).png` (h(x) at t = 5, 20, 50, 100 after
the restart, one column per model over the DNS), `oracle_phase(_noOS).png` (x-shift, shifted h error, crest ratio over
time), `comb_both(_noOS).png` (growth −k_i and phase speed c = ω/k_r against ω at Re 20, 120, 200),
`comb_c_vs_growth.png` (growth against c). `comb_growth_fig.py --layout {growth,both,c_vs_growth}`.

**Oracle (Re120 Ca0.01 β45, 10 Hz, restart at t = 1800, 100 time units; plain models, no safeguard).**

| run | shift t 100 | shifted error t 20 / 50 / 100 | crest ratio | drift / c |
|---|---|---|---|---|
| Lavalle | −10.9 | 0.58 / 0.56 / 0.65 | 0.69 | −7.7 % |
| exact ΔM_x + ΔT_w | −1.9 | 0.21 / 0.17 / 0.44 | ~1.00 | −0.7 % |
| ΔC MLP σ 0.5 seed 0 | +3.1 | 0.35 / 0.40 / 0.53 | 1.00–1.11 | +1.4 % |
| ΔC MLP σ 0.5 seed 1 | +3.1 | 0.33 / 0.39 / 0.55 | 0.96–1.05 | +1.9 % |
| lumped σ 0.5 seed 0 | +3.2 | 0.42 / 0.41 / 0.57 | 0.89–1.01 | +2.5 % |
| lumped σ 0.5 seed 1 | **+16.7** | 0.34 / 0.55 / 0.71 | **0.77–0.95** | **+9.4 %** |
| lumped σ 0.25 seed 0 | +14.2 | 0.32 / 0.47 / 0.67 | 0.91–0.96 | +7.3 % |
| ΔC MLP σ 0.25 (OS) | −0.9 | 0.30 / 0.47 / 0.64 | 0.99–1.11 | −1.2 % |
| ΔC MLP σ 0.25, no OS | +1.5 | 0.37 / 0.49 / 0.47 | 1.03–1.12 | +0.5 % |

The lumped seed-0 model and the ΔC MLP are level on the oracle (lumped better at t = 5, 0.12 vs 0.17; ΔC slightly
better from t = 20; lumped crests a little low). Lumped seed 1 runs 9 % fast with crests 20 % low and is no better
than Lavalle by t = 100; the two ΔC seeds agree.

**Linear waves (comb).** All OS-constrained models (ΔC and lumped, both seeds) give the same linear waves: the
markers overlap, so the seed-1 drift on the oracle is nonlinear. They match OS growth and phase speed for ω ≲ 0.8 at
all three Re; at Re 120 and 200 above ω ≈ 0.8 the growth is too high (0.0125 vs OS 0.007 at ω 1.25, Re 120) and the
waves 3–5 % too fast. Lavalle has about half the OS growth at Re 120 and 200. The ΔC σ 0.25 model **without** the OS
constraint under-predicts growth at Re 20 above ω 0.5 and at Re 200 (≈ Lavalle, half of OS), overshoots the Re 120
peak slightly, but follows OS and the DNS better than the constrained models at high ω (growth and c).

**Broadband, seed 1 and no-OS** (`rom/broadband/broadband_lumped_seed1.csv`, `broadband_L0.csv`). Mean PDF distance:

| closure | mean |
|---|---|
| lumped σ 0.5 seed 0 `_sg` / `_sg2` | 0.080 / 0.081 (7) |
| lumped σ 0.5 seed 1 `_sg` | 0.216 (7); plain: 4 of 7 crash |
| lumped σ 0.25 seed 0 / seed 1 `_sg` | 0.107 / 0.182 (7) |
| ΔC σ 0.25 (OS) | 0.145 (6, without Re40) |
| ΔC σ 0.25, no OS | 0.093 (6); Re40 Ca0.04 crashes (t 98 plain, 611 `_sg`) |

Seed 1 of the lumped σ 0.5 model is much worse than seed 0: Re120 Ca0.02 β90 0.719 (crests 1.40), Re120 β45 0.134
(seed 0 0.048), Re80 β6.4 0.25 (0.07). **The lumped σ 0.5 result rests on one seed;** the paper needs a seed mean or
an ensemble.

**Running (9 Dec).**
- Seed 1 with `_sg2` on broadband (job 54936883): does the fixed safeguard recover Re120 β90?
- Oracle from t = 0 (job 54936498): flat film at t = 0, DNS inlet extended periodically (the 10 Hz inlet is periodic
  with T = 46.753 to 0.02 %), output only for 1800 ≤ t ≤ 1900; Lavalle, ΔC seeds 0/1, lumped seeds 0/1 (`_sg2`).
  New oracle keys `t_begin`, `inlet_period`, `save_from` (`oracle_forcing.hpp`); without them the old path runs.
- σ 0.5 models without the OS constraint (`run_sweep.sh SWEEP=noos`): `mlp_s0.5_L0_seed0` (trained),
  `mlp_lumped_s0.5_L0_seed0` (job 54938573), then ROM tests and `_sg2` broadband (chain 54938574, qos bala1s-b).

### 8.10 Seeds, more training data, and the ablations (10–11 Dec)

§8.9 ended with "the lumped σ 0.5 result rests on one seed". Between 9 and 11 Dec every model in the comparison got
five seeds, all with the `_sg2` safeguard, on the same seven held-out broadband cases (ROM from a flat film to
t = 2000, h-PDF Wasserstein distance over t ≥ 1000 divided by the DNS std; lower is better). All 161 broadband runs
(5 seeds × 5 models, minus the seed-0 runs already done, × 7 cases) finished; none crashed.

**What changed in the data.** The DNS store holds 36 complete cases; training used 15 (plus 7 held-out and 3
excluded). The 10 unused complete cases were added as `extra_development_cases` (`data.split(extended=True)`, 25
training cases, +51 % snapshots). Three of them are strongly capillary (We = Re·Ca = 0.04–0.08:
Re020_Ca0_002_θ90, Re040_Ca0_002_θ45, Re040_Ca0_002_θ6.4), the regime where the one-step ∂ₜq and the momentum budget
are least reliable (CLAUDE.md "Known gotchas"). A third split leaves those three out (`data.split(extended=True,
drop=...)`, `train.py --drop`, 22 cases). The safeguard's clip ranges and (h, q) envelope are now computed from each
run's own training cases (`safeguard.py` reads `train_cases` from the run's `config.json`), so a model trained on 22
cases is faded outside *its* data, not the 15-case data.

**Result** (seed mean ± sd over seeds 0–4):

| model | training cases | mean ± sd | per seed | Re120 β90 | Re200 β6.4 |
|---|---|---|---|---|---|
| Lavalle | – | 0.230 | – | 0.277 | 0.291 |
| lumped, OS | 15 | 0.121 ± 0.049 | 0.081 0.203 0.123 0.112 0.088 | 0.216 | 0.144 |
| lumped, no OS | 15 | 0.232 ± 0.059 | 0.164 0.322 0.253 0.211 0.212 | 0.363 | 0.079 |
| ΔC, OS | 15 | 0.170 ± 0.089 | 0.120 0.138 0.131 0.329 0.131 | 0.124 | 0.464 |
| lumped, OS | 25 | 0.130 ± 0.015 | 0.122 0.108 0.136 0.136 0.148 | 0.398 | 0.170 |
| lumped, OS | 22 | **0.104 ± 0.033** | 0.062 0.095 0.089 0.148 0.127 | 0.165 | 0.135 |

**What it means.**

1. *The seed spread is real and large.* Seed 0 of the 15-case lumped model (0.081) was the best of five, not
   typical; the mean is 0.121. Any claim in the paper uses the seed mean (or an ensemble), never seed 0.
2. *The OS constraint helps in closed loop, not only in the linear regime.* Without it the error doubles (0.232 vs
   0.121, about three standard errors apart), every no-OS seed is worse than four of the five OS seeds, and on average
   the no-OS models are no better than Lavalle. The seed-0 comparison in §8.9 (0.164 vs 0.081) understated the
   effect. The mechanism is the one in §6.2: without the penalty the linearisation is free, the linear growth of
   small waves is wrong (§8.9, comb), and in an open domain fed by inlet noise every wave starts linear, so a wrong
   growth rate changes which waves win and how tall they get.
3. *Lumped beats ΔC on robustness.* Four ΔC seeds are close to lumped (0.120–0.138), but seed 3 fails badly at Re40
   (0.80) and Re200 (1.14, crests 9 % high), and ΔC is poor at Re200 β6.4 in every seed (0.26–0.32 against 0.14). The
   lumped target is the whole residual RHS_ROM − ∂ₜq (§3.2); the ΔC model learns the four extracted terms and leaves
   whatever they miss (budget error, discretisation mismatch with the ROM) uncorrected, which matters most at the
   highest Re.
4. *More data helps only if it is good data.* The 25-case models have a third of the seed spread (sd 0.015) but are
   worse on Re120 β90 in every seed (0.28–0.48; waves too large, crests 11–22 % high). Dropping the three low-We cases
   removes the regression (0.398 → 0.165) and gives the best mean so far, 0.104, and the best single seed, 0.062. The
   low-We snapshots are not wrong on their own (no NaN, ordinary target rms 0.11–0.29), but their noisier ∂ₜq pulls
   the fit at small h and q, where the high-Re waves have their troughs. Against the 15-case models the gain is within
   the seed spread: the defensible claim is "at least as good, with more data".

**Proposed final model:** lumped target, OS penalty, `_sg2` safeguard, 22-case split; ΔC and no-OS as ablations
(paper Fig. 8). One caveat a referee will raise: the split was chosen by looking at held-out results. The validation
protocol in `docs/plans/flat-mlp-journal-plan.md` (oracle, dense restart of a training case, held-out time windows)
has to be applied to make that choice on training-side data.

## 9. Where this is going

1. ~~Gate S~~ (passed), ~~all 470 bursts~~ (done), ~~targets~~ (done), ~~first sweep~~ (done, a priori no gain).
2. ~~Broadband a posteriori of the burst models~~ (done, §8.6): **no gain over the 1-step lumped model** (tie at
   σ 0.25, worse at σ 0.5); the taper keeps the runs alive but not the trough depth. The Δ study (§8.7) explains why:
   with the σ 0.5 filter the one-step target is already clean. Fixing early stopping or training longer will not
   change this, so the window loss on its own is not pursued further.
3. ~~Diagnose the drain-out crash~~ (done, §8.6: the per-input clamp evaluates the network at a corner where it
   pushes backward). ~~Fix the safeguard~~ (done, §8.8: `_sg2` fades the closure outside the training band in (h, q);
   no crashes, no loss where `_sg` worked). ~~Seeds of the lumped model with `_sg2`~~ (done, §8.10: 0.121 ± 0.049
   over 5 seeds). ~~Does the OS constraint help a posteriori?~~ (yes, §8.10: error doubles without it). The trough
   depth of the burst models (a trough term in training) is now a minor issue.
4. ~~More training data~~ (done, §8.10): 22-case split (the 10 unused complete cases minus three low-We ones) gives
   the best mean, 0.104 ± 0.033. **Open:** choose the final model on the validation protocol, not on held-out cases.
5. **Rollout loss.** A differentiable PyTorch copy of the ROM step (the replica RHS + RK4), run K steps from a DNS
   burst profile, and penalise
   $$\mathcal L_{\mathrm{roll}} = \sum_{k=1}^{K}\big\|\mathbf u_{\mathrm{ROM}}(t_0 + k\,\Delta t) - \mathbf u_{\mathrm{DNS}}(t_0 + k\,\Delta t)\big\|^2 ,$$
   which removes the teacher-forcing gap of §5.2. The 100 profiles per burst are exactly the reference trajectory
   it needs, which is the second reason the bursts are dense in time.

The goal for Paper 1 is the a posteriori accuracy of the best ML-augmented ROM; this line of work is a bet that a
cleaner target (lumped, windowed) plus a trajectory loss beats the term-by-term closures.

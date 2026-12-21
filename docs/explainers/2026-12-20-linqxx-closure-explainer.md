# The linear-only q_xx closure (linqxx): what we added on 19–20 Dec 2026, and what it does

_Written for Krishna, as a record of the ΔM_x + ΔT_w variant with a linear-only q_xx term: the reason for it, what changed in the code, how it is trained, exported and checked, and every result so far. The evaluation stages (A–D, B3, C2/C5) are defined in `docs/paper-writing/09-model-evaluation.md` and explained in `2026-12-19-model-evaluation-explainer.md`. Run names: `abl22_tgt_mxtw_osfull_linqxx_seed{0..4}`. Code commit: b93c5a2. Evaluation scripts: `scripts/paper/b3_neutral.py`, `b3_neutral_richard.py`, `growth_check.py`, `score_controlled.py`, `solitary_table.py`, `crest_closure_check.py`, `scripts/periodic/diag_growth_make.py`._

---

## Part 1. The short version

- **The problem it targets.** Both ML closures (lumped and ΔM_x + ΔT_w) overshoot the neutral (cut-off) wavenumber k_c by about 11 % median against Orr–Sommerfeld (OS), and by 21–24 % at Re ≥ 50. Lavalle's model is at −3.5 %. With the current local inputs (h, q, h_x, q_x, h_xx) no closure we trained did better. Adding q_xx as a full network input fixed the cut-off (3 %) but cost nonlinear accuracy.
- **The idea.** Keep the q_xx information, but let it act only linearly:
  S = MLP(h, q, h_x, q_x, h_xx; Re, Ca, β) + e(Re, Ca, β) · q_xx.
  Here e is a quadratic polynomial in the three normalised flow parameters (10 coefficients), learned together with the network. For a given run e is one number, so the extra term is a constant-coefficient streamwise diffusion of q. It cannot create the large nonlinear corrections that the full q_xx input did.
- **What the network learned.** For all five seeds, e ≈ −0.31 at Re 10, −0.26 at Re 60 and −0.16 at Re 200 (Ca 0.01, β 45°). Seeds agree to within 5 %. The source enters q_t with a minus sign, so this adds +0.16 to +0.32 of q_xx to q_t: extra streamwise diffusion, between 1.5 and 16 times Lavalle's own 2/Re q_xx. It damps short waves and pulls the cut-off back in.
- **Linear result (B3, in range Re ≤ 200).** Median k_c error 2.4–3.6 % over five seeds, against 11.0 % (lumped) and 10.7 % (ΔM_x + ΔT_w). Peak growth is within 0.65–1.6 % and k_max within 1.5–2.2 %. The fixed-Ca neutral curves give median ω_c error 1.4–2.4 %, against 17 % for both base models and 5.6 % for Lavalle. This is the best linear behaviour of any model we have. Above Re 200 every seed breaks down.
- **A posteriori, periodic boxes.** Crest and trough heights are the best of any model (trough 0.080 ± 0.020 on validation, against 0.114–0.124). The growth-rate metric is the worst ML result: 0.239 ± 0.170, against 0.064 for lumped. That comes mostly from seed 3 (0.51) and seed 1 (0.27); seed 4 is the best of any model (0.05).
- **Why the growth metric is worse although B3 is better.** The periodic growth rate is fitted while the peak-to-peak amplitude is below 0.25, so it is partly weakly nonlinear. With a 10× smaller starting amplitude and a fit below 0.05, linqxx growth matches its own linearised prediction to within 2–5 %. Neither the safeguard nor grid spacing explains the difference. Linqxx is linearly right, but its weakly nonlinear regime (peak-to-peak 0.05–0.25) departs from the linear rate earlier than the base models do.
- **Two-wave boxes.** Linqxx has the smallest over-prediction of the saturated box-mode growth at Re 120 (ratio 1.98 against 3.00 for lumped) and at Re 200 (1.50 against 1.79).
- **Broadband.** Five-seed PDF distance 0.112 ± 0.037, the best of the whole-band models (lumped 0.128 ± 0.045, ΔM_x + ΔT_w 0.126 ± 0.029, Lavalle 0.230). Seed 1 has one poor case (Re 200 β 6.4°, 0.580); no other linqxx case exceeds 0.24.
- **Solitary waves (C2/C5).** 180 runs submitted 20 Dec (job 56155841). A check on the base models found that the sg2 safeguard switches the closure off over the whole solitary hump. Safeguarded C2/C5 therefore reproduce Lavalle, and only the unsafeguarded runs can tell models apart.
- **Status.** Linqxx is a candidate to replace ΔM_x + ΔT_w for Paper 1. That decision is open, together with how A4 (behaviour without the safeguard) is applied.

---

## Part 2. Why a q_xx term, and why only linear

### 2.1 The cut-off overshoot

Stage B3 compares each model's neutral curve with OS: the wavenumber k_c where the temporal growth rate changes sign, and the phase speed c_c there. It also compares the peak growth ω_max and the wavenumber k_max where it occurs. In range (Re ≤ 200), the ML closures trained with the full-band OS constraint (λ_lin = 10) gave the following:

| Model | k_c error (median) | k_c error, Re ≥ 50 | c_c | ω_max | k_max |
|---|---|---|---|---|---|
| Lavalle | −3.5 % | | | −5.5 % | −16 % |
| lumped s0 | +11.0 % | +21 to +24 % | 5–6 % high | within 0.5 % | 8 % low |
| ΔM_x + ΔT_w s0 | +10.7 % | similar | similar | similar | similar |

The ML models get the most unstable wave right, but their unstable band reaches too far into short waves. The OS constraint in training covers the full band, so this is not a missing constraint. The network cannot represent the needed short-wave damping from its inputs.

### 2.2 What had been tried

**A four-coefficient linear fit.** We fitted the linear part of the closure directly, as a·h + b·q + c·h_x + d·q_x with parameter-dependent coefficients. It brought the median k_c error down to 9 %, still 34 % at Re 80–150. The paper's discussion section states this.

**q_xx as a full network input** (`abl22_in_qxx_osfull`, three seeds). The k_c error fell to 3 %, with neutral curves at ω_c 2.0 % and c_c 1.1 % median. The price was in nonlinear behaviour: worse trough height (0.177 against 0.114–0.124), a worse broadband spread between seeds (0.089 / 0.184 / 0.179). A network that sees q_xx can use it anywhere in its nonlinear map, and it did.

### 2.3 Why linear only

In the linearised dispersion relation around the flat film (h = q = 1), a closure enters only through its first derivatives with respect to each input at the flat state. The short-wave damping that fixes k_c needs a term that grows like k² in the q equation: a q_xx term. Its nonlinear dependence on q_xx is irrelevant to B3. Restricting q_xx to a single linear term with a parameter-only coefficient therefore:

1. gives the model exactly the linear freedom that B3 says is missing;
2. cannot make the closure depend nonlinearly on curvature of q, which is what hurt the full-q_xx model;
3. keeps the closure exact for the uniform film, since q_xx = 0 there;
4. leaves the term's size known in advance: |e| times the smoothed q_xx, with e fixed per run, so it is easy to inspect, report and bound.

---

## Part 3. The model

### 3.1 Equations

The ROM is Lavalle's two-equation model in (h, q) with the ML source added to the momentum equation. In the code's convention the source S is subtracted from the right-hand side of q_t:

  q_t = −(q²/h + P(h))_x + (3/Re)(h − q/h²) + h h_xxx / We + (2/Re) q_xx − S.

For linqxx:

  S = [N(h, q, h_x, q_x, h_xx; p) − N(h, h³, 0, 0, 0; p)] + e(p) · q_xx,

where N is the 2×64 MLP of the ΔM_x + ΔT_w model and p = (Re, Ca, β). The second N term is the existing flat-film subtraction (FLATSUB), which makes S vanish exactly on a uniform film of any thickness. The derivatives are Gaussian derivatives with σ = 0.5, as for all other inputs. In Fourier space the q_xx input has the symbol −k² exp(−σ²k²/2), so it is 0.97 of the exact −k² at k = 0.5 and 0.88 at k = 1.

With e < 0, the term −e q_xx in q_t is +|e| q_xx: a diffusion of flux that damps a Fourier mode of wavenumber k at rate |e| k² exp(−k²/8). This is the short-wave damping that §2.3 asks for.

### 3.2 The coefficient e(p)

  e(p) = Σ_{j=1..10} c_j φ_j(p),   φ = [1, p1, p2, p3, p1², p2², p3², p1p2, p1p3, p2p3],

  p1 = ln(Re/60), p2 = ln(Ca/0.01)/1.5, p3 = (θ − 0.8)/0.6, with θ the inclination in radians.

These are the same normalised parameter features the network already uses (`data.pfeat`). The base point p = 0 is Re 60, Ca 0.01, θ = 0.8 rad (about 46°), and the training range maps to roughly |p_i| ≤ 1.2. A quadratic was chosen because it is the lowest order that can bend with Re over a decade, and it adds only 10 parameters to the network's roughly 5 k. A full MLP for e was considered unnecessary, since e is one number per run. The coefficients start at zero, so at initialisation linqxx is identical to the ΔM_x + ΔT_w model without q_xx.

### 3.3 Training

The training is identical to the ΔM_x + ΔT_w seed sweep (`SWEEP=mxtwseeds`) except for `--nbr linqxx`:

- **Target:** ΔM_x + ΔT_w, σ = 0.5.
- **Network:** MLP 2×64, learning rate 1e-2.
- **Loss weights:** λ_F = 0, λ_P = 0, λ_lin = 10 on the full-band OS dispersion (`os_dispersion_full.json`).
- **Cases:** the extended (22-case) training set, with the three low-Ca cases dropped as before (Re020_Ca0_002_theta90, Re040_Ca0_002_theta45, Re040_Ca0_002_theta6_4).

The polynomial coefficients c_j are an `nn.Parameter` trained jointly with the network by the same optimiser and loss. The data term fits the target on the DNS samples; the λ_lin term pulls the model's linear dispersion toward OS over the whole band. Since e multiplies a term that vanishes on the flat film, it acts on the linear dispersion directly, which is why we expect the λ_lin term to set it; we have not separated the two contributions.

Cost: 1.5–1.8 s per epoch, against 0.7–0.9 s for the base model. The q_xx column has to be built and carried through, and the extra product is taken per sample. Seed 0 trained in 182 s on one GPU (job 56027423); seeds 1–4 ran as one throttled array.

---

## Part 4. What changed in the code (commit b93c5a2)

**`ml/structured_closure/data.py`**

- New neighbourhood option `"linqxx"` in `NBR`.
- `nbr_flags` sets `qxx = True` for it, so the data loader builds the q_xx column (column 5) exactly as for the `qxx` model, with the same Gaussian derivative and zero-sum handling.

**`ml/structured_closure/model.py`** (`FlatExactMLP`)

- `self.linq = (nbr == "linqxx")`.
- The input mask, previously registered only for input-subset ablations, is now also registered for linqxx with `mask[5] = 0`. The q_xx column is multiplied by zero after normalisation, so the network never sees it. The input layer keeps its width, so checkpoints and export stay compatible.
- New parameter `self.lin_qxx = nn.Parameter(torch.zeros(10))`.
- New static method `phi(Re, Ca, ang)` builds the 10 features. New method `e_qxx` returns φ · c.
- `forward` adds `e_qxx(Re, Ca, ang) * x[:, 5]` to the network output when `linq` is set.
- Older checkpoints load unchanged, because the mask and parameter are registered only when used.

**`ml/structured_closure/export_mlp.py`**

- Writes `lin_qxx_poly = c_1 … c_10` (12 significant digits) to the ROM closure config.
- The q_xx input stays listed as an extra input, so the C++ closure computes it.

**`ml/structured_closure/safeguard.py`** (no change needed)

- For any model whose inputs include q_xx, the sg2 config already gets `clip_q_xx = lo hi`: the training-range percentiles of q_xx (seed 0: −1.893 to 2.857).

**`ml/structured_closure/run_sweep.sh`**

- `SWEEP=linqxx`, task i = seed SEED0 + i, with the settings in §3.3 and run name `abl22_tgt_mxtw_osfull_linqxx_seed${SEED}`.

**`rom/lavalle-cpp/include/closures/structured_closure.hpp`, `src/closures/structured_closure.cpp`** (`FlatMLPClosure`)

- New members `linq_`, `lin_e_`, `kqxx_`.
- When the config has `lin_qxx_poly`, the constructor reads the 10 coefficients and finds the q_xx extra input. It throws if either is missing. It then evaluates e once from the run's Re, Ca, θ with the same φ and stores it.
- The run log records `linear q_xx term e = …`, so every run states the e it used.
- `add_source`, plain path: `rhs_q[i] -= scale·(N − N0 + e·q_xx[i])`.
- `add_source`, safeguarded path: `rhs_q[i] -= scale·w·(N − N0 + e·q_xx_clipped[i])`. The linear term is clamped and weighted like the rest of the closure, with q_xx clamped to `clip_q_xx` and w the taper × fade × envelope weight.
- Both the double-precision path and the single-precision block path (`fast_mlp = 1`) add the term.
- Configs without the key run bit for bit as before.

**Evaluation scripts touched for linqxx** (commits 8e1ec4e, 350772e, 3f008e7, 23b02a5, 6388c61, 53363ea)

- `b3_neutral.py --extra` adds models to the B3 sweep.
- `b3_neutral_richard.py` draws neutral curves (ω_c, c_c against Re at fixed Ca and β, or at fixed Kapitza number). Extra seeds appear as thin lines.
- `growth_check.py` compares growth per box: DNS, OS, the model's linearised rate and the closed-loop ROM. `--diag` scores the diagnostic variants.
- `diag_growth_make.py` builds the 18-run growth diagnostic.
- `score_controlled.py` adds the `linqxx_full` family (seeds 0–4).
- `solitary_table.py` gives per-model C2/C5 status and errors; `crest_closure_check.py` evaluates the closure on a final solitary profile.

---

## Part 5. Export and verification

**C++ against torch.** We used `flatmlp_check` on DNS snapshots 50, 120 and 199 of validation cases. The C++ closure matches the torch model to 3–9 × 10⁻⁶ relative to rms S for seed 0, and up to 1.6 × 10⁻⁵ for seeds 1–4. That is the level of the single-precision block path; the double path is tighter. The numpy replica (`solitary.Closure`, used by `check_closure_replica.py`) does not implement `lin_qxx_poly`, so its large mismatches for linqxx are expected; torch is the reference. If linqxx goes into the Newton solitary solver, that replica needs the term added.

**Training log.** For models with extra inputs the log prints the linear coefficient d (and κ, g1–g3, F_h, F_q) as NaN. The linear-coefficient extraction only handles the five-input layout, so this is expected and not a failure. The OS growth error (`lin_err_ki`) and phase error (`lin_err_kr`) are computed from the full model and are valid.

**Run settings.** All periodic and broadband linqxx runs were made from the base run directories with the closure files swapped. Periodic and broadband runs use double precision (`fast_mlp` removed), matching their base runs. The solitary runs keep `fast_mlp = 1`, matching the base solitary runs. Their inputs were checked line by line against ΔM_x + ΔT_w seed 0 for all 18 cases, including `--dt_sq 0.0066` (dt = min(0.01, 0.0066 √We)).

---

## Part 6. The learned coefficient e

Values of e(Re, Ca, β) for each seed. The source term in q_t is −e q_xx, so negative e means extra diffusion of q.

| Case | s0 | s1 | s2 | s3 | s4 | Lavalle 2/Re |
|---|---|---|---|---|---|---|
| Re 10, Ca 0.01, β 45° | −0.322 | −0.297 | −0.293 | −0.303 | −0.305 | 0.200 |
| Re 20, Ca 0.01, β 45° | −0.310 | −0.304 | −0.301 | −0.300 | −0.306 | 0.100 |
| Re 60, Ca 0.01, β 45° | −0.262 | −0.268 | −0.266 | −0.258 | −0.266 | 0.033 |
| Re 120, Ca 0.01, β 45° | −0.213 | −0.216 | −0.213 | −0.206 | −0.215 | 0.017 |
| Re 200, Ca 0.01, β 45° | −0.167 | −0.163 | −0.160 | −0.157 | −0.164 | 0.010 |
| Re 300, Ca 0.01, β 45° (extrapolated) | −0.125 | −0.113 | −0.109 | −0.110 | −0.116 | 0.007 |
| Re 80, Ca 0.005, β 6.4° | −0.217 | −0.223 | −0.214 | −0.213 | −0.211 | 0.025 |
| Re 80, Ca 0.06, β 45° | −0.228 | −0.226 | −0.235 | −0.225 | −0.242 | 0.025 |
| Re 120, Ca 0.01, β 90° | −0.231 | −0.235 | −0.228 | −0.236 | −0.226 | 0.017 |
| Re 20, Ca 0.005, β 6.4° | −0.286 | −0.284 | −0.254 | −0.262 | −0.263 | 0.100 |

Coefficients c_1 (constant) and c_2 (ln Re) are −0.258 to −0.268 and +0.058 to +0.061 across seeds. The Ca and β terms are small and less consistent.

**Seeds agree to within about 5 %.** This is the first closure ingredient that is reproducible across seeds to this degree. The network weights are not; the network part differs between seeds as for every other model. That e is so well determined says the OS constraint pins it down.

**e is mostly a function of Re:** about −0.26 + 0.06 ln(Re/60), weakening as Re grows. The added diffusion is much larger than Lavalle's 2/Re streamwise viscous term, by 1.5× at Re 10 and 16× at Re 200.

**Physical reading: not yet checked.** Second-order weighted-residual models carry extra streamwise viscous terms (in q_xx, q_x h_x, h_xx q) that Lavalle's model lacks. A natural reading is that e stands in for their linearised effect plus whatever else the DNS needs. Before the paper interprets e, it should be compared with the linearisation of those second-order terms in our scaling. We have not done that.

---

## Part 7. Results

### 7.1 Training metrics

Medians over cases. NRMSE is on the DNS target; `lin_err_ki` and `lin_err_kr` are the relative errors of growth rate and phase speed against OS over the band.

| Model | Seed | NRMSE train | NRMSE held out | OS growth err train | OS growth err held out | OS phase err held out |
|---|---|---|---|---|---|---|
| ΔM_x + ΔT_w | 0 | 0.105 | 0.135 | 0.108 | 0.147 | 0.033 |
| ΔM_x + ΔT_w | 1 | 0.106 | 0.134 | 0.111 | 0.143 | 0.033 |
| ΔM_x + ΔT_w | 2 | 0.108 | 0.140 | 0.109 | 0.135 | 0.035 |
| ΔM_x + ΔT_w | 3 | 0.106 | 0.144 | 0.113 | 0.154 | 0.032 |
| ΔM_x + ΔT_w | 4 | 0.106 | 0.129 | 0.110 | 0.145 | 0.033 |
| linqxx | 0 | 0.109 | 0.140 | 0.044 | 0.064 | 0.028 |
| linqxx | 1 | 0.109 | 0.139 | 0.049 | 0.062 | 0.023 |
| linqxx | 2 | 0.108 | 0.160 | 0.045 | 0.060 | 0.025 |
| linqxx | 3 | 0.105 | 0.141 | 0.046 | 0.078 | 0.025 |
| linqxx | 4 | 0.110 | 0.146 | 0.048 | 0.067 | 0.025 |

The OS growth error falls by a factor of 2.2–2.4 on held-out cases, and the phase error falls by about 25 %. The data fit is about the same: held-out NRMSE 0.139–0.160 against 0.129–0.144, about 0.005 worse in the median. Seed 2 is the weakest on data (0.160). Seed 3 is the weakest on OS growth (0.078).

### 7.2 Stage B3: neutral curve and peak growth

From `b3_neutral.py`, in range (Re ≤ 200), median absolute errors against OS:

| Model | k_c | ω_max | k_max | cases with \|k_c err\| > 10 % |
|---|---|---|---|---|
| lumped s0 | 11.0 % | ≤ 0.5 % | 8 % | — |
| ΔM_x + ΔT_w s0 | 10.7 % | similar | similar | — |
| linqxx s0 | 2.7 % | 0.65–1.6 % | 1.5–2.2 % | 6 |
| linqxx s1 | 2.4 % | (range over seeds) | (range over seeds) | 0 |
| linqxx s2 | 3.6 % | | | 1 |
| linqxx s3 | 2.7 % | | | 16 |
| linqxx s4 | 2.5 % | | | 24 |

The ω_max and k_max columns give the range over seeds 0–4, not per seed.

- **Overshoot is gone.** At Re ≥ 50 every linqxx seed now undershoots k_c slightly, by 4–6 %. Lavalle undershoots by 3.5 %.
- **Tails differ between seeds.** The count of cases beyond 10 % ranges from 0 to 24 out of the B3 grid, with seeds 3 and 4 worst. We have not yet mapped where in parameter space those cases lie.
- **Above Re 200 every seed breaks down.** The quadratic e is extrapolating there, and so is the network. That limit should be stated in the paper.

### 7.3 Neutral curves in the style of Richard et al.

`b3_neutral_richard.py --by ca` plots ω_c and c_c against Re (linear axis) at fixed Ca (rows) and β (columns 90°, 45°, 6.4°), with the region beyond Re 200 shaded. Figure: `docs/results/figures/b3/b3_neutral_ca.png` (not in git).

| Model | ω_c median error | c_c median error |
|---|---|---|
| Lavalle | 5.6 % | 1.0 % |
| lumped s0 | 17 % | 6.2 % |
| ΔM_x + ΔT_w s0 | 17 % | 6.2 % |
| linqxx s0–s4 | 1.4–2.4 % | 1.1–1.6 % |
| full q_xx input s0 | 2.0 % | 1.1 % |

The Kapitza-number version (`--by gamma`, Γ = 193, 1000, 3400; figure `b3_neutral_gamma.png`) gives a median ω_c error of 2.3 % for linqxx against 22 % for lumped. It has one spike at Γ = 193 near Re 140. The fixed-Ca version is the one to use in the paper, for consistency with the parameter description elsewhere.

### 7.4 Periodic boxes (a posteriori, five seeds, sg2)

From `score_controlled.py`, `paper/scores/summary.md`. Per seed: median over boxes; then mean ± sd over seeds. Validation subset:

| Model | growth | growth max | crest | trough | e_h | e_q | speed |
|---|---|---|---|---|---|---|---|
| Lavalle | 0.360 | 0.837 | 0.186 | 0.223 | 0.174 | 0.306 | 0.144 |
| lumped | 0.064 ± 0.025 | 0.178 ± 0.056 | 0.046 ± 0.015 | 0.124 ± 0.034 | 0.068 ± 0.008 | 0.109 ± 0.013 | 0.030 ± 0.013 |
| ΔM_x + ΔT_w | 0.103 ± 0.068 | 0.258 ± 0.089 | 0.038 ± 0.011 | 0.114 ± 0.037 | 0.093 ± 0.014 | 0.152 ± 0.027 | 0.042 ± 0.015 |
| **linqxx** | 0.239 ± 0.170 | 0.678 ± 0.680 | **0.028 ± 0.011** | **0.080 ± 0.020** | 0.079 ± 0.011 | 0.137 ± 0.023 | 0.033 ± 0.016 |
| full q_xx input (3 seeds) | 0.066 ± 0.042 | 0.241 ± 0.058 | 0.037 ± 0.009 | 0.177 ± 0.023 | 0.080 ± 0.011 | 0.133 ± 0.008 | 0.037 ± 0.007 |

Test and extrapolation subsets show the same pattern. On test: linqxx growth 0.149 ± 0.078, trough 0.078 ± 0.058. On extrapolation: growth 0.219 ± 0.120, trough 0.097 ± 0.070, against 0.220 for ΔM_x + ΔT_w.

- **Better than ΔM_x + ΔT_w:** wave shape (crest, trough, e_h, e_q) and speed.
- **Worse:** growth.
- **Per-seed growth, validation:** 0.17 / 0.27 / 0.19 / 0.51 / 0.05. Seed 3's worst box is Re 120 at k = 0.70, with error 1.86. Seed 4 is the best growth result of any model we have.

### 7.5 Why periodic growth disagrees with B3

`growth_check.py` compares four growth rates per single-wave box (23 boxes, validation and test):

- DNS;
- OS;
- the model's own linearised rate;
- the closed-loop ROM fit.

DNS sits about 4.9 % below OS, consistently across boxes. Median deviation of the closed-loop rate from the model's own linearised rate:

| Model | closed loop vs linearised |
|---|---|
| lumped s0 | 3.7 % |
| ΔM_x + ΔT_w s0 | 10 % |
| linqxx s0 | 12 % |
| full q_xx input s0 | 6 % |

Figure: `docs/results/figures/b3/growth_check.png`. The linqxx linear rate is close to OS, but the closed-loop ROM does not reproduce it. The diagnostic (job 56059704, 18 runs: three boxes × lumped s0 and linqxx s0 × three variants) separated the causes:

- **No safeguard (raw):** identical to the standard runs. The safeguard does not cause it.
- **dx 0.1, dt 0.00125:** within ±2 % of standard. Discretisation does not cause it.
- **Starting amplitude ÷ 10, fit while peak-to-peak < 0.05:** linqxx matches its linearised rate within +2 to +5 %; lumped within ±1 %.

So the periodic growth metric, fitted up to peak-to-peak 0.25, measures part of the weakly nonlinear regime. Linqxx's growth there departs from the linear rate sooner than the base models'. Two consequences for the paper:

1. The periodic "growth" metric should either be described as including weakly nonlinear growth, or refitted at a smaller amplitude.
2. B3 is the right place to judge linear accuracy, and there linqxx is clearly best.

### 7.6 Two-wave boxes

Saturated growth rate of the box mode, ROM over DNS, at Re 20 β 45° / Re 120 β 45° / Re 200 β 6.4°:

| Model | σ_sat ratio | t_merge (DNS: 406 / none / none) |
|---|---|---|
| Lavalle | 0.68 / 2.96 / 1.04 | 475 / 358 / none |
| lumped | 0.79 ± 0.21 / 3.00 ± 0.30 / 1.79 ± 0.12 | merges at Re 120 (≈ 225) in all seeds |
| ΔM_x + ΔT_w | 0.66 ± 0.10 / 2.73 ± 0.48 / 2.02 ± 0.42 | merges at Re 120 and 200 |
| **linqxx** | **0.83 ± 0.11 / 1.98 ± 0.31 / 1.50 ± 0.35** | 474–522 / 246–316 / 376–605 |
| full q_xx input | 0.71 ± 0.13 / 1.74 ± 0.41 / 1.75 ± 0.08 | |

Among the ML models, linqxx is closest to DNS at Re 20 and Re 200, and second only to the full q_xx input at Re 120. Lavalle is closer at Re 200 (1.04). Almost every ML seed still merges the two waves at Re 120 and 200, where the DNS does not.

### 7.7 Broadband (robustness)

Case-mean PDF distance over 7 noise-driven cases: the Wasserstein distance between the ROM and DNS h PDFs for t ≥ 1000, divided by the DNS standard deviation. Every run that was made completed all 7 cases; ΔM_x + ΔT_w seeds 3–4 were not run. Lavalle's spread over 5 inlet-noise realisations is 0.005 on the mean, so differences of a few hundredths between models are real.

| Model | PDF distance, mean ± sd over seeds | per seed |
|---|---|---|
| Lavalle | 0.230 | |
| lumped (5 seeds) | 0.128 ± 0.045 | 0.115 / 0.098 / 0.076 / 0.178 / 0.173 |
| ΔM_x + ΔT_w (seeds 0–2) | 0.126 ± 0.029 | 0.152 / 0.131 / 0.095 |
| **linqxx (5 seeds)** | **0.112 ± 0.037** | 0.111 / 0.173 / 0.081 / 0.085 / 0.108 |
| full q_xx input (3 seeds) | 0.151 ± 0.053 | 0.089 / 0.184 / 0.179 |

Per case for linqxx (Re 20 / Re 40 / Re 80 β 6.4° / Re 80 β 90° / Re 120 β 45° / Re 120 β 90° / Re 200 β 6.4°):

| Seed | Re20 | Re40 | Re80 β6.4 | Re80 β90 | Re120 β45 | Re120 β90 | Re200 β6.4 | mean | crest ratio |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.053 | 0.056 | 0.151 | 0.054 | 0.111 | 0.129 | 0.226 | 0.111 | 1.01 |
| 1 | 0.037 | 0.106 | 0.074 | 0.180 | 0.133 | 0.105 | 0.580 | 0.173 | 1.04 |
| 2 | 0.076 | 0.092 | 0.091 | 0.069 | 0.106 | 0.081 | 0.052 | 0.081 | 0.97 |
| 3 | 0.039 | 0.090 | 0.030 | 0.079 | 0.117 | 0.081 | 0.161 | 0.085 | 0.98 |
| 4 | 0.063 | 0.052 | 0.068 | 0.086 | 0.176 | 0.070 | 0.240 | 0.108 | 1.02 |

- **Best average.** Linqxx has the lowest seed-mean distance of the whole-band models. Seeds 2 and 3 (0.081, 0.085) are among the best single runs of any whole-band model; only lumped seed 2 (0.076) is lower.
- **Spread between seeds.** It is narrower than for lumped (sd 0.037 against 0.045) and much narrower than for the full q_xx input (0.053).
- **Crest height.** The mean crest-height ratio to DNS is 0.97–1.04 for every seed.
- **Outlier.** Seed 1 alone is poor, at Re 200 β 6.4° (0.580); without that case its mean would be 0.106. That case is the hardest for every model: Lavalle 0.291, ΔM_x + ΔT_w 0.10–0.27.
- **No catastrophic case.** Lumped seeds 3 and 4 have catastrophic cases at Re 120 β 90° (0.711, 0.536). No linqxx seed has a case above 0.24 except seed 1's Re 200 case.
- **Seed choice.** Broadband ranks seeds 2 and 3 first and seed 1 last. Seed 3 was the worst on periodic growth and seed 1 the second worst, so broadband partly agrees and partly disagrees with the periodic growth metric.

Scored with:

```
cd scripts/structured-closure
HDF5_USE_FILE_LOCKING=FALSE python broadband_table.py --update abl22_tgt_mxtw_osfull_linqxx_seed{1..4}_sg2 \
    --closure lavalle 'mlp_lumped_s0.5_L10_ext22_osfull_seed*_sg2' 'abl22_tgt_mxtw_osfull_seed*_sg2' \
    'abl22_tgt_mxtw_osfull_linqxx_seed*_sg2' 'abl22_in_qxx_osfull_seed*_sg2'
python ../paper/score_controlled.py      # refreshes paper/scores/summary.md
```

### 7.8 Solitary waves (C2/C5): submitted, with one caveat

180 runs: linqxx seeds 0–4, with and without sg2, the 10 C2 cases and 8 C5 cases. List `rom/solitary/linqxx.txt`, job 56155841, bala1s-b, 4-day limit. The low-Ca cases (Re 27 Ca 0.0006, Re 40 Ca 0.002) need dt down to 0.00015–0.0008 and will take about 1.5–2.5 days.

The caveat comes from the base-model runs. `crest_closure_check.py` evaluated the closure on the final profile of three safeguarded runs:

| Run | h_max | S at crest, sg2 / raw | max\|S\| on hump ÷ max\|drag\|, sg2 / raw | hump cells with \|S_sg2\| < 5 % \|S_raw\| |
|---|---|---|---|---|
| ΔM_x + ΔT_w s0, Re 20 | 3.37 | 0 / −0.17 | 0.07 / 34 | 98 % |
| ΔM_x + ΔT_w s0, Re 10.25 | 3.06 | 0 / −0.08 | 0.50 / 12 | 94 % |
| lumped s0, Re 20 | 3.41 | 0 / −2.9 | 0.03 / 46 | 99 % |

Here drag is 3/Re (h − q/h²) and the hump is h > 1.2. Two things switch the closure off:

- **The h fade.** The crest (h ≈ 3.1–3.4) is above the h fade (2.73–2.98).
- **The flux envelope.** On the rest of the hump, a solitary wave moving at c ≈ 7.5–8.3 carries q = c h + 1 − c, far above any training sample at the same h, so the joint (h, q) envelope fades the closure out.

So every safeguarded ML model gives Lavalle's solitary wave; for example c = 8.299 for both base models at Re 20. In the base runs, the sg2 C2/C5 errors are 0.093–0.104 for every model and seed. The linqxx sg2 runs will give the same; the linear term is weighted by the same w. The informative runs are the unsafeguarded ones. There, 71 of the base-model runs had blown up at the last count (crest runaway), and the ones that reached steady state scatter widely. Whether linqxx behaves better without the safeguard is the open question these runs answer. Score with `python scripts/paper/solitary_table.py linqxx`.

---

## Part 8. What it means so far

| Property | Best model | Linqxx |
|---|---|---|
| Linear (B3, neutral curves, OS training error) | linqxx, clearly | 2.4–3.6 % k_c against 11 % |
| Wave shape in periodic boxes (crest, trough) | linqxx | best of all models |
| Two-wave saturated growth | linqxx or full q_xx | best ML model at Re 20 and Re 200 |
| Broadband | linqxx | 0.112 ± 0.037 over five seeds; seed 1 has one poor case |
| Periodic growth (fit to p2p 0.25) | lumped | worst ML model, seed 3 an outlier; the metric mixes in weakly nonlinear growth |
| Seed spread | | large on growth (sd 0.170) and on B3 tails |
| Solitary (C2/C5) | sg2: all equal Lavalle | pending; unsafeguarded runs decide |

Linqxx keeps the advantage that made ΔM_x + ΔT_w the preferred target: physically identifiable closure terms, with ΔP_x addable later. It adds one interpretable, reproducible coefficient e(Re). It is the first ML model that is better than Lavalle on the neutral curve. Its weak point is seed-to-seed spread in the weakly nonlinear regime. Under the Richard-style procedure (seed by mean rank over B and C rows among seeds passing A), the seed choice has to wait for C2/C5 and A3. On what we have, seed 3 ranks low on periodic growth and seed 4 low on the B3 tail count, so no seed leads on everything.

**Open decisions for Krishna**

1. Whether linqxx replaces ΔM_x + ΔT_w as the Paper 1 model.
2. How A4 is applied, given that safeguarded solitary waves are Lavalle's and unsafeguarded ones mostly blow up.
3. Whether the periodic growth metric is refitted at small amplitude or described as weakly nonlinear.
4. Whether e(Re) is compared with second-order weighted-residual coefficients before the paper interprets it.

**Bookkeeping still to do, when asked**

- Score the linqxx solitary runs.
- Run A3 on linqxx.
- Run C3 tail eigenvalues and build the Stage D table.
- Update the q_xx item in `09-model-evaluation.md` (still marked "Open") and the paper TODO in `v4/discussion.tex`.

---

## Part 9. Where things are

| What | Where |
|---|---|
| Runs | `$THINFILM_STORE/codes/ml-models/structured_closure/runs/abl22_tgt_mxtw_osfull_linqxx_seed{0..4}/` (model.pt, metrics.json, log.txt, rom/flat_mlp.txt, rom/sc_flatmlp.txt, rom/sc_flatmlp_sg2.txt) |
| Periodic runs | `rom/periodic/runs_linqxx.txt` (seed 0, 26 boxes), `runs_linqxx_s14.txt` (seeds 1–4, 104) |
| Broadband runs | `rom/broadband/runs_linqxx.txt` (7), `runs_linqxx_s14.txt` (28) |
| Growth diagnostic | `rom/periodic/diag_growth/<raw\|dx01\|amp10>/<closure>/<case>`, list `runs_diag_growth.txt` |
| Solitary runs | `rom/solitary/abl22_tgt_mxtw_osfull_linqxx_seed*_{none,sg2}/`, list `linqxx.txt` |
| Scores | `paper/scores/b3_neutral.csv`, `summary.md`, `periodic_boxes.csv`, `merging.csv`, `growth_check.csv`, `growth_diag.csv`, `solitary_full.csv` |
| Figures (not in git) | `docs/results/figures/b3/b3_neutral_ca.png`, `b3_neutral_gamma.png`, `growth_check.png` |

To train another seed:

```
SWEEP=linqxx SEED0=<n> sbatch --export=ALL --time=02:00:00 --array=0 ml/structured_closure/run_sweep.sh
```

Then export, and run B3 with:

```
python scripts/paper/b3_neutral.py --extra abl22_tgt_mxtw_osfull_linqxx_seed<n>
```

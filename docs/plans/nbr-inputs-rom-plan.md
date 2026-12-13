# Neighbourhood inputs in the ROM: from probe to a posteriori (plan, 12 Dec 2026)

Follows plan B2 of `comoving-target-neighbourhood-plan.md`. The evidence so far (12 Dec explainer §4.4–4.5): with
the OS penalty (λ_lin = 10), the "both" inputs lower held-out a priori NRMSE from 0.288 ± 0.006 to 0.242 ± 0.009.
Every held-out case improves, and the final OS loss is lower. The question this plan answers is whether the gain
carries over to the ROM.

**Status (12 Dec): done, outcome negative. "both" is not adopted** (S5, explainer §4.7–4.9). S1–S4 passed. On
broadband the seed-mean error is 0.176 against 0.136 for production, lower on 2 of 7 cases. Production
(`mlp_lumped_s0.5_L10`, `_sg2`) stays the paper-1 model.

## 1. The model

Inputs (23): h, q, h_x, q_x, h_xx at σ 0.5; h_x, q_x, h_xx at σ 1.0; h and q at x + a for a = ±1, ±2, ±3 (in
h_N, linear interpolation); Re, Ca, angle. Flat reference: N(h, h³, 0, …, 0, h, h³ at every offset). This is still a
function of the local h only, so the ROM's N0 table works unchanged. Same network as now: 64 × 2, tanh, lumped
target, σ = 0.5 cache, λ_lin = 10.

## 2. Steps

**S1. Training in `train.py`** (the probe is standalone and is not the production path).
- Add `--nbr {none,ms,off,both}` (default none, so the current runs reproduce bit for bit). The input
  construction moves from `nbr_probe.py` into `data.py`; the generalised linearisation goes into `losses.py`.
  Model `NAMES` get the new names: `h_x_s1`, `q_x_s1`, `h_xx_s1`, `h_p1`, `q_p1`, `h_m1`, …
- Check: `train.py --nbr none` gives the same metrics as the current `_sg2` base run, and `--nbr both` matches the
  probe's held-out value (within the seed spread).
- Train "both", λ_lin = 10, 3 seeds, on the same split as the current production model. GPU array `%2`, about
  10 minutes in all.

**S2. Export and safeguard**
- `export_mlp.py`: write the new names, the second σ and the offsets (key `offsets = -3 -2 -1 1 2 3`) in the
  closure file.
- `safeguard.py`: clip ranges for the σ 1 derivatives from the training data. Offset h and q are clipped with the
  local `clip_h` / `clip_dq` (the same quantities). The q-band envelope and `fade_h` stay on the local (h, q).

**S3. C++ (`rom/lavalle-cpp` FlatMLPClosure)**
- Accept the new input names. Compute the σ 1 derivatives with a second `gauss_deriv_hN` call. Compute the offset
  fields by linear interpolation at x + a. Near the ends, where x + a leaves the domain, clamp to the last interior
  value. The training data have no such points (x0 = 50 and the probe's mask), and the closure is small there, but
  the treatment has to be fixed and stated.
- Keep the N0 table: its arguments are unchanged.
- Old closure files keep working, and the plain path stays bit for bit.

**S4. Checks before any production run**
- C++ against Python S on 3 snapshots (`tools/ml_check.cpp`): the same to machine precision away from the ends.
- `rom_tests.py`: uniform film (S = 0 exactly), comb, and OS dispersion against the Python linearisation.
- Cost: 3× the inputs, about 1.5–2× the time per step of the closure. Measure it on one case.

**S5. A posteriori** (as A4 of the earlier plan, on CPU, bala1s-b)
- Broadband `_sg2` on the 7 held-out cases (`broadband.py`), 3 seeds "both" against the 3 production seeds. About
  21 + 21 runs (production runs reused if they exist).
- Dense restarts and the oracle comparison on the held-out dense runs (Re20 β45, Re120 β45).
- **Decision:** adopt the model if the seed-mean broadband error is lower on most held-out cases and no case blows
  up or drains. The broadband seed spread (± 0.049) is large, so the decision uses seed means and per-case signs,
  not one number.
- **Outcome (12 Dec):**
  - **Broadband** (job 55456985, all 21 runs reached t_end, no crash or drain): seed-mean PDF distance 0.176 for
    "both" against 0.136 for production. "both" is lower on 2 of 7 cases (Re80 β6.4 clearly; Re120 β45 a tie) and
    wins 8 of 21 matched pairs. It is much worse at Re200 β6.4 (0.315 against 0.141) and Re120 β90 (0.423 against
    0.294).
  - **Dense restarts** (job 55456986): better at Re20, worse at Re120 (crest overshoot) and at Re40 Ca0.002 (an
    extended case, outside training).
  - **Oracle:** no gain.
  - **Decision: not adopted.** The interpolation mismatch between training and ROM offsets is ruled out
    (`offset_interp_check.py`). Crest growth from feedback through the neighbourhood inputs is untested.

**Side test, q_xx as an input (12 Dec, job 55452510; explainer §4.6):** adding q_xx to "both" makes the held-out
NRMSE worse (0.248 → 0.262), so the plan continues with "both" unchanged.

## 3. Order, cost and limits

S1 (half a day of code, ~10 min GPU) → S2 + S3 (about a day) → S4 (an hour of CPU) → S5 (one bala1s-b array,
a few hours). Each step's checks must pass before the next starts. If S4 fails twice, stop and report.

**Limits:** a priori NRMSE is against the noisy 2D-record target. Wider inputs might make the ROM less robust in
states outside the training data, and the clip ranges and envelope only partly guard against that. The 7 held-out
cases are the only test, so a posteriori results that are mixed between cases will be hard to call with 3 seeds.

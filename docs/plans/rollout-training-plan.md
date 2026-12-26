# Rollout training: fine-tune the closure through the ROM

Status: **Phase 0 run 26 Dec 2026: gate not passed (§3.1).** By the rule in §3 the plan stops here unless Krishna decides
otherwise. Phases 1–3 are not approved and not started. The Paper 1 final model does not change.

Replaces the short notes in `structured-closure-os-plan.md` §3.7 (Phase F) and `lumped-burst-plan.md` task 8.

## 1. Goal

Today the closure is trained on DNS states, one instant at a time. In the ROM it acts on the ROM's own states, and small
errors add up. Rollout training runs the ROM with the closure inside it for a time T, compares h and q with the DNS, and
adjusts the weights to reduce that error.

**Target weaknesses of the final model** (linqxx, 5 seeds, `05-results.md`, 24 Dec table):

| Score | Final model | Lavalle |
|---|---|---|
| Periodic growth error, validation / test | 0.247 ± 0.187 / 0.251 ± 0.063 | 0.366 / 0.380 |
| Broadband PDF distance | 0.112 ± 0.037 | 0.230 |
| Seeds failing A3 (flux sign) | 1 of 5 | 0 |

**Kept fixed:** the network (2 × 64 plus linear q_xx), its inputs, the flat-film constraint, the OS penalty and `_sg2` at
run time. Only the loss changes.

## 2. What we know that affects the plan

1. **The training bursts are short.** There are 470 bursts in 14 development cases, each 1 time unit long with a profile
   every 0.01. Rollouts of 2–5 time units, as Phase F proposed, need new DNS.
2. **One time unit may be too short to help.** On the dense Re120 restart, the five lumped seeds have h errors of
   0.029–0.031 at T = 1 but 0.163–0.218 at T = 10. T = 1 hardly separates them. The window targets (Δ ≈ 0.5) also gave no
   closed-loop gain. Phase 0 tests this before any code is written.
3. **Most of the longer data is reserved.** It cannot be used for training:

   | Data | Length | Role |
   |---|---|---|
   | Dense Re20, Re120 β45 | 10 | held-out cases |
   | Dense Re40 Ca0.002 β45 | 10 | dropped from the 22-case split |
   | Dense Re10 Ca0.01 β45 | 10 | development case, usable, but its budget closes poorly |
   | Periodic boxes | hundreds | all in the validation or test set |

4. **The loss sees the whole error, not only ΔM_x + ΔT_w.** Matching the DNS h and q also asks the closure to make up for
   ΔP_x, ΔD_x and the ROM's discretisation error. The fine-tuned model is then no longer a pure ΔM_x + ΔT_w model. See
   decision D2.

## 3. Phase 0: is a short rollout informative? (no training, no new runs)

Dense restarts already exist for about 30 trained models (linqxx, ΔM_x + ΔT_w, lumped and step-burst, 5 seeds each).

- Take each model's h error at T = 1, 2, 5 and 10 (`dense_aposteriori.py analyse`).
- Rank-correlate it with the model's periodic validation growth error and broadband distance. Do it across all models,
  and across seeds within a model.
- Compare with the same correlation for the a priori NRMSE.

| Result | Next step |
|---|---|
| T = 1 predicts closed-loop scores better than NRMSE | Phase 1, then Phase 2 on the existing bursts |
| Only T = 5–10 does | Phase 1, then Phase 3 (new DNS); skip Phase 2 |
| Neither does | Stop: rollouts of this length do not target the problem |

Caveat: there are only three dense cases, so this is a guide and not a proof.

### 3.1 Result (26 Dec 2026)

`scripts/rollout/phase0_predictive.py`, from saved scores; per-model values in `paper/scores/rollout_phase0.csv`. 30 models
with `_sg2`: 6 families (lumped, ΔM_x + ΔT_w, linqxx, three step-burst) × 5 seeds. Dense error is relative to Lavalle, mean
over the 3 cases; the last horizon is T = 9.9. Rank correlation, one-sided permutation p in brackets. A useful predictor is
clearly positive.

**Within a family** (does it pick the better seed?):

| Predictor | Periodic growth (val.) | Broadband |
|---|---|---|
| T = 1 | −0.32 (0.94) | −0.27 (0.91) |
| T = 2 | −0.13 (0.76) | −0.32 (0.95) |
| T = 5 | 0.08 (0.35) | −0.15 (0.78) |
| T = 9.9 | 0.28 (0.09) | −0.18 (0.83) |
| A priori NRMSE | 0.23 (0.12) | 0.17 (0.21) |

**Across all 30 models:** periodic growth 0.27, 0.34, 0.42, 0.25 for T = 1, 2, 5, 9.9 (smallest p = 0.01, at T = 5);
broadband −0.51, −0.49, −0.40, −0.31, i.e. the wrong sign.

- **No horizon predicts either score reliably.** T = 5 relates to periodic growth across models but not within a family, so
  it mostly separates the families. There are only 6 of those, and the p-value treats the 30 models as independent.
- **T = 1 is not better than the NRMSE**, so Phase 2 on the existing bursts is not supported.
- **Short errors do relate to the oracle.** T = 1 against the aligned error at t − t₀ = 100: 0.54 across models, 0.32
  (p = 0.07) within a family. The link is gone by T = 9.9.
- **D2 matters.** At T = 1 the ΔM_x + ΔT_w models have about twice the error of the lumped-target models (0.45–0.46
  against 0.22–0.23 of Lavalle's). By T = 9.9 they are level (0.32–0.33 against 0.28–0.32). A short rollout loss would
  therefore mostly push linqxx towards the lumped target.

**Limits.** Three dense cases, 5 seeds per family, and noisy closed-loop scores: a weak link (ρ below about 0.3) would be
missed. The test also uses models trained on one-step data. It shows that short-rollout error is a poor guide to closed-loop
skill, not that training on it could never help.

## 4. Phase 1: differentiable ROM

New file `ml/structured_closure/rom_torch.py`, batched over windows. It copies `rom/lavalle-cpp`:

- state (h, q, r), with r = √(h/We) h_x at the start, as in `oracle_forcing.cpp`;
- MUSCL with minmod, Rusanov flux, capillary and viscous terms, wall-friction source, RK4;
- dx = 0.2 and dt = 0.005, as in the dense ROM runs;
- the closure from `model.py`, with the ROM's Gaussian derivatives (σ = 0.5). The safeguard is off in training.

**Boundaries.** Use windows in x cut from the burst profiles, with the DNS h and q imposed at both ends (linear in time
between profiles). Leave a margin at each end out of the loss. Choose the margin by comparing a window with a
full-domain run.

**Checks, all in double precision:**

| Check | Pass |
|---|---|
| Flat film, 1 time unit | stays exact |
| Lavalle, periodic box, against C++ | max difference ≤ 1e-10 |
| Final model without safeguard, against C++ (`fast_mlp = 0`) | max difference ≤ 1e-8 |
| Gradient of the loss against finite differences, a few weights | relative difference ≤ 1e-4 |
| Window against full domain, inside the margin | small against the model's own error at T = 1 |

If a check still fails after two fixes, stop and report.

**Cost.** T = 1 is 200 steps, or 800 evaluations of the right-hand side, one after another. Checkpoint each step to limit
memory. Measure the time and memory per update in a smoke test before sizing any sweep.

## 5. Loss

$$\mathcal L = \lambda_{\rm roll}\,\mathcal L_{\rm roll} + \mathcal L_{\rm one} + \lambda_{\rm lin}\,\mathcal L_{\rm OS}$$

- **Rollout term.** Squared error in h and q at saved times up to T, averaged over cases with equal weight. Each case is
  divided by Lavalle's error over the same T, so a value of 1 means "no better than Lavalle":

$$\mathcal L_{\rm roll} = \Big\langle \frac{\sum_k \lVert h_k - h_k^{\rm DNS}\rVert^2/\sigma_h^2 + \lVert q_k - q_k^{\rm DNS}\rVert^2/\sigma_q^2}{\text{same sum for Lavalle}} \Big\rangle_{\rm cases}$$

- **One-step term.** The present ΔM_x + ΔT_w loss on all 22 cases. It keeps the closure near its physical target and
  covers the 8 cases that have no bursts.
- **OS term.** As now, λ_lin = 10, full band.

DNS profiles are averaged onto the ROM grid as in `dense_aposteriori.py`.

## 6. Phase 2: fine-tune on the existing bursts

Start from the trained checkpoints, with a small learning rate. Raise T in steps: 0.1, 0.25, 0.5, 1.0. Clip the gradients,
and skip and count any window that blows up. Hold back every 5th burst of each case for early stopping.

| Row | Start from | Loss | Purpose |
|---|---|---|---|
| R0 | linqxx | one-step + OS, same number of updates | control: is it the rollout or just more training? |
| R1 | linqxx | rollout + one-step + OS | main row |
| R2 | S_res + q_xx (lumped) | rollout + its own one-step + OS | the rollout and one-step targets agree here |

1. Scan λ_roll (0.1, 1, 10) on R1, seed 0. Choose on the held-back bursts and the periodic validation boxes.
2. Run all three rows with seeds 0–4. Each seed starts from its own checkpoint, so before and after can be compared in
   pairs.

This is 3 + 15 GPU tasks, as one SLURM array with `%2`.

## 7. Phase 3: longer rollouts (new DNS, needs approval)

Only if Phase 0 or Phase 2 shows that longer T matters.

- **Broadband:** restart the 14 burst cases at 2 times each, for 5 time units: 140 time units in total. At the broadband
  production cost (336–1225 CPU h per 2000 time units), that is roughly 25–90 CPU h, plus the extra profile output.
- **Saturated waves:** a few new periodic boxes at development parameters. The existing boxes stay as validation and test.

**Wave merging needs its own loss term.** Checked 26 Dec: the final model (linqxx) still merges waves too early at Re 120
and Re 200. Two-wave boxes, seeds 0–4, seed 0 in brackets; merged means box-mode amplitude A₁ ≥ 0.3:

| Box | Merge time, DNS | Merge time, final | Saturated growth rate, DNS | Saturated growth rate, final |
|---|---|---|---|---|
| Re 20, β 45° | 406 | 401–522 (474) | 0.020 | 0.014–0.019 (0.015) |
| Re 120, β 45° | none by 600 | 246–316 (316) | 0.013 | 0.022–0.032 (0.023) |
| Re 200, β 6.4° | none by 700 (A₁ 0.26, rising) | 376–605 (514) | 0.013 | 0.015–0.026 (0.016) |

Re 120 is the clearest target: 1.7–2.4 times too fast in every seed. Over 10 time units that changes a mode of amplitude
0.02 by only about 0.002–0.005, which an ordinary h error barely sees. The loss should instead penalise the growth rate of
that mode directly. These three boxes stay out of training, so this needs new two-wave boxes at development parameters.

## 8. Evaluation and decision

Export with `export_mlp.py`, build `_sg2`, and run the C++ ROM as for the other models. Compare R1 and R2 with R0 and with
their starting models, 5 seeds, paired by seed.

1. **Choose on:** Stage A, periodic validation boxes, oracle, dense restarts.
2. **Report once, after choosing:** periodic test boxes and broadband.

**Adopt if all of these hold:**

- the periodic validation growth error falls by more than twice the standard error of the paired difference, against both
  the starting model and R0;
- its seed spread is smaller, and no more seeds fail Stage A than before;
- comb growth and the cut-off error are no worse than the starting seeds' range;
- safeguard activity on broadband does not rise.

**Stop if** R1 is no better than R0, or if the gain appears on the held-back bursts but not in the closed loop. The
neighbourhood inputs failed in that second way.

Also report the one-step NRMSE on ΔM_x + ΔT_w before and after. It shows how far the closure has moved from its physical
meaning.

## 9. Risks

| Risk | Response |
|---|---|
| T = 1 adds nothing to the one-step loss | Phase 0 and row R0 are there to show it |
| The closure learns to cancel ROM discretisation error | Rerun the chosen model at dx = 0.1; the gain should survive |
| Gradients grow over long rollouts | Short T first, clipping; if needed, cut the gradient every 0.5 |
| Kinks in minmod and the wave speed | Accept them; replace minmod with a smooth limiter in training only if it is unstable |
| Better near the training cases only | Stage A and the validation boxes |

## 10. Decisions for Krishna

- **D1. Timing:** after the submission, as proposed? Phase 0 uses existing data and could run earlier.
- **D2. Which closure to fine-tune:** R1 keeps your ΔM_x + ΔT_w preference, but the rollout loss blurs that meaning. R2 is
  consistent, but uses the lumped target. Proposed: run both and decide on the results.
- **D3. New DNS (Phase 3):** decide after Phases 0 and 2.

## 11. Order of work

| Step | Needs | Compute |
|---|---|---|
| Phase 0 | D1 | existing runs, one small CPU job |
| Phase 1 and its checks | Phase 0 passes | CPU, then one GPU smoke test |
| Phase 2 scan, then 3 rows × 5 seeds | Phase 1 passes, D2 | GPU array `%2` |
| Evaluation | Phase 2 | CPU: at most 64 on bala1s, the rest on bala1s-b |
| Phase 3 | D3 | new DNS, then GPU `%2` |

Jobs are submitted, the ID is reported, and work stops there: no polling and no background watchers.

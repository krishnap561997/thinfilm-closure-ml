# Paper 1: argument

*Draft, 10 Dec 2026. Target: J. Fluid Mech. Manuscript:* `papers/thinfilm-paper-01/main_v2.tex`*. This file fixes the claim, the contributions and the figures. The section plans and the gap list follow from it. Numbers come from* `docs/results/` *and* `docs/plans/structured-closure-progress.md`*; check them against those files before drafting.*

## Working title

A machine-learning augmented reduced model for thin liquid films down an inclined plane

## Objective

Build a reduced-order solver for falling films that is stable because it rests on a stable theoretical model (Lavalle et al. two-equation model, hyperbolic, conservative) and accurate across the parametric regime because a learned correction to its momentum closure, trained on DNS, removes the error of the analytical closure. Constraints keep the corrected solver stable and physically consistent; a priori and a posteriori tests measure the gain.

## Central claim (one sentence)

Adding a DNS-trained neural correction to the momentum closure of the Lavalle model gives a reduced-order solver that stays stable and reproduces held-out DNS more closely than Lavalle across Re 20–200 (\*\*KK: We need to comment on why we cap it at Re 200. Dhopeshwar did their simulations till Re 120. Can you look through their paper to see if there is any claim to why we stop at Re 200\*\*) and β 6.4–90°, in open domains with waves grown from inlet noise, provided the correction is exact for the flat film, consistent with Orr–Sommerfeld in its linear growth, and kept inside its training distribution at run time.

> **Claude (Re cap):** Dhopeshwar et al. give no reason for their upper limit. The words "turbulence" and "three-dimensional" appear only in passing, and "higher Reynolds numbers" and "three-dimensional effects" are listed as future work. Our own docs don't record why the DNS stop at Re 200 either (`docs/dns-parameter-rationale.md` covers applications only). So the paper needs its own justification, most likely a mix of: (a) the 2D assumption: transverse (3D) instabilities of the solitary waves set in as Re grows (Dietze et al. 2014, JFM 743, which Dhopeshwar cite; to check with others, e.g. Kofman et al. and Liu, Schneider & Gollub 1995); (b) the long-wave backbone: the Lavalle model is first order in ε, and the reduced Reynolds number δ grows with Re; (c) the onset of turbulence well above our range; (d) cost: longer domains and finer meshes at high Re. None of these citations is verified yet; this goes on the gap list as a literature task. Also check that Re means the same thing (q/ν) in each paper we compare with. It does for Denner C3/C6, where we took Re straight from their Table 1.

## The story in five steps

1. **The backbone and its limit.** The Lavalle model is stable and conservative but under-predicts the waves at moderate Re. Depth-integrating Navier–Stokes without the long-wave assumption gives an exact momentum equation with four unclosed terms: ΔM_x, ΔT_w, ΔP_x and ΔD_x (Appendix A). They can be extracted from DNS, and the extracted terms close the budget to 0.4–3% in most cases (budget check). Feeding the exact DNS corrections into the ROM (the oracle test) restores the wave height that Lavalle loses: max h 2.10 against DNS 2.12 and Lavalle 1.45; h error 0.19 against 0.59 at t = 50. The backbone is sound; its closure is what limits it, so a correction to the closure is the right target.
2. **What the ML corrects.** ΔM_x and ΔT_w must be modelled together: ΔT_w alone crashes the ROM within 8 time units, because the two terms largely cancel. This leads to learning their sum, and then the whole residual S = RHS_ROM − ∂ₜq (the "lumped" target), which correlates at 0.92–0.99 with the four-term sum and is 10–40% smaller in rms. The correction is a source term in the q-equation; Lavalle's flux, gravity and conservation form are unchanged.
3. **Constraints that keep the corrected solver stable and physical** (failure-mode table, after Mohammadi et al. 2026). Each constraint answers a failure seen without it:
   - flat film not a steady state of the corrected model (spurious uniform equilibria at h ≈ 2–3) → **flat-film exactness by construction**, S = N(h, q, …) − N(h, h³, 0, …);
   - linear growth unconstrained (errors up to 7–10× the OS peak) → **Orr–Sommerfeld penalty** at 85 OS points (λ\_lin = 10). Growth error vs OS drops to 7–11% (median, Re 120–200, comb forcing), against 27–39% for Lavalle;
   - states outside the training data (film thinning to near-dry spots, then blow-up) → **run-time safeguard** (clip and thin-film taper, then the `_sg2` envelope fade). With `_sg2`, 21 of 21 broadband runs finish. Every crash traced back to a wrong model state, so the safeguard is a guard, not a substitute for a good model.
4. **A priori evaluation.** On held-out cases the correction fits S to about 0.27–0.29 NRMSE (lumped target, 7 cases), and 11–12.5% on the oracle case. A priori fit is necessary but does not by itself guarantee closed-loop accuracy: the closure's net power into the waves, ⟨(−S)q′⟩, is a 0.1% residual of large front and back contributions, and unconstrained networks with the same a priori fit get its sign wrong and over-amplify the crests. This is why the closed-loop tests carry the weight of the evaluation.
5. **A posteriori evaluation across the parametric regime.** Seven held-out broadband cases (Re 20–200, β 6.4–90°), ROM run to t = 2000 from a flat film, h-PDF Wasserstein distance (normalised by the DNS std) over t ≥ 1000: Lavalle 0.230; lumped correction 0.121 ± 0.049 over 5 seeds (best seed 0.081); crest-height ratio 0.95–1.03. Short restarts from dense DNS states (h error at t = 10: 0.08–0.24) and the oracle case (0.39 at t = 50 against 0.59 for Lavalle) agree. A remaining shape error of about 0.3 on wave backs and ripples is shared by every learned correction. It points to missing non-local or memory information, not to network capacity.

## Contributions (for the end of the introduction)

1. A stable ML-augmented reduced-order solver for falling films: the Lavalle two-equation model with a DNS-trained neural correction to its momentum closure, keeping the backbone's conservation form, flux and stability.
2. The closure target, from an exact depth-integrated momentum equation without the long-wave assumption (Appendix A) and a procedure to extract its closure terms from two-phase DNS, verified by a momentum-budget check and an oracle ROM test.
3. Constraints that keep the corrected solver stable and physically consistent: flat-film exactness by construction, an Orr–Sommerfeld penalty on its linearisation (Appendix B), and a run-time safeguard, each tied to the failure it prevents and tested by ablation.
4. A priori and a posteriori evaluation on held-out DNS across Re 20–200 and β 6.4–90°: open domain, waves grown from noise, statistics over 1000 time units, reported with seed spread, against the Lavalle model and the exact-closure oracle.

## Figures (draft list, one point each)

| \# | Figure | Point it makes | Status |
| --- | --- | --- | --- |
| 1 | Schematic: falling film, DNS → depth integration → closure terms → network → ROM | the workflow | schematic exists (`docs/figures/falling_film_schematic.svg`); workflow panel to make |
| 2 | Parameter space (Re, Ca, β) with train / validation / held-out cases; OS neutral curves | coverage and split | to make |
| 3 | DNS validation: Denner C3/C6 profiles, Liu & Gollub, mesh study (levels 13/14/15) | the DNS is trustworthy | C3/C6 done; Liu & Gollub and L15 finishing; panels to assemble |
| 4 | Closure terms in one DNS snapshot plus their PDFs across Re, Ca, β | what the network must learn | in `main_v2` (Figures - Closure); refresh |
| 5 | Oracle test: Lavalle vs exact corrections vs DNS (profiles, error vs time) | the closure, not the structure, is Lavalle's limit; ΔM_x and ΔT_w cancel | done (`figures/oracle-a-posteriori/`) |
| 6 | Failure modes without constraints: spurious equilibria, linear overgrowth, net power of the wrong sign, crest over-amplification, blow-up | why each constraint is needed | pieces in `structured-closure.md`; figure to make |
| 7 | Linear growth vs OS: Lavalle, unconstrained, constrained (comb ROM vs OS vs comb DNS) | the OS penalty fixes linear growth | `comb_growth_mlp.png` exists; add comb DNS |
| 8 | Ablation: plain / flat-exact / flat-exact + OS (× safeguard) on oracle, comb and broadband | each ingredient is needed | partial; missing cells and seeds (see gaps) |
| 9 | Broadband held-out: h(x) snapshots and x–t diagrams, DNS vs Lavalle vs learned | what the closed-loop film looks like | `broadband_waves.png` exists; refresh with final model |
| 10 | Broadband metrics per case with seed spread (PDF distance, crest height, wavelength) | headline result | `broadband_metrics.png` exists; redo with seeds 0–4 |
| 11 | Dense restarts and oracle error vs time | short-time accuracy agrees with the statistics | `dense_error_mlp.png`, oracle figures exist |
| 12 | Remaining error: wave backs and ripples, phase vs shape split | what is left, and why (missing information) | to make |
| 13 | Cost: ROM vs DNS wall time | the point of a ROM | numbers to collect |

## What the paper does not claim

- Not a closed-form or interpretable closure: functional forms and symbolic regression are left out (decision of 18 Nov).
- Not a surrogate of the full dynamics: the conservation structure, Lavalle's flux and gravity stay analytical.
- Not stable without the safeguard: plain models crash in 12 of 27 broadband runs, and the paper says so.
- Not heat transfer, not an active gas, not 3D.

## Weak points a referee will find (each needs a run or a sentence)

1. **The lumped target is not clearly better than the four-term (ΔC) closure in broadband.** Lumped seed mean 0.121 ± 0.049; ΔC with OS is 0.120 on seed 0 only. Lumped wins on dense restarts and early oracle time, but at t = 100 on the oracle ΔC is better (0.62 vs 0.73). Either run ΔC seeds and report both, or say the headline model is chosen on the validation protocol, not on broadband.\
   **KK: I don't yet understand the lumped target as well. Have we analyzed what \\Delta (\\Delta + t, t - \\Delta) does to our data. Does it smoothen our \\partial_t q term? Does it improve learning accuracy?**
   > **Claude (lumped and Δ):** The lumped target is S = RHS_Lavalle(h, q) − ∂ₜq. It is computed from the DNS h and q at t and at t − dt (one DNS time step), on the ROM grid, with a Gaussian spatial filter (σ = 0.5). It is everything the Lavalle q-equation gets wrong, ΔP_x and ΔD_x included, without extracting the four terms one by one. **Yes, the Δ window was analysed** (7–8 Dec: the 470 bursts with profiles every 0.01, averaging over [t − Δ, t + Δ]; `scripts/burst/delta_qoi.py`; explainer `2026-12-07-lumped-residual-burst-explainer.md` §8.7; figures `docs/meetings/2026-12-08/delta_fig*.png`).
   > - *Does it smooth ∂ₜq?* On the **raw** data, yes: the budget residual falls from 0.012–0.12 at one step to 0.004–0.03 at Δ = 0.49. After the σ = 0.5 spatial filter it is almost flat in Δ: the filter has already removed the noise. The window also removes real signal (it keeps a median 78% of the one-step variance at Δ = 0.49).
   > - *Does it improve learning?* No. A priori held-out NRMSE is 0.28–0.32 with the window against 0.27–0.29 with the one-step target. A posteriori (broadband, `_sg2`) the best window model is 0.092 against 0.080 for lumped seed 0. The one exception is Re10 Ca0.01, where the extraction itself is the limit.
   > - *For the paper:* use the one-step lumped target with the spatial filter, and put the Δ study in one sentence or a short appendix ("time-windowed targets give no gain once the target is spatially filtered").
   > - *Appendix sentence (draft):* "With a σ = 0.5 spatial filter, a time-windowed target at Δ ≈ 0.5 (mixed with the one-step loss) gives no a posteriori gain over the one-step target: the filter already removes most of the ∂ₜq noise, and the window discards 20–70% of the closure variance." Caveats behind it: Δ was varied only in the diagnostics (one step to 0.49 on bursts, to 2 on the dense runs); every window model was trained at 2Δ = 0.99 alone; the burst models also train on different (in-situ) data; at σ 0.25 they tie the one-step model (0.102–0.104 vs 0.107), so say "no gain", not "worse".
2. **The OS constraint's a posteriori benefit rests on seed 0** (no-OS 0.164 vs 0.081). It is within the seed spread. No-OS seeds are needed before claiming it in closed loop. The linear-growth benefit is solid.\
   **KK: How do seeds work? Is it just a randomized split of what goes into train/test/validation? Or is there more to it?**
   > **Claude (seeds):** The seed is not a different split. The split is fixed in `ml/functional_mlp/data_config.json` (15 development, 7 held-out cases), so every seed sees the same data. The seed sets `torch.manual_seed` and `np.random.seed` in `train.py`, which control (i) the random initial weights and (ii) the order of the mini-batches. The seed spread is therefore pure training randomness: the same data and settings land in slightly different minima. A priori the seeds are almost identical (held-out NRMSE 0.280–0.293), but a posteriori they differ by more than 2× (0.08–0.20). The closed loop amplifies small differences in the network, which is itself a finding worth reporting. Options: report the seed mean ± sd (planned); run a **seed ensemble** (average S over the 5 networks inside the ROM), which usually cuts this variance; and, separately, cross-validation over which cases are held out (not done yet; that would be the "different split" you describe).
3. **Model selection used the held-out cases.** The validation protocol in `flat-mlp-journal-plan.md` (oracle, dense restart of a training case, held-out time windows) has to be applied, and the final model chosen on it.
4. **Seed spread is large** (0.08–0.20 per seed). Report the seed mean or an ensemble, not seed 0.
5. **15 vs 25 training cases.** The 25-case split reduces seed spread 3× but regresses on Re120 β90 in every seed. Pick one, or explain the regression.
6. **DNS validation is incomplete.** C6 is worse than Dhopeshwar et al. (ripples ahead of the crest, crest u_s 12% low); the L15 mesh run and Liu & Gollub are still running. The 1–1.5% phase-speed gap to OS is attributed to resolution but not shown.
7. **ΔP_x and ΔD_x.** They are inside the lumped target but not studied separately; the oracle with all four terms fails at the outlet. One paragraph is enough if the lumped model is the headline.

## Decisions needed from you

1. Headline closure: lumped (current best seed and dense restarts) or ΔC (simpler story, same broadband mean)? **I need to understand the lumped model better to make a decision here**
2. Training split for the final model: 15 or 25 cases? **25 cases**
3. Does the structured closure (V1: flux plus relaxation, guaranteed hyperbolic) appear? Proposal: one paragraph in the discussion as a tested alternative that is stable but less accurate (0.60 vs 0.39 on the oracle at t = 50). **No, it won't**
4. Does the old a priori material (neighbourhood inputs, input-set ablation, `mlp-heldout-eval`) stay as a short a priori section, or move to an appendix? **Put it in the main section first, but we will decide later depending on the paper length.**
5. Burst and window targets: drop, or one sentence (no a posteriori gain)? **KK: I think we need to rething our validation strategy for our MLPs a posteriori. Can just the PDFs of the broadband runs definitively say a model is better or worse? Should we run periodic DNS with a chosen Re, Ca, \\beta, wavelength to validate our models across a wider parametric range?**
   > **Claude (validation strategy):** Agreed, the broadband PDFs alone cannot settle it. Two problems:
   > - **No noise floor.** Each broadband comparison is one ROM noise realisation against one DNS realisation. We don't know how much the PDF distance changes from one inlet-noise realisation to the next, so we can't say whether 0.08 vs 0.12 is a real difference. Cheap fix: rerun Lavalle and the final model with 3–5 inlet-noise seeds per case (ROM only, minutes to hours on CPU) and report differences against that spread.
   > - **The h PDF is blind to phase, speed and wave shape.** Two different wave trains can share a PDF. We already compute crest height, wavelength, std, skewness and the envelope; wave speed and the frequency spectrum along x should be added, and no single number should decide the ranking.
   >
   > **Periodic DNS: yes, I'd recommend it** as the deterministic nonlinear test. One wavelength in a periodic box, started from a small perturbation, run to the saturated travelling wave. Compare speed c, h_max, h_min and the profile with the ROM run on the same box. Advantages: no noise and no inlet, so a direct point-by-point comparison; a short domain (one λ instead of 800 h_N), so far cheaper than the open-domain runs; a grid in (Re, Ca, β, k) that can include points outside the training cases; the early growth checks OS as well; and it is the standard test in the falling-film literature (travelling-wave families in Kalliadasis et al.; Martín-Linares et al. use periodic boxes). What it needs: a periodic Basilisk driver (none exists in `dns/` yet), periodic boundaries in `lavalle-cpp` (none either), and the safeguard envelope checked for those states. Caveat: periodic waves are not the open-domain dynamics, so they complement the broadband test rather than replace it.
   >
   > **Proposed validation hierarchy:** (1) linear: OS and comb growth (done); (2) periodic travelling waves across (Re, Ca, β, k) (new); (3) monochromatic open domain: oracle case, plus Denner C3/C6 and Liu & Gollub once the ROM is run on them (cheap, the DNS exist); (4) broadband statistics with a noise floor (test set). Model choices should be made on part of (2) and (3) only, which also fixes weak point 3 (selection on the test set). On decision 5 itself: I'd drop the burst and window targets to one sentence (see the Δ reply above).
6. Memory or non-local inputs for the remaining shape error: a new result for this paper, or future work? **Let's just save memory for future work. We can comment on how non-local input doesn't improve our two closure terms as much and the other two pressure and streamwise diffusion aren't reliably extracted from DNS to make a comment**

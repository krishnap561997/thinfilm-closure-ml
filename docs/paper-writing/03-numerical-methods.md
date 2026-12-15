# §3 Numerical methods: section plan

*15 Dec 2026. Follows* `01-outline.md` *§3. For each subsection: key message, paragraphs (claim of each), numbers with source, figures, and what to change in* `main_v2.tex` *(§"Numerical methodology", lines 169–445). Open questions are at the end.*

**Role of §3 in the paper.** It shows that the three solvers the paper relies on can be trusted: the DNS (training and test data), the Orr–Sommerfeld solver (the training constraint) and the reduced-order solver (where the closure runs). It also states which DNS set is used for what. No ML results appear here.

**Sources.** `docs/explainers/2026-12-09-dns-validation-explainer.md` (§9), `docs/results/mesh-sensitivity.md`, `docs/results/orr-sommerfeld.md`, `docs/explainers/2026-12-14-periodic-runs-and-noise-floor-explainer.md` (§3–4), `rom/lavalle-cpp/README.md`, `00-argument_v4.md` §1 item 3 and §5.

---

## 3.1 DNS with CLS-VOF in Basilisk C

**Key message.** The DNS are resolved, agree with experiment, and cover Re 10–200, Ca 0.001–0.1 and β 6.4–90° with physically realisable fluids.

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | Governing equations. | 2D incompressible two-phase Navier–Stokes, one-fluid formulation; Nusselt scaling; Re, Ca, β (draft eqs. kept). Gas is air (ρ\_g = 1.225 kg/m³, μ\_g = 1.79e-5 Pa s). |
| 2 | Numerical method. | Basilisk C: CLS-VOF interface (`two-phase-clsvof.h`) with integral surface-tension formulation (`integral.h`), momentum-conserving advection (`navier-stokes/conserving.h`), uniform multigrid at level 14 (20.5 cells per h_N), Poisson tolerance 1e-4. The draft's placeholder "ADD MORE INFORMATION ABOUT THE INTEGRAL FORCE MODEL" is filled here (with the CLS-VOF and integral-formulation citations). |
| 3 | Domain and boundaries. | 800 h_N × 6 h_N (≥ 8 wavelengths before the outlet; height ≥ 2× the largest waves); no-slip wall; free-slip top; Nusselt inlet profile with multiplicative forcing; outlet condition (state it). |
| 4 | Broadband inlet forcing. | Chang et al. (1996) random-phase series: F₀ = 0.025 (2.5 % rms), M = 1000 modes, f_cut = 28 Hz ≈ 2 f₀. Why broadband rather than single frequencies (draft text, shortened: each run samples inception, saturation, pulses and coalescence). |
| 5 | Inlet flux (one sentence). | On the level-14 grid the imposed profile carries q ≈ 0.98 (1.3–1.7 % deficit, depending on where y = h_N falls in a cell); headline ROM comparisons use q = 1, and a flux-matched ROM inlet changes no ranking (decision D5). |
| 6 | Parameter space. | Glycerol–water realisability: concentration ≤ 90 wt %, h_N 0.1–2 mm, Re and Ca matched to 10 %, u_N < 0.5 m/s (draft text, made clearer, as its own TODO asks). 36 broadband runs from the 85-point candidate table. |

- **Changes to the draft:** keep the equations and the inlet-forcing text, shortened; fill the surface-tension placeholder; rewrite the parameter-space paragraph; move "Figure: parameter space" to §3.1.3.

### 3.1.1 Mesh convergence

**Key message.** Level 14 is converged for the wave statistics and the smoothed closure terms.

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | Three-level study on the oracle case. | Levels 13/14/15 (10.2/20.5/41.0 cells per h_N), t = 651–750. The raw celerity does not converge because the inlet flux differs between grids (q_in 0.973/0.981/0.999); normalised by q_in^(2/3) it converges monotonically (observed order 2.9), and level 14 is within 0.06 % of the Richardson value. Crest L14 vs L15 0.1 %, trough 0.005, wavelength 89.8 vs 90.5. |
| 2 | Closure terms. | L14/L15 at L = 800 (t = 550–650, 65 matched waves): ΔM_x and ΔT_w peaks within 1 %, correlation 0.998; ΔP_x and ΔD_x are dominated by grid-scale interface spikes as extracted (not converged raw), and S agrees to 10 % after a common smoothing. This supports the lumped target (stated again in §4.1). |
| 3 | Phase floor. | L15 crests travel 1.2 % faster than L14, so the crest offset grows to ≈ 8 h_N by x ≈ 690. This L14/L15 difference is the DNS's own phase uncertainty, reused in §5.2.3. |
| 4 | Caveats (one sentence). | The L = 800 pair is not a clean mesh-only test (different dt; L15 stopped at t = 650, transient window). |

- **Figure:** panel in Figure 3 (crest-aligned profiles at levels 13/14/15).
- **Changes to the draft:** new.

### 3.1.2 Experimental validation

**Key message.** The solver reproduces the saturated wave shapes of Liu & Gollub (1994) and the solitary waves of Denner et al. (2018) as well as published DNS do; open-domain waves are 3–7 % slow, which is not a resolution effect.

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | Liu & Gollub (1994), Re 19.3, β 6.4°, low-Re drag–gravity side; 1.5, 3 and 4.5 Hz (decided; 7 Hz not reported). | At 1.5 and 3 Hz saturated crests match to 0.005 (1.48/1.48, 1.25/1.25), shape (front, ripple number and spacing) matches; troughs 0.05–0.08 deeper (first capillary dip, smoothed in the experiment). At 4.5 Hz crest 1.17 vs 1.14, wavelength 5.16 vs 5.34 cm and speed 2.45 vs 2.46–2.52 (1–3 %), with extra subsidiary bumps between crests. |
| 2 | Denner et al. (2018) C3, Re 45, β 20°, inertia-dominated side. | h_max 1.805 vs Denner DNS 1.809 (exp. 1.928); h_min 0.511 vs 0.527 (exp. 0.468); profile rms against experiment 0.085, same as Denner's DNS (0.084) and Dhopeshwar et al. (2025) (0.080). C6 is not reported (decided). |
| 3 | Wave speed. | 3–7 % slow against both experiments (Liu & Gollub 1.5 and 3 Hz; Denner C3, c 2.236 vs 2.395). About 1 % is the inlet flux deficit; the rest is not resolution (mesh study). The periodic boxes, which have no inlet, match OS speed to 1 % (§3.2), which points at the open-domain inlet rather than the solver. |

- **Figure 3:** DNS validation. Panels: (a–c) Liu & Gollub 1.5, 3 and 4.5 Hz saturated profiles vs experiment; (d) Denner C3 h and u_s profiles vs experiment, Denner's DNS and Dhopeshwar's DNS; (e) mesh study, crest-aligned h at levels 13/14/15. Panels exist (`liu_gollub_profiles.png`, `denner_C3_C6_profiles.png` → C3 only, `crest_aligned_levels.png`); one script to assemble them under `scripts/figures/paper1/`.
- **Changes to the draft:** replaces the placeholder "Text about validation with Liu et al.'s experiments and Denner et al.'s experiments".

### 3.1.3 DNS sets and their roles

**Key message.** Each DNS set has one job: broadband runs train and test, periodic boxes validate and test, comb runs check the OS solver, the monochromatic run is the oracle test, and the dense restarts and bursts serve the closure analysis.

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | The table. | One table (below), referenced by every later section. |
| 2 | Broadband runs and the split. | 36 runs, t = 0–2000, L = 800. **Training, 22 cases:** 15 original development cases plus 7 of the 10 cases added on 3 Nov to fill the corners of the space farthest from existing data. **Held-out test, 7 cases:** Re20 Ca0.01 β45, Re40 Ca0.04 β45, Re80 Ca0.005 β6.4, Re80 Ca0.01 β90, Re120 Ca0.01 β45, Re120 Ca0.02 β90, Re200 Ca0.01 β6.4. **Not used for training (sentence decided):** three low-We cases (Re20 Ca0.002 β90, We 0.04; Re40 Ca0.002 β45 and β6.4, We 0.08), where the one-step ∂ₜq target and the momentum budget are unreliable and whose inclusion made Re120 β90 worse in every seed; and three partial runs that fail the ∂ₓΔF consistency check (Re10 Ca0.001 β90, Re20 Ca0.001 β6.4, Re40 Ca0.1 β90). This accounts for 35 of 36; identify the last one when writing. Training uses snapshot pairs (t, t − dt). Sources: `ml/functional_mlp/data_config.json`, `ml/structured_closure/data.py` (`EXCLUDE`, `split`), `run_sweep.sh` (`--drop`). |
| 3 | Periodic boxes. | Driver `filmflow_periodic.c`: one or two wavelengths, started from h = 1 + A cos kx, q = h³; no inlet. 26 boxes in five groups (P1 wavenumber sweeps at k/k_c 0.15–0.75; P2 most-unstable k; P3 β 20° with Denner fluid C; P4 extrapolation, Re250 and low Ca; P5 two-wave boxes); 11 validation, 15 test. They give three clean checks with known answers: linear growth and speed (vs OS), saturated shape, merging. |
| 4 | Comb, oracle, restarts. | Comb-forced DNS: 21–31 inlet modes of amplitude 3e-4, period 100, up to 0.97 ω\_c, five cases at β 45° (Re 20, 80, 120, 200 at Ca 0.01; Re 40 at Ca 0.04). Monochromatic oracle: Re120 Ca0.01 β45, 10 Hz, restart at t = 1800. Dense restarts (4) and bursts (470 one-time-unit restarts from 14 training cases) with profiles every 0.01. |
| 5 | Closure extraction (pointer). | How h, q and the closure terms are computed from the 2D fields is in §4.1 (decided in `02-formulation.md`). |

| DNS set | What it is | Used for |
| --- | --- | --- |
| Broadband parameter space | 36 open-domain runs, inlet noise (28 Hz cut-off), L = 800, t = 0–2000 | Training (22 cases); held-out test (7 cases) |
| Periodic boxes | 26 boxes, one or two wavelengths, h = 1 + A cos kx | Validation (11) and test (15): linear growth vs OS, saturated wave, merging |
| Dense restarts | 4 restarts from broadband states, profiles every 0.01 for \~10 time units | Short a posteriori restarts; space-time correlations |
| Bursts | 470 one-time-unit restarts from 14 training cases | Window-target study; correlations |
| Monochromatic oracle | Re120 Ca0.01 β45, 10 Hz, restart at t = 1800 | Exact-correction oracle; deterministic a posteriori test |
| Comb-forced | 5 cases at β 45°, Re 20–200 | OS solver validation; linear closure targets |
| Liu & Gollub; Denner C3 | Monochromatic, vs experiment | DNS validation |
| Mesh studies | L13/14/15 (oracle case); L14/L15 at L = 800 | DNS validation; phase floor for the oracle |

- **Figure 4:** parameter space (Re, Ca, β) with development, extra, held-out and periodic points marked (`param_space.png` exists; add periodic points and the validation/test split). Second panel (decided): x–t diagram of h for one broadband DNS run, showing inlet noise selected into a near-monochromatic train, then pulses and coalescence downstream (Chang et al. 1996). Pick a held-out case shown again in Figure 14, so the reader meets it once as DNS before the ROM comparison.
- **Changes to the draft:** new.

## 3.2 Orr–Sommerfeld solver

**Key message.** The OS solver is accurate enough to be a training constraint: it matches the comb DNS within a median 2–3 % in growth and 1–1.5 % in phase speed, and the periodic DNS within 1 % in speed in 24 of 26 boxes.

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | Method. | Passive-gas OS problem of the Nusselt film (equations in Appendix B). Temporal: Chebyshev collocation generalised eigenproblem (balanced rows; spurious modes removed by N = 48 vs 64 agreement), each eigenvalue polished by shooting (DOP853, secant on the surface-condition determinant); collocation and shooting agree to ≤ 8e-8. Spatial: Newton on k c(k) = ω from the Gaster estimate, continued in ω. |
| 2 | Verification. | Benney limit (error O(k²)); critical Re = (5/6) cot β to O(k²); the published saddle points of Brevdo et al. (1999) reproduced to the printed digits; converged in N to 1e-15. |
| 3 | Validation against comb DNS (spatial). | Over the forced band at Re 80, 120, 200: growth median 2–3 %, phase speed −1 to −1.5 %; the linear closure targets ΔM_x, ΔT_w 1–3 %. The gas phase changes growth by a few per cent at most. |
| 4 | Validation against periodic DNS (temporal). | Speed 0.99–1.01 of OS in 24/26; growth 0.92–0.975 of OS in 20/26. Low ratios (0.88–0.91) at k/k_c 0.15 and 0.75 come from long fit windows (slow growth); the two outliers are diagnosed (Re40 Ca0.002 fit artefact, 0.948 with a clean window; Re20 two-wave box with odd aspect ratio, replaced by the AR 8 rerun, 0.972). |

- **Figure 5:** (a) spatial growth and phase speed vs ω, OS vs comb DNS, at Re 20, 120, 200 (same cases as Figure 2); (b) periodic DNS growth/OS and speed/OS for all 26 boxes. Panel (a) exists (`linear_comb_growth.png` style; refresh); panel (b) to make from `periodic_os_table.txt`.
- **Changes to the draft:** new in the main text; Appendix B "Verification" keeps the details.

## 3.3 Reduced-order solver

**Key message.** The augmented model is solved with the same finite-volume scheme as Lavalle, in the Noble–Vila augmented formulation; the network adds a cell-centred source term evaluated from filtered local derivatives, so the flux, the characteristic speeds and the scheme are unchanged.

| ¶ | Claim | Content |
| --- | --- | --- |
| 1 | Noble–Vila augmented formulation. | The capillary term h h_xxx/We is third order and breaks the hyperbolic structure if discretised directly. Noble & Vila introduce r = √(h/We) h_x and write capillarity as a skew-symmetric cross-diffusion ∂ₓ\[φ ∂ₓ(r/h)\] with φ = h^{3/2}/√We, which equals h h_xxx/We. This gives a first-order hyperbolic system in (h, q) plus a capillary operator that conserves a capillary energy, so the discretisation is stable. Cite Noble & Vila and Lavalle et al. (2015). |
| 2 | Scheme. | Finite volumes, dx = 0.2 h_N (N = 4000 on L = 800); MUSCL reconstruction with the minmod limiter; Rusanov flux with wave speed max\|q/h ± √P′(h)\|; capillary operator with centred differences; source (Λh − 3q/h²)/Re and 2q_xx/Re (three-point Laplacian); classical RK4, dt = 0.005; positivity floor h ≥ 1e-7. |
| 3 | Boundaries and inlet. | Open domain: inlet h = 1, q = 1 + F(t) with the same Chang series and 28 Hz cut-off as the DNS; zero-gradient outlet. Periodic boxes: ghost cells wrap; same initial state as the DNS box. Linear check: periodic Lavalle growth 0.02063 vs analytic 0.02068, speed 1.7161 vs 1.7147. |
| 4 | How the ML source enters. | At every RK4 stage, per cell: h_x, q_x, h_xx from zero-sum Gaussian derivative filters (σ = 0.5 h_N, matching training); the network evaluates S from (h, q, h_x, q_x, h_xx; Re, Ca, β); the flat-film value is subtracted; the safeguard weight is applied (§4.3); S is added to the q equation as a cell source. Because S is a source and not a flux, the Rusanov wave speed and the flux Jacobian are Lavalle's. C++ inference matches PyTorch to 6–7e-9. |
| 5 | Linear fidelity of the scheme. | The ROM reproduces analytic linearised Lavalle mode by mode to about 1 % in mid-band, and the augmented model's comb growth matches its continuous dispersion relation to 3–5 % (median): the method measures the model, not the scheme. Links to the continuous-definition / discrete-evaluation decision (§2.3, §4.2). |
| 6 | Precision and cost (one sentence). | Results in double precision; the cost figure uses a single-precision blocked network evaluation (`fast_mlp`) that leaves broadband statistics unchanged (per case within 0.001). Details in Appendix C. |

- **Figure:** none (optional: a small schematic of where S enters the RK4 stage; could be part of Figure 1's workflow panel).
- **Changes to the draft:** new. Replaces the placeholder "FURTHER TEXT ON AUGMENTED VARIABLE FOR CAPILLARITY AND NOBLE/VILA FORMULATION" (draft line 577).

---

## Numbers used in §3 and their sources

| Number | Value | Source |
| --- | --- | --- |
| Cells per h_N, levels 13/14/15 | 10.2 / 20.5 / 41.0 | validation explainer §9.3 |
| Inlet q, levels 13/14/15 | 0.973 / 0.981 / 0.999 | same |
| Flux-normalised celerity, L14 vs Richardson | 0.06 %; observed order 2.9 | same |
| Crest L14 vs L15 (oracle case) | 0.1 %; trough 0.005 | same |
| Level-14 flux deficit | 1.3–1.7 % (q 0.983–0.987 at x = 2–10) | same |
| L14/L15 at L = 800: crest celerity, offset | +1.2 %; offset to ≈ 8 h_N at x ≈ 690 | `mesh-sensitivity.md` |
| ΔM_x, ΔT_w peaks L15/L14; S smoothed | within 1 %; 10 % | same |
| Liu & Gollub crests, 1.5 / 3 Hz | 1.48 / 1.25, both = experiment | validation explainer §9.2 |
| Liu & Gollub 4.5 Hz: crest, λ, c | 1.17 vs 1.14; 5.16 vs 5.34 cm; 2.45 vs 2.46–2.52 | same |
| Denner C3 h_max, h_min, c | 1.805, 0.511, 2.236 (Denner DNS 1.809, 0.527; exp. 1.928, 0.468, 2.395) | §9.1 |
| C3 profile rms (h) | 0.085 (Denner DNS 0.084, Dhopeshwar 0.080) | §9.1 |
| Wave speed vs experiment | 3–7 % slow; \~1 % from inlet flux | §9.4 |
| OS vs comb DNS | growth median 2–3 %, c −1 to −1.5 %, ΔM_x, ΔT_w 1–3 % | `orr-sommerfeld.md` |
| OS collocation vs shooting | ≤ 8e-8 | same |
| Periodic DNS vs OS | speed 0.99–1.01 in 24/26; growth 0.92–0.975 in 20/26 | periodic explainer §3 |
| Periodic mass drift | ≤ 3.3e-4 | same |
| ROM periodic Lavalle growth / speed | 0.02063 vs 0.02068; 1.7161 vs 1.7147 | `01-plan.md` (now `periodic-sims-plan.md`) A5 |
| ROM vs analytic Lavalle | \~1 % mid-band | `orr-sommerfeld.md` |
| C++ vs PyTorch network | 6–7e-9 | `00-argument_v4.md` item 6 |

## Decisions (15 Dec)

1. **Q1:** the training split gets a sentence on the cases not used for training (three low-We cases, three partial runs), in §3.1.3 ¶2.
2. **Q2:** Liu & Gollub reported at 1.5, 3 and 4.5 Hz; 7 Hz left out.
3. **Q3:** domain-length check (L = 100–1600) left out; kept in reserve for a referee.
4. **Q4:** Figure 4 gets an x–t panel of one broadband DNS run.
5. **Q5:** Liu, Paul & Gollub (1993) linear data not used.

## To check when writing

- The 36th broadband run (35 accounted for above).
- The DNS outlet boundary condition (§3.1 ¶3). **KK: Just mention it as an outflow condition and reference Kalliadasis' book**
- Exact Re, Ca, β ranges of the 22 training cases (the draft says Ca ≤ 0.06; training includes Ca 0.1).

# DNS validation for Paper 1, and the published data we compare against (9 Dec 2026; results 11 Dec)

What was set up on 9 Dec (evening) for §2.3 of the paper (DNS validation), which experiments it is compared with,
and how their data were digitised. Job IDs and directories are also in `docs/plans/structured-closure-progress.md`
(section "DNS validation runs for the paper"). The ML-side work of the same day is in
`docs/explainers/2026-12-07-lumped-residual-burst-explainer.md` §8.9; §6 below adds the three items that came after it.

**Contents**
1. What a reviewer will ask the DNS to show
2. Scalings: why the papers' R is 1.5 × our Re
3. Liu & Gollub (1994): monochromatic waves at Re 19.33, β 6.4°
4. Denner et al. (2018): inertia-dominated solitary waves at Re 45 and 77, β 20°
5. Mesh study: levels 13/14/15 on the oracle case
6. Other 9 Dec items (lumped seeds, flat-start check, broadband table)
7. How the figures were digitised, and how far to trust the numbers
8. What comes next
9. Results (10–11 Dec): Denner and Dhopeshwar, Liu & Gollub, mesh study and the inlet flux

---

## 1. What a reviewer will ask the DNS to show

The ML closures are trained on our Basilisk DNS, so the paper must show that the DNS itself is right:

| Question | Evidence | Status |
|---|---|---|
| Is the mesh fine enough? | levels 13/14/15, same window | done (§9.3): level 14 converged once the inlet flux is accounted for |
| Is the domain long enough, the outlet harmless? | L100–L1600 length check, ONR report | exists |
| Linear waves right? | comb DNS vs Orr–Sommerfeld (Re 20/120/200) | exists; Liu, Paul & Gollub (1993) adds an experimental curve (§3.4) |
| Nonlinear waves right, against experiment? | Liu & Gollub (1994), Denner et al. (2018) | done (§9.1, §9.2): amplitudes and shapes match; waves 3–7 % slow; C6 open |

The two experiments cover both ends of our parameter space: Liu & Gollub is the low-Re, drag–gravity side
(Re ≈ 19, small angle), Denner is the inertia-dominated side (Re 45–77, reduced Reynolds number δ ≈ 57–110).

## 2. Scalings: why the papers' R is 1.5 × our Re

We use Nusselt scaling: h_N, the **mean** velocity u_N, Re = u_N h_N/ν (`docs/equations.md`).

- **Liu & Gollub (1993, 1994)** use the **surface** velocity u₀ = 3u_N/2, so R = u₀h₀/ν = 1.5 Re, and velocities are
  given as c/u₀. Their R = 29 is our Re = 19.33; their R_c = (5/4) cot β is our (5/6) cot β. Convert with
  Re = R/1.5 and c/u_N = 1.5 c/u₀. Wavenumbers (k h₀) and growth rates per h₀ need no conversion (h₀ = h_N).
- **Denner et al. (2018)** and **Dhopeshwar et al. (2025)** use our scaling (mean velocity), so their Re, Ca, We and c/u_N
  compare directly.

## 3. Liu & Gollub (1994): monochromatic waves at Re 19.33, β 6.4°

**Experiment.** Glass plate 200 cm × 50 cm at β = 6.4°; 54 % glycerin–water, ν = 6.28 cSt, σ = 0.067 N/m (22 °C);
flow rate modulated at frequency f by pressure pulses in the inlet manifold; film thickness by fluorescence imaging
(8–10 µm, 3–4 µm with phase averaging). R = 29 (Re 19.33), W = σ/(ρh₀²g sin β) = 35. h_N = 1.279 mm, so
1 cm = 7.82 h_N.

**Our runs** (`BasC/DNS/oracle/Re019_33_Ca0_00953_theta6_4_f<f>Hz/run_t0/`, from a flat film, `filmflow0_mono.c`,
LX 800, level 14, AMP 0.03, Ca 0.009534):

| f | nondimensional f | job | status |
|---|---|---|---|
| 1.5 Hz | 0.0202 | 54952599 | new, T_END 1000 |
| 3 Hz | 0.0404 | 54952600 | new, T_END 1000 |
| 4.5 Hz | 0.0606 | 51180740 | done to t ≈ 1613 (time limit) |
| 7 Hz | 0.0943 | 51180741 | done to t ≈ 1810 (time limit) |

**What the experiment gives** (digitised, §7):

- *Wave profiles* h/h₀(x) at the four frequencies (their figs 3, 6, 7, 8):

  | f | figure (x range) | h_max/h₀ | h_min/h₀ | wave type |
  |---|---|---|---|---|
  | 1.5 Hz | 3a (45–95 cm), 3b (85–135), 3c (120–170) | 1.41 → 1.48 → 1.48 | 0.84 → 0.78 → 0.76 | solitary humps with capillary ripples; saturate by ~1 m |
  | 3 Hz | 6 (120–170 cm) | 1.27 | 0.69 | approximate solitary waves, strongly interacting |
  | 4.5 Hz | 7a–c (45–170 cm) | 1.10–1.16 | 0.56–0.66 | multipeaked, faster subsidiary waves |
  | 7 Hz | 8 (55–105 cm) | 1.13 | 0.73 | saturated single-peaked, nearly sinusoidal |

- *Wave speed vs frequency* (their fig. 9, R = 29): nonlinear (measured) c/u₀ falls from 2.18 at 1.24 Hz to a minimum
  1.60 at 6 Hz and rises to 1.75 at 10 Hz; the linear speed is flatter (1.90 → 1.71); the linear theory curve is
  also digitised. At our frequencies (c/u_N = 1.5 c/u₀):

  | f | nonlinear c/u₀ | c/u_N |
  |---|---|---|
  | 1.5 Hz | 2.08 | 3.12 |
  | 3 Hz | 1.77–1.85 (three points) | 2.66–2.78 |
  | 4.5 Hz | 1.64–1.68 | 2.46–2.52 |
  | 7 Hz | 1.63 | 2.45 |

- *Phase diagram* (their fig. 2, β 6.4°): at R = 29 the neutral frequency is f_c ≈ 14 Hz, the most amplified
  f_m ≈ 4.2 Hz, and the single/multi-peak boundary f_s ≈ 6.5 Hz. So 1.5, 3 and 4.5 Hz are below f_s (solitary or
  multipeaked waves) and 7 Hz is above (saturated single-peaked): the four runs cover both nonlinear regimes.

**Two limits of the comparison.**
1. *Domain length.* Our domain is 800 h_N = 1.02 m. Their 1.5 Hz fig. 3c, 3 Hz fig. 6 and 4.5 Hz fig. 7c are measured
   at 120–170 cm, beyond it. Inside our domain: fig. 3a (45–95 cm), most of 3b, fig. 7a, fig. 8. The saturated
   waves (1.5 Hz peak 1.48 already at 85–135 cm; 7 Hz) can still be compared by shape, peak, trough and speed.
2. *Forcing amplitude.* Their inlet amplitude is not given; ours is 0.03. The amplitude sets *where* waves saturate,
   not the saturated wave, so compare saturated waves (peak, trough, speed, ripple count), not the x where they
   saturate.

### 3.4 Liu, Paul & Gollub (1993): linear waves

The measured **spatial growth rate and phase speed against wavenumber** (their fig. 14: β 4.6°, R 23 (Re 15.3),
W 62, glycerin–water ν 4.89 cSt, σ 0.069 N/m) and the **neutral curve** f_c(R) at β 5.6° (their fig. 4; R_c = 12.4 ± 0.1
measured, 12.7 theory) are digitised, with their Orr–Sommerfeld curves (Anshus & Goren). The growth peaks at
4.1 × 10⁻³ per h₀ near k h₀ = 0.10; the measured phase speed lies about 0.05 c/u₀ (2–3 %) above theory over most of the range.
These give our OS solver and the comb DNS an experimental check without new runs (OS at their parameters is cheap).

## 4. Denner et al. (2018): inertia-dominated solitary waves at Re 45 and 77, β 20°

**Why this case.** Dhopeshwar et al. (2025, Phys. Fluids 37, 092121; OpenFOAM interFoam, Δx = 0.12 h_N,
Δy = 0.03 h_N, domain 500 × 5 h_N, inlet amplitude 0.05) validate their solver against Denner's cases at
Re 45.1, Ca 0.0255 and Re 77, Ca 0.03623, 7 Hz (their fig. 4: h/h_N and interface velocity u_s/u_N against x).
It is the high-Re test our own data set needs (the training data go to Re 200).

**Experiment** (Denner et al. 2018, JFM 837, 491): glass plate at β = 20°; monochromatic flow-rate forcing by an
oscillating valve; film thickness by PLIF and velocity by PTV at x_m = 0.256 m from the inlet. Three glycerin
solutions; the two cases here use fluid C: 45 % glycerin, ρ 1113 kg/m³, μ 6.42 × 10⁻³ Pa s, σ 0.0597 N/m,
Ka = 346. The amplitude was chosen in the experiment so that waves are fully developed at x_m; its value is not given.
Their DNS: 10 cells per h_N, domain 0.256 m + 50 h_N by 4 h_N, the same semi-parabolic inlet as ours
u = (3/2)[1 + A sin 2πft](2y/h_N − y²/h_N²) u_N, gas co-flow, open outlet.

**Our runs** (`BasC/DNS/validation/denner2018/<case>/run_t0/`, `filmflow0_mono.c`, production mesh LX 800, level 14
(Δx = 0.049 h_N, twice Denner's resolution), CFL 0.1, T_END 600 ≈ 17 forcing periods, snapshots every 5,
AMP 0.05 from Dhopeshwar; gas properties are the code defaults 1.225 kg/m³, 1.79 × 10⁻⁵ Pa s vs Denner's 1.205,
1.82 × 10⁻⁵):

| case | Re | Ca | We | h_N | f* (period) | x_m | job |
|---|---|---|---|---|---|---|---|
| C3 | 45.1 | 0.02536 | 1.14 | 1.103 mm | 0.0327 (30.6) | 232 h_N | 54954092 |
| C6 | 77.0 | 0.03623 | 2.79 | 1.318 mm | 0.0274 (36.5) | 194 h_N | 54954119 |

We and Ka reproduce Denner's table 1 (1.15, 2.79; 346), Ca reproduces Dhopeshwar's.

**What the experiment gives** (their fig. 11, 7 Hz cases; experiment / Denner's DNS):

| case | Re | h_max/h_N | h_min/h_N | c/u_N |
|---|---|---|---|---|
| A2 | 5.2 | 1.11 / 1.14 | 0.87 / 0.86 | 2.55 / 2.55 |
| B1 | 7.5 | 1.30 / 1.29 | 0.73 / 0.70 | 2.68 / 2.60 |
| B2 | 11.7 | 1.50 / 1.48 | 0.60 / 0.62 | 2.46 / 2.51 |
| C1 | 12.4 | 1.57 / 1.47 | 0.46 / 0.59 | 2.84 / 2.63 |
| B3 | 20.6 | 1.67 / 1.63 | 0.55 / 0.59 | 2.40 / 2.35 |
| **C3** | **45.1** | **1.93 / 1.81** | **0.47 / 0.53** | **2.40 / 2.41** |
| C4 | 65.1 | 1.92 / 1.77 | 0.53 / 0.55 | 2.09 / 2.21 |
| **C6** | **77.0** | **1.82 / 1.74** | **0.53 / 0.57** | **2.10 / 2.04** |

Plus the instantaneous h(x) and u_s(x) around x_m for A2, B1, B3, C1, C3, C6 (their figs. 9–10; about 20 experimental
points and their full DNS curve per case, and their low-dimensional model in fig. 9). Their own DNS is 4–8 % low on
the peak at high Re; that is the agreement to aim for. For C3 the measured profile has peak 1.91, trough 0.56 and
peak u_s/u_N 2.38; for C6 1.82, 0.59 and 2.23.

**How the comparison will be done.** At x_m: wave speed from crest tracking between snapshots, h_max, h_min, and
h(x), u_s(x) aligned at the crest against figs. 9–10.

## 5. Mesh study: levels 13/14/15 on the oracle case

The oracle case (Re 120, Ca 0.01, β 45°, 10 Hz) is where the *a posteriori* results are measured. The earlier
L14/L15 comparison stopped at t = 650 (level 15 is expensive) and its two runs used different time steps.

- **Window t = 650–750.** The initial disturbance has left the domain by t ≈ 410 and the forcing is monochromatic, so
  650–750 is the same periodic state as the oracle window 1800–1900 (2.14 forcing periods of 46.75).
- **Each level restarts from its own t = 650 dump.** A level-14 dump cannot be restarted at level 15: on the
  multigrid Basilisk's `restore()` sets the grid depth from the dump.
- **Identical settings:** `filmflow_restart_mono.c`, CFL 0.05, DT 0.003, column profiles every 0.01 (closure terms
  with the one-step ∂ₜ), snapshots and dumps every 50.

| level | Δx/h_N | from | job |
|---|---|---|---|
| 13 | 0.098 | flat film to t 650 (54953562), then restart (54953563, afterok) | |
| 14 | 0.049 | `L800/dump-000650` | 54953560 |
| 15 | 0.024 | `L800_Level15/dump-000650` | 54953561 (32 CPUs) |

Directory `codes/basilisk/physics-tests/bc-blowup-fix/length-check/mesh_restart_t650/`, about 73 GB in total.

Caveats: most waves inside 650–750 were made before 650 (waves need ~400 time units to cross the domain), so each
level carries its own history; only x ≲ 190 is generated inside the window. The October level-15 source is not in its
directory; its waves match level 14 (crest 1.833 vs 1.834, wavelength 90.5 vs 89.8), so it is taken to have the same
10 Hz, amplitude 0.03 forcing as the restart code; the profiles will be checked for a jump at t = 650. The level-14
650–750 profiles will also be compared with the 1800–1900 oracle profiles, to confirm the two windows are equivalent.

## 6. Other 9 Dec items

- **Lumped σ 0.5, seeds 2–4.** The best broadband result (0.080) is one seed; seed 1 was 0.216. Training 54951158
  (`SWEEP=lumpseed`), then ROM tests and `_sg2` broadband runs by chain 54951160.
- **Oracle from a flat film, Lavalle.** Started at t = 0 with the periodic DNS inlet, the Lavalle ROM settles into its
  own periodic state over 1800–1900: wavelength 69 against 90 in the DNS, crest 0.65 of the DNS. The restarted runs
  carry the DNS state for ~400 time units; the flat start shows each model's own attractor. Shift and shifted error are
  meaningless when the wavelength differs; the ML flat-start runs will be compared by wavelength, crest height and
  h PDF.
- **`scripts/structured-closure/broadband_table.py`:** one table of all broadband results (PDF distance per case,
  mean over finished cases, crest ratio, crashes).

## 7. How the figures were digitised, and how far to trust the numbers

HiPerGator has no poppler; the tools are in `scripts/validation/` (README there), the data and a README per paper in
`datasets/BasC/DNS/validation/{denner2018,liu_gollub}/digitized/`.

- **Denner (2018): vector figures.** The figures are embedded PDF drawings. `pdfpaths.py` interprets the PDF drawing
  commands and returns every line and marker in page coordinates; axis ticks give the mapping. The values are exact to
  plotting precision. Checks: fig. 11 markers fall on table 1's Re values to 0.1, its speeds agree with those printed in
  fig. 10 to 0.01, and the re-plotted curves match the figures.
- **Liu & Gollub (1993, 1994): scanned pages.** Rendered at 300 dpi with ghostscript; each panel is calibrated by its
  axis frame (the frame edges are the axis limits).
  - Profiles (1994 figs 3, 6, 7, 8): automatic, column by column; the line is ~3 px thick, so about ±0.005 in h/h₀.
    The CSV keeps the vertical extent of the line at steep fronts.
  - Markers (1994 figs 2, 9; 1993 figs 4, 14): read from crops with a calibrated grid, filled triangles in fig. 9
    located automatically (agree with the reading to ±0.01). Precision ±0.005–0.01 in c/u₀, ±0.2 Hz in fig. 2.

## 8. What comes next

1. ~~When the Denner runs finish: speed, h_max, h_min, h(x), u_s(x) at x_m against §4~~ (done, §9.1).
2. ~~Liu & Gollub: saturated profiles, peaks and speeds against §3~~ (done, §9.2); still open: OS at fig. 14's parameters.
3. ~~Mesh study: wave statistics and closure terms across levels 13/14/15~~ (done, §9.3); still open: the 650–750 vs
   1800–1900 check.
4. Write §2.3 of the paper from 1–3 with the grid and domain studies of the ONR report.

## 9. Results (10–11 Dec)

All validation runs finished. Scripts: `scripts/validation/denner_compare.py`, `digitize_dhopeshwar.py`,
`liu_gollub_compare.py`, `scripts/mesh_study/compare_levels.py`. Figures (data store, not in git):
`validation/denner2018/comparison/denner_C3_C6_profiles{,_mean}.png`, `validation/liu_gollub/comparison/liu_gollub_profiles.png`,
`ClosureData/mesh_study/levels_13_14_15/crest_aligned_levels.png`.

### 9.1 Denner et al. (2018), C3 and C6

Snapshots t = 400–600 (every 5), within one wavelength of x_m = 0.256 m. h from the column integral of f; u_s is u in
the topmost cell with f ≥ 0.5; h_max and h_min are means over all crests and troughs in the window; c from crest
displacement between snapshots.

| case | quantity | ours (± sd) | experiment | Denner DNS |
|---|---|---|---|---|
| C3 | h_max/h_N | 1.805 ± 0.015 | 1.928 | 1.809 |
| C3 | h_min/h_N | 0.511 ± 0.036 | 0.468 | 0.527 |
| C3 | c/u_N | 2.236 ± 0.014 | 2.395 | 2.408 |
| C6 | h_max/h_N | 1.686 ± 0.120 | 1.823 | 1.740 |
| C6 | h_min/h_N | 0.631 ± 0.110 | 0.525 | 0.565 |
| C6 | c/u_N | 2.021 ± 0.042 | 2.095 | 2.039 |

**Three-way profile comparison.** Dhopeshwar et al. (2025) validated their OpenFOAM solver on the same two cases (their
fig. 4) with the same inlet forcing, u = U_N(z)[1 + 0.05 sin 2πft]. Their figure is a raster image in the PDF; it was
digitised from pixels (frame and tick calibration, black-curve tracing), and the blue experimental markers in it,
checked against the exact vector digitisation of Denner's figure, agree to 0.003 in h and 0.1 mm in x. Rms against the
experimental points, h / u_s, with each profile shifted in x to its best fit:

| case | ours | Denner DNS | Dhopeshwar |
|---|---|---|---|
| C3 | 0.085 / 0.163 | 0.084 / 0.205 | 0.080 / 0.179 (shifted 1.2 mm upstream) |
| C6 | 0.134 / 0.274 | 0.051 / 0.116 | 0.077 / 0.091 |

**Reading.** C3 is as good as both published DNS: wave shape, front, capillary ripples and crest height match Denner's
DNS; like theirs, the crest is ~6 % below the experiment. C6 is worse than both: the crest u_s is 13 % low (1.94 vs 2.23)
although the crest height is right (1.73 vs Denner's DNS 1.74), and strong capillary ripples ahead of the crest (h ≈ 0.93)
raise h_min by 20 %. It is not an unlucky snapshot: the snapshot with the most typical crest (t = 415) gives the same
numbers (`--pick mean`). Gas properties are physical air. C6's crest heights vary from wave to wave (sd 0.12 vs 0.015 for
C3), so its waves are not yet a steady train at x_m. Open.

### 9.2 Liu & Gollub (1994)

Last 200 time units of each run (snapshots every 10). Wavelength from the spatial autocorrelation of h, and
c = λ f* (at 7 Hz a crest moves ~1 wavelength between snapshots, so tracking would alias). One main crest and one deepest
trough per experimental wavelength (otherwise the capillary ripples count as crests). Their 120–170 cm profiles lie
beyond our 1.02 m domain and are compared with our saturated waves at 75–100 cm; the amplitude sets where waves saturate,
not the saturated wave (§3).

| f | crest ours / exp | trough ours / exp | λ ours / exp (cm) | c/u_N ours / exp |
|---|---|---|---|---|
| 1.5 Hz | 1.48 / 1.48 | 0.72 / 0.80 | 19.1 / 19.8 | 3.02 / 3.12–3.27 |
| 3 Hz | 1.25 / 1.25 | 0.69 / 0.74 | 8.15 / 8.74 | 2.58 / 2.66–2.77 |
| 4.5 Hz | 1.17 / 1.14 | 0.71 / 0.60 | 5.16 / 5.34 | 2.45 / 2.46–2.52 |
| 7 Hz | 1.14 / 1.10 | 0.75 / 0.76 | irregular / 3.17 | – / 2.45 |

**Reading.** At 1.5 and 3 Hz the saturated crests match to 0.005 and the profile shape (front steepness, number and
spacing of ripples) matches; inside the domain (fig. 3a) the profile rms is 0.07 and the crest grows downstream
(1.35 → 1.51) as in the experiment. Our troughs are 0.05–0.08 deeper: the deepest point is the first capillary dip behind
the front, which their imaging (3–4 µm with phase averaging) and the digitisation smooth. At 4.5 Hz wavelength and speed
agree to 1–3 %, with extra subsidiary bumps between crests. At 7 Hz the experiment is a regular near-sinusoidal train and
ours is irregular with coalescence (the run stopped at t = 1810; 7 Hz is close to their single/multi-peak boundary
f_s ≈ 6.5 Hz, where a sideband instability is plausible).

### 9.3 Mesh study, levels 13/14/15, and the inlet flux

Column profiles, one per time unit, t = 651–750; crests of Gaussian-smoothed h (σ 0.3 h_N, so the smoothing is the same
on every grid); celerity from crests matched between times.

| level | cells per h_N | inlet q | celerity | c / q_in^(2/3) | crest | trough | λ |
|---|---|---|---|---|---|---|---|
| 13 | 10.2 | 0.973 | 1.896 | 1.931 | 2.013 | 0.421 | 89.6 |
| 14 | 20.5 | 0.981 | 1.899 | 1.923 | 1.948 | 0.408 | 89.8 |
| 15 | 41.0 | 0.999 | 1.921 | 1.922 | 1.946 | 0.403 | 90.5 |

**The raw celerity does not converge** (+0.1 % from 13 to 14, +1.2 % from 14 to 15), and level 15 has a larger mean h.
The reason is the inlet, not the waves: the imposed semi-parabolic profile does not carry q = 1 on the grid. The flux
deficit depends on where y = h_N falls inside a cell (at 0.24, 0.48 and 0.96 of a cell at levels 13, 14, 15), so it is
not a smooth function of Δx. In Nusselt scaling q ∝ h³ and u ∝ h², so the velocity scale of the film actually carried
is q_in^(2/3). **Divided by it, the celerity converges monotonically** (observed order 2.9) and level 14 is within
0.06 % of the Richardson value. Crest height level 14 vs 15: 0.1 %; trough 0.005. Crest-aligned h, q and ∫u² dy differ
by ~3 % between 14 and 15; the wall shear differs most (15 %, under the capillary ripples), in line with the earlier
finding that the closure terms converge after smoothing but not at grid scale. No jump at the t = 650 restart.

**Every level-14 DNS carries 1.3–1.7 % too little flux**: q at x = 2–10 is 0.983–0.987 in Denner C3/C6, Liu & Gollub
1.5 Hz and two production cases (Re080_Ca0_010_θ90, Re020_Ca0_010_θ45). The effective Re of the training and
validation DNS is therefore ~1.5 % below nominal and the velocity scale ~1 % low.

### 9.4 What this means for the paper

1. **Mesh:** level 14 is converged for the wave statistics (speed after the flux correction, crest, trough, wavelength)
   and for the smoothed closure terms. This answers the mesh question.
2. **Experiments:** amplitudes and shapes agree with both experiments at low Re (Liu & Gollub 1.5 and 3 Hz) and at
   Re 45 (Denner C3), as well as the published DNS do.
3. **Wave speed: our waves are 3–7 % slow in both experiments** (Liu & Gollub 1.5 and 3 Hz, Denner C3). About 1 % is the
   inlet flux deficit; the rest is not resolution. Remaining candidates: fluid properties (ν sets u_N; a few % in ν moves
   c/u_N), and the inlet amplitude and shape. Denner's own DNS gets C3's speed right (+0.5 %), so a residual model or
   setup difference exists.
4. **Inlet flux:** quote Re from the actual DNS flux in the paper. Checked on 11 Dec: the broadband ROM inlet does use
   q = 1 while its DNS reference carries 0.980–0.982, so the ROM runs ~2 % above the DNS flux. An exploratory
   flux-matched inlet (ROM key `q_inlet_scale`, broadband suffix `_qin`) was tested on 11 Dec (77 runs, no crashes;
   progress doc, "Broadband ROM inlet flux"). The predicted 0.02–0.03 gain in the h-PDF distance does not appear:

   | closure (mean over 7 held-out cases; seeds 0–4 for ML) | q = 1 | flux-matched |
   |---|---|---|
   | Lavalle | 0.230 | 0.220 (lower in every case) |
   | lumped OS, 15 cases | 0.121 ± 0.049 | 0.120 ± 0.046 |
   | lumped OS, 22 cases | 0.104 ± 0.034 | 0.105 ± 0.031 |

   For the learned closures each seed moves by −0.007 to +0.009, which is noise against the seed spread; ranking and
   best seed are unchanged. So the ROM–DNS comparison does not depend on the 2 % flux offset. Suggestion: keep q = 1
   as the headline numbers and give the flux-matched runs as a robustness line. Not decided yet (Krishna).
5. **Open:** C6 (crest u_s 13 % low, ripples ahead of the crest), and the 7 Hz Liu & Gollub irregularity.

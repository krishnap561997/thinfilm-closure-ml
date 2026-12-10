# DNS validation for Paper 1, and the published data we compare against (9 Dec 2026)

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

---

## 1. What a reviewer will ask the DNS to show

The ML closures are trained on our Basilisk DNS, so the paper must show that the DNS itself is right:

| Question | Evidence | Status |
|---|---|---|
| Is the mesh fine enough? | levels 13/14/15, same window | runs submitted (§5); earlier L14/L15 study only to t = 650 |
| Is the domain long enough, the outlet harmless? | L100–L1600 length check, ONR report | exists |
| Linear waves right? | comb DNS vs Orr–Sommerfeld (Re 20/120/200) | exists; Liu, Paul & Gollub (1993) adds an experimental curve (§3.4) |
| Nonlinear waves right, against experiment? | Liu & Gollub (1994), Denner et al. (2018) | runs submitted (§3, §4) |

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

1. When the Denner runs finish: speed, h_max, h_min, h(x), u_s(x) at x_m against §4.
2. Liu & Gollub: saturated profiles, peaks and speeds against §3 inside the 1.02 m domain; OS at fig. 14's parameters.
3. Mesh study: wave statistics and closure terms across levels 13/14/15; the 650–750 vs 1800–1900 check.
4. Write §2.3 of the paper from 1–3 with the grid and domain studies of the ONR report.

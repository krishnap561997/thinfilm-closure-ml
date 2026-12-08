# Lavalle model: derivation and linearization

Nov 19, 2026 · @Krishnaprasad

## 1. The model being linearized

This is the final Lavalle model from `docs/equations.md` section 3, in Nusselt scaling with Λ = 3. The mass equation is exact. The momentum equation uses the first-order closures of Lavalle et al. (2015):

```latex
\partial_t h + \partial_x q = 0
```

```latex
\partial_t q + \partial_x\!\left(\frac{q^2}{h} + \frac{2\Lambda^2 h^5}{225} + \frac{3\cot\beta}{2Re}\,h^2\right) = \frac{1}{Re}\left(3h - \frac{3q}{h^2}\right) + \frac{h\,h_{xxx}}{We} + \frac{2}{Re}\,q_{xx}
```

The hydrostatic term is cosβ/(2Fr²) h². Using Fr² = Re sinβ/3 it becomes 3cotβ/(2Re) h². We = Re·Ca.

| Term | Physical meaning | Origin in the model |
| --- | --- | --- |
| q²/h | Inertia of the flow rate | Shkadov's 6q²/(5h), with the 1/5 part rewritten in terms of h |
| 2Λ²h⁵/225 | Inertial correction from the Nusselt profile | 1/45 - 1/75 = 2/225 (equations.md section 3 notes) |
| 3cotβ h²/(2Re) | Gravity normal to the plane (hydrostatic pressure) | cosβ/(2Fr²) h² |
| 3h/Re | Gravity along the plane, which drives the flow | Λh/Re |
| -3q/(Re h²) | Wall friction, pulling q toward h³ | Wall shear τ\_w = 3q/h² |
| h h\_xxx / We | Surface tension | We = Re Ca |
| (2/Re) q\_xx | Streamwise viscous diffusion of the flow rate | Second-order dissipative term |

The closures are used as written in `equations.md`. I have not re-derived them from Navier–Stokes here. That derivation is a separate step, and it is listed in section 6.

## 2. Base state: the flat Nusselt film

The base state is h = 1 and q = 1, with no x-dependence. Every x-derivative vanishes, so the flux term is zero. The friction term is (1/Re)(3 - 3) = 0, so the film is steady.

More generally, any flat film with q = h³ is steady. Friction vanishes there because 3q/h² = 3h when q = h³, so the balance holds for every thickness, not only h = 1. Using h = 1 as the base state fixes the flow rate at q = 1.

## 3. Linearization about h = q = 1

Write h = 1 + η and q = 1 + ξ, with η and ξ small. Expand each term to first order and drop products of η and ξ.

**Expansions used:**

- q²/h = (1 + 2ξ)(1 - η) ≈ 1 + 2ξ - η. The linear part is 2ξ - η.
- 2Λ²h⁵/225 = 0.08 h⁵ ≈ 0.08 + 0.4η. The linear part is 0.4η.
- (3cotβ/(2Re)) h² ≈ 3cotβ/(2Re) + (3cotβ/Re)η. The linear part is (3cotβ/Re)η.
- 3q/h² = 3(1 + ξ)(1 - 2η) ≈ 3 + 3ξ - 6η. The linear part is 3ξ - 6η.

**Flux.** Adding the linear parts of the three flux terms gives 2ξ + Gη, where

```latex
G = -\frac{3}{5} + \frac{3\cot\beta}{Re}
```

-0.6 is -3/5 exactly. The first two flux terms together give -η + 0.4η = -0.6η, which is where the -0.6 comes from.

**Friction.** The source is (1/Re)(3h - 3q/h²). Its linear part is (1/Re)(3η - 3ξ + 6η) = (1/Re)(9η - 3ξ).

**Linear system.** The mass equation is exact and linear. The momentum equation becomes:

```latex
\partial_t \eta + \partial_x \xi = 0
```

```latex
\partial_t \xi + 2\,\partial_x \xi + G\,\partial_x \eta = \frac{1}{Re}\left(9\eta - 3\xi\right) + \frac{1}{We}\,\partial_x^3 \eta + \frac{2}{Re}\,\partial_x^2 \xi
```

The surface-tension term keeps only h h\_xxx ≈ η\_xxx, since h = 1 at the base state.

## 4. Normal modes and the dispersion relation

Take η = η̂ e^{iθ} and ξ = ξ̂ e^{iθ} with θ = k(x - ct). Then ∂\_t → -ikc and ∂\_x → ik.

**Step 1: mass equation.** Substituting gives -ikc η̂ + ik ξ̂ = 0. So

```latex
\hat\xi = c\,\hat\eta
```

The flow-rate perturbation equals c times the thickness perturbation. This is the kinematic relation that the Orr–Sommerfeld surface condition also gives.

**Step 2: momentum equation.** Substitute the normal modes. Use (ik)³ = -ik³ and (ik)² = -k²:

```latex
(-ikc + 2ik)\,\hat\xi + ik\,G\,\hat\eta = \frac{9}{Re}\hat\eta - \frac{3}{Re}\hat\xi - \frac{ik^3}{We}\hat\eta - \frac{2k^2}{Re}\hat\xi
```

**Step 3: substitute ξ̂ = c η̂.** Divide by η̂:

```latex
-ikc^2 + 2ikc + ikG = \frac{9}{Re} - \frac{3c}{Re} - \frac{ik^3}{We} - \frac{2k^2c}{Re}
```

**Step 4: collect terms.** Move everything to the left:

```latex
-ik\,c^2 + \left(2ik + \frac{3}{Re} + \frac{2k^2}{Re}\right)c + ik\,G - \frac{9}{Re} + \frac{ik^3}{We} = 0
```

This is a quadratic in c. Its coefficients are a = -ik, b = 2ik + 3/Re + 2k²/Re and d = ikG - 9/Re + ik³/We. Of its two roots, the one with the larger imaginary part is the least stable mode, which is what `lavalle_temporal` returns.

The growth rate is k c\_i, the phase speed is c\_r, and the terms in b and d carry the same physics as in section 3.

## 5. Checks against the solver and Orr–Sommerfeld

**The exact c(k).** Divide the quadratic from section 4 by its leading coefficient −ik. Using 1/(ik) = −i/k, it becomes

```latex
c^2 - P\,c - Q = 0, \qquad P = 2 - \frac{i\,(3 + 2k^2)}{k\,Re}, \qquad Q = G + \frac{k^2}{We} + \frac{9i}{k\,Re}
```

with G = −3/5 + 3cotβ/Re and We = Re·Ca. The quadratic formula gives the two roots:

```latex
c(k) = \frac{P}{2} \pm \sqrt{\frac{P^2}{4} + Q}
```

The physical wave is the root with the larger Im c, the one `lavalle_temporal` returns. With the principal square root it was the + root in the cases I checked. For example, at Re = 20, cotβ = 1, Ca = 0.04 and k = 0.05 it gives c = 2.505 + 0.490i, while the − root is −0.505 − 3.495i, a strongly damped mode. Both values match the solver.

This formula is exact, but it does not show how c depends on Re and cotβ. The small-k expansion below does.

**The small-k expansion in terms of P and Q.**

*Step 1: split P and Q by powers of k.* Both contain 1/k, so write

```latex
P = \frac{p_{-1}}{k} + p_0 + p_1 k, \qquad Q = \frac{q_{-1}}{k} + q_0 + q_2 k^2
```

```latex
p_{-1} = -\frac{3i}{Re},\quad p_0 = 2,\quad p_1 = -\frac{2i}{Re}, \qquad q_{-1} = \frac{9i}{Re},\quad q_0 = G,\quad q_2 = \frac{1}{We}
```

*Step 2: expand c² and Pc.* With c = c₀ + c₁k + c₂k² + c₃k³ + …

```latex
c^2 = c_0^2 + 2c_0c_1\,k + (c_1^2 + 2c_0c_2)\,k^2 + \dots
```

```latex
Pc = \frac{p_{-1}c_0}{k} + (p_{-1}c_1 + p_0c_0) + (p_{-1}c_2 + p_0c_1 + p_1c_0)\,k + (p_{-1}c_3 + p_0c_2 + p_1c_1)\,k^2 + \dots
```

*Step 3: set each power of k in c² − Pc − Q = 0 to zero.* Each order brings in one new coefficient, multiplied by p₋₁, so they can be solved one at a time.

- Order k⁻¹: −p₋₁c₀ − q₋₁ = 0, so c₀ = −q₋₁/p₋₁ = 3.
- Order k⁰: c₀² − p₋₁c₁ − p₀c₀ − q₀ = 0, so c₁ = (c₀² − p₀c₀ − q₀)/p₋₁ = (3 − G)(iRe/3) = i(1.2Re − cotβ).
- Order k¹: 2c₀c₁ − p₋₁c₂ − p₀c₁ − p₁c₀ = 0, so c₂ = (2c₀c₁ − p₀c₁ − p₁c₀)/p₋₁ = (4c₁ + 6i/Re)(iRe/3) = (4iRe/3)c₁ − 2.
- Order k²: c₁² + 2c₀c₂ − p₋₁c₃ − p₀c₂ − p₁c₁ − q₂ = 0, so c₃ = (c₁² + 4c₂ + 2ic₁/Re − 1/We)(iRe/3).

These match the steps below, which use the original quadratic. Dividing by p₋₁ = −3i/Re is the same as multiplying by iRe/3.

I expanded the quadratic for small k, with c = 3 + c₁k + c₂k² + … Substitute into the quadratic from section 4 and collect powers of k.

Step by step, with c = 3 + c₁k + c₂k² + … in the quadratic from section 4:

1. Square c. c² = 9 + 6c₁k + (c₁² + 6c₂)k² + …
2. Order k⁰. (3/Re)c − 9/Re = (3/Re)(c₀ − 3) = 0, so c₀ = 3.
3. Order k¹. From −ikc²: −9i. From 2ikc: 6i. From (3/Re)c: (3/Re)c₁. From ikG: iG₀, where G₀ = −0.6 + 3cotβ/Re. Their sum is zero, which gives c₁ = i(1.2Re − cotβ). G does not depend on k, so it enters only at this order.
4. Order k². From −ikc²: −6ic₁. From 2ikc: 2ic₁. From (3/Re)c: (3/Re)c₂. From (2k²/Re)c: 6/Re. The ikG and −9/Re terms have no k² part. Their sum is zero, which gives −4ic₁ + (3/Re)c₂ + 6/Re = 0.
5. Solve. c₂ = (4iRe/3)c₁ − 2. Substituting c₁ gives −(8/5)Re² + (4/3)Re cotβ − 2.

The term ik³/We first enters at O(k³), so it does not affect c₂.

**Higher orders (Lavalle only).** Using c₀ = 3, c₁ = iD with D = 1.2Re − cotβ, and c₂ from step 5, the k³ and k⁴ balances are:

```latex
\frac{3}{Re}c_3 = i c_1^2 + 4i c_2 - \frac{2}{Re}c_1 - \frac{i}{We}
```

These come from the k³ terms: −i·s₂ (with s₂ = c₁² + 6c₂), 2ic₂, (3/Re)c₃, (2/Re)c₁ and i/We. The ikG term has no k³ part. Using We = Re·Ca and c₁² = −D² gives

```latex
c_3 = \frac{iRe}{3}\left(-D^2 - \frac{16}{3}Re\,D - 8 - \frac{2D}{Re}\right) - \frac{i}{3Ca}
```

For k⁴, with s₃ = 2c₁c₂ + 6c₃:

```latex
\frac{3}{Re}c_4 = 2i c_1 c_2 + 4i c_3 - \frac{2}{Re}c_2
```

Since the growth rate is σ = k·Im c, these give

```latex
\sigma = D k^2 - \left[\frac{Re}{3}\left(D^2 + \frac{16}{3}Re\,D + 8\right) + \frac{2D}{3} + \frac{1}{3Ca}\right]k^4 + O(k^5)
```

The last term, −k⁴/(3Ca), matches the capillary term in Benney's growth rate. The Re-dependent k⁴ terms are beyond Benney. At Re = 20, cotβ = 1, Ca = 0.04 they give σ ≈ 23k² − 19959k⁴.

**Orr–Sommerfeld at the same orders.** Expand φ = φ₀ + kφ₁ + k²φ₂ + … and c = c₀ + c₁k + c₂k² + …, with η̂ = 1 as in the OS derivation doc. Collect each power of k in the bulk equation and the four surface conditions.

1. Order k⁰. The bulk equation is φ₀'''' = 0, with φ₀(0) = φ₀'(0) = 0, φ₀''(1) = 3 (tangential) and φ₀'''(1) = 0 (normal). So φ₀ = 3z²/2. The kinematic condition φ(1) = c − 3/2 gives c₀ = 3.
2. Order kⁿ, n ≥ 1. The bulk equation gives φₙ'''' in terms of lower orders only. Integrate four times and add az² + bz³. The wall conditions remove the constant and linear terms. The tangential and normal conditions at order kⁿ fix a and b. The kinematic condition then gives cₙ = φₙ(1).
3. Order k¹. The bulk equation is φ₁'''' = iRe\[(U − 3)φ₀'' + 3φ₀\] = 9iRe(z − 1). The tangential condition gives φ₁''(1) = 0. The normal condition gives φ₁'''(1) = 3i cotβ − (9/2)iRe. Solving gives φ₁ and c₁, shown after this list.
4. Orders k² to k⁴ follow the same steps. I did them in sympy, since the polynomials get long.

```latex
\phi_1 = \frac{i z^2}{40}\left(3Re\,z^3 - 15Re\,z^2 + 20\cot\beta\,z + 60Re - 60\cot\beta\right), \qquad c_1 = \phi_1(1) = i\left(\tfrac{6}{5}Re - \cot\beta\right)
```

The O(k²) result is the c₂,OS already used above. The O(k³) growth coefficients, written with D = 1.2Re − cotβ, are:

```latex
\mathrm{Im}\,c_{3,OS} = -\frac{2}{5}Re\,D^2 - \left(\frac{11819}{5775}Re^2 + \frac{9}{5}\right)D - \frac{23229}{5600}Re + \frac{6}{125125}Re^3 - \frac{1}{3Ca}
```

```latex
\mathrm{Im}\,c_{3,L} = -\frac{1}{3}Re\,D^2 - \left(\frac{16}{9}Re^2 + \frac{2}{3}\right)D - \frac{8}{3}Re - \frac{1}{3Ca}
```

| Term in Im c₃ | Lavalle | Orr–Sommerfeld | Lavalle / OS |
| --- | --- | --- | --- |
| Re D² | −1/3 = −0.333 | −2/5 = −0.400 | 0.83 |
| Re² D | −16/9 = −1.778 | −11819/5775 = −2.047 | 0.87 |
| D | −2/3 = −0.667 | −9/5 = −1.800 | 0.37 |
| Re | −8/3 = −2.667 | −23229/5600 = −4.148 | 0.64 |
| Re³ | 0 | 6/125125 ≈ 4.8 × 10⁻⁵ | — |
| 1/Ca | −1/3 | −1/3 | 1 |

The O(k⁴) terms are real, so they change the phase speed:

```latex
c_{4,OS} = \tfrac{89286768}{14889875}Re^4 - \tfrac{1237066}{175175}Re^3\cot\beta + \tfrac{542}{315}Re^2\cot^2\beta + \tfrac{1093417}{73920}Re^2 - \tfrac{619}{84}Re\cot\beta + \tfrac{11}{2} + \tfrac{10\,Re}{21\,Ca}
```

```latex
c_{4,L} = \tfrac{1072}{225}Re^4 - \tfrac{752}{135}Re^3\cot\beta + \tfrac{4}{3}Re^2\cot^2\beta + \tfrac{328}{45}Re^2 - \tfrac{28}{9}Re\cot\beta + \tfrac{4}{3} + \tfrac{4\,Re}{9\,Ca}
```

**Check against the solver.** At Re = 20, cotβ = 1, Ca = 0.04 the series gives Im c₃ = −23193 (OS) and −19959 (Lavalle). (c − series to k³)/k⁴ from `temporal` and `lavalle_temporal` tends to c₄ as k → 0: 907966 against c₄,OS = 909642, and 720231 against c₄,L = 721358, at k = 10⁻³. A second case (Re = 5, cotβ = 2, Ca = 0.1) agrees to 0.03%. The earlier fitted value of −27131 was wrong: c₄ is large, so the fit over 0.01 ≤ k ≤ 0.05 was not in the series regime.

**What it means.** The growth rate is σ = Dk² + Im c₃ k⁴ + O(k⁶). Capillarity enters both models identically. Every inertial k⁴ term is weaker in Lavalle, by 13–17% in the Re D² and Re² D terms and by 36% in the Re term. So at small k Lavalle damps too little and grows slightly too fast.

**Where the series stops.** At the oracle case (Re = 120, Ca = 0.01, cotβ = 1) the two-term series is within 0.3% of the solver at k = 10⁻³ but already wrong by a factor of 7 at k = 5 × 10⁻³, where Re·k ≈ 0.6.

| k | σ OS (solver) | σ Lavalle | Lavalle / OS |
| --- | --- | --- | --- |
| 0.001 | 1.381 × 10⁻⁴ | 1.387 × 10⁻⁴ | 1.005 |
| 0.005 | 2.154 × 10⁻³ | 2.247 × 10⁻³ | 1.043 |
| 0.01 | 4.919 × 10⁻³ | 5.198 × 10⁻³ | 1.057 |
| 0.05 | 1.730 × 10⁻² | 1.704 × 10⁻² | 0.985 |
| 0.1 | 2.445 × 10⁻² | 2.152 × 10⁻² | 0.880 |
| 0.17 | 2.993 × 10⁻² | 2.274 × 10⁻² | 0.760 |
| 0.3 | 3.376 × 10⁻² | 2.068 × 10⁻² | 0.613 |

Lavalle grows faster than OS up to k ≈ 0.045, as the k⁴ coefficients predict, and slower beyond. The 39% deficit at k = 0.3 matches the explainer. That deficit lies at Re·k ≈ 36, far outside the range where the long-wave series converges. More terms of the series will not locate it.

**Order k⁰.** The terms are (3/Re)(c - 3) = 0, so c = 3 at leading order. This is the kinematic wave speed.

**Order k¹.** The terms are (3/Re)c₁k + ik(G - 3) = 0, which gives

```latex
c_1 = i\left(1.2\,Re - \cot\beta\right)
```

The growth rate at this order is k c\_i = k²(1.2 Re - cotβ). This is Benney's result, so Lavalle reproduces it.

**Order k².** The terms are -4i c₁ k² + (3/Re) c₂ k² + (6/Re) k² = 0. Solving gives

```latex
c_2 = \frac{4i\,Re}{3}\,c_1 - 2 = -\frac{8}{5}Re^2 + \frac{4}{3}Re\cot\beta - 2
```

**Numerical check.** At Re = 20, cot β = 1, Ca = 0.04 and k = 2.5 × 10⁻⁴, `lavalle_temporal` gives (c\_r - 3)/k² = -615.3. The formula gives -615.3. At Re = 120, cot β = 1, Ca = 0.01 and k = 10⁻⁴, the solver gives -22872 against -22882 from the formula. The remaining 0.04% is probably from terms beyond O(k²). I did not check this.

**Comparison with Orr–Sommerfeld at O(k²).** The OS coefficient is c\_2,OS = -3 - (12/7)Re² + (10/7)Re cotβ (from the OS expansion in the derivation). The terms are:

| Coefficient | Lavalle | Orr–Sommerfeld |
| --- | --- | --- |
| Re² | -8/5 = -1.600 | -12/7 = -1.714 |
| Re cotβ | 4/3 = 1.333 | 10/7 = 1.429 |
| constant | -2 | -3 |

**The O(k) and k² growth terms agree exactly. Only the real part of c differs, at O(k²). The Re² coefficient is about 7% low in Lavalle's model (1.6 against 1.714).**

## 6. Where the model is missing physics

The linear Lavalle model and the Orr–Sommerfeld problem agree exactly at the Benney order. They differ at O(k²) in the real part of c, and in the growth rate from O(k³).

**What the derivation shows.** The O(k²) difference is in the Re², Re cotβ and constant coefficients (section 5). The model is truncated at first order in the closures. The flux, friction and viscous terms are approximations of the exact integrals over the Orr–Sommerfeld eigenfunction.

**What the project already measured.** In `docs/explainers/2026-11-16-structured-closure-explainer.md`, section 2.7, the linear growth of Lavalle's model is about 8% low near the 10 Hz forcing and about 40% low at the Orr–Sommerfeld maximum, k ≈ 0.3. Those are numerical results from the project. I have not reproduced them here.

**Where the growth error starts.** Section 5 carries both expansions to O(k⁴). At small k Lavalle's growth is slightly too high, because its inertial k⁴ damping is 13–36% weaker than OS. The deficit the project measured (8% near 10 Hz, 40% at k ≈ 0.3) is at moderate k, where Re·k ≫ 1 and the series no longer converges. Finding its source needs a finite-k comparison of the closures, not more series terms. One option is the B.7 closure integrals over the OS eigenfunction in `linear_targets.py`.

**Caveat on the source.** `docs/equations.md` section 3 notes that the 1/Re factor on the wall shear is placed differently in an earlier report. I used the form as written in the file. Section 6 of the same file says a draft has a spurious factor of 2. That section is not used here.

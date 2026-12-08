# Orr–Sommerfeld derivation: linearization

Nov 19, 2026 · @Krishnaprasad

## 1. Split the variables

Write each field as base plus perturbation: u = U + ũ, w = w̃, p = P + p̃. A tilde marks a perturbation, and a prime always means a derivative (d/dz). The base state U = 3z - 3z²/2, P = 3 cot β (1 - z) is an exact solution, so only perturbation terms are left after substitution.

```latex
u = U(z) + \tilde u, \qquad w = \tilde w, \qquad p = P(z) + \tilde p
```

## 2. Linearize the momentum equations

Start from the nondimensional x-momentum equation Re (u\_t + u u\_x + w u\_z) = -p\_x + ∇²u + 3. Substituting the split and dropping ũũ\_x leaves Re (ũ\_t + U ũ\_x + w̃ U') = -p̃\_x + ∇²ũ. The term w̃ U' is new: a vertical displacement carries fluid across the base shear. It produces the -U'' phi term later. The prime on U' is d/dz, so w̃ U' = w̃ ∂\_z U with ∂\_z U = 3 − 3z. It comes from the w u\_z part of the advection: the base w is zero and w̃ ũ\_z is second order, so only w̃ ∂\_z U survives.

The full nondimensional z-momentum equation is

```latex
Re\,(w_t + u\,w_x + w\,w_z) = -p_z + \nabla^2 w - 3\cot\beta
```

The last term is gravity normal to the plane. In the base state W = 0, so it is balanced by the hydrostatic base pressure, −P\_z − 3cotβ = 0, which gives P = 3cotβ(1 − z). Substitute u = U + ũ, w = w̃, p = P + p̃:

```latex
Re\,(\tilde w_t + U \tilde w_x + \tilde u\, \tilde w_x + \tilde w\, \tilde w_z) = -P_z - \tilde p_z + \nabla^2 \tilde w - 3\cot\beta
```

The base balance cancels −P\_z − 3cotβ, and ũw̃\_x and w̃w̃\_z are products of perturbations, so they are dropped. There is no base-shear term here, because it would need a base vertical velocity.

The z-momentum equation has no base vertical velocity, so only the perturbation terms survive: Re (w̃\_t + U w̃\_x) = -p̃\_z + ∇²w̃.

## 3. Normal modes

How the perturbation expressions below are arrived at:

1. **Why one wave is enough.** The linearized equations of section 2 have coefficients that depend on z only (through U and P), not on x or t. So any perturbation can be written as a sum of Fourier modes in x, and each mode evolves on its own. It is enough to study one mode, e^{iθ} with θ = k(x − ct).
2. **Separate the variables.** Each perturbation is a z-profile times that wave: ũ = û(z) e^{iθ}, w̃ = ŵ(z) e^{iθ}, p̃ = p̂(z) e^{iθ}. Because θ is linear in x and t, ∂\_x gives ik and ∂\_t gives −ikc times the same field, while ∂\_z acts only on the profile.
3. **Continuity links û and ŵ.** ũ\_x + w̃\_z = 0 becomes ikû + ŵ' = 0. A stream function satisfies it automatically: ũ = ψ\_z and w̃ = −ψ\_x. With ψ = φ(z) e^{iθ},

```latex
\tilde u = \psi_z = \phi'(z)\,e^{i\theta}, \qquad \tilde w = -\psi_x = -ik\,\phi(z)\,e^{i\theta}
```

Check: ũ\_x + w̃\_z = ikφ' e^{iθ} − ikφ' e^{iθ} = 0. So one unknown profile φ(z) replaces û and ŵ.

4. **What the complex c means.** The physical field is the real part. With real k and c = c\_r + ic\_i, e^{iθ} = e^{ik(x − c\_r t)} e^{kc\_i t}: a wave travelling at speed c\_r whose amplitude grows at rate kc\_i.

**Where φ(z) comes from.** φ(z) is not chosen or assumed. It is the unknown of the problem. Substituting the forms below into the linearized equations and eliminating the pressure (sections 3 and 4) gives an ODE for φ, the Orr–Sommerfeld equation, with conditions at the wall and the interface (section 5). Together they form an eigenvalue problem: a nonzero φ exists only for particular values of c at a given k. Each eigenvalue c comes with its own profile φ(z), the eigenfunction. In practice it is computed numerically (Chebyshev collocation in `os_solver.py`). For long waves it can be found by hand: at leading order φ = 3z²/2, with c = 3 (normalized so that η̂ = 1).

Take a single wave with θ = k(x - ct). The perturbations are

```latex
\tilde u = \phi'(z)\,e^{i\theta}, \qquad \tilde w = -ik\,\phi(z)\,e^{i\theta}, \qquad \tilde p = \hat p(z)\,e^{i\theta}
```

The form of w̃ follows from continuity, ũ\_x + w̃\_z = 0. Use the substitutions ∂\_t → -ikc and ∂\_x → ik.

x-momentum:

```latex
ik\,Re\,[(U-c)\phi' - U'\phi] = -ik\,\hat p + \phi''' - k^2\phi'
```

z-momentum:

```latex
Re\,k^2(U-c)\phi = -\hat p' - ik\,(\phi'' - k^2\phi)
```

Both are linear in c, which is why the problem becomes an eigenvalue problem.

### What each term means

Both equations come from the linearized momentum equations in section 2. Each term is a force per unit volume, with inertia scaled by Re.

| Equation | Term | Physical meaning | Where it comes from |
| --- | --- | --- | --- |
| x-momentum | Re ik (U - c) φ' | Inertia: the base flow U advects the wave's streamwise velocity, seen from the wave frame moving at c | Re (ũ\_t + U ũ\_x) |
| x-momentum | -Re ik U' φ | Inertia: vertical displacement carries fluid across the base shear U', which changes its streamwise momentum | Re w̃ U', with w̃ = -ikφ |
| x-momentum | -ik p̂ | Pressure gradient along x, which drives the wave | -p̃\_x |
| x-momentum | φ''' | Viscous diffusion of streamwise momentum across the film | the z-part of ∇²ũ |
| x-momentum | -k² φ' | Streamwise viscous diffusion, ∂²ũ/∂x² | the x-part of ∇²ũ |
| z-momentum | Re k² (U - c) φ | Inertia: the base flow advects the vertical velocity w̃ | Re (w̃\_t + U w̃\_x) |
| z-momentum | -p̂' | Pressure gradient across the film | -p̃\_z |
| z-momentum | -ik φ'' | Viscous diffusion of vertical velocity across the film | the z-part of ∇²w̃ |
| z-momentum | +ik³ φ | Streamwise viscous diffusion of vertical velocity, ∂²w̃/∂x² | the x-part of ∇²w̃ |

Gravity does not appear here. It is balanced in the base state, and surface tension enters only at the interface, through the normal-stress condition.

## 4. Eliminate the pressure

Differentiate (x-momentum) with respect to z. The U'φ' terms cancel, leaving ik Re \[(U-c)φ'' - U''φ\] = -ik p̂' + φ'''' - k²φ''. Multiply the z-momentum equation by ik to express -ik p̂' through φ, then substitute. The result is the Orr–Sommerfeld equation:

**Step 1: differentiate x-momentum.** Start from equation (1):

```latex
ik\,Re\,[(U-c)\phi' - U'\phi] = -ik\,\hat p + \phi''' - k^2\phi'
```

Differentiate with respect to z. The product rule gives ik Re \[U'φ' + (U-c)φ'' - U''φ - U'φ'\] on the left. The U'φ' terms cancel:

```latex
ik\,Re\,[(U-c)\phi'' - U''\phi] = -ik\,\hat p' + \phi'''' - k^2\phi''
```

**Step 2: multiply z-momentum by ik.** Start from equation (2):

```latex
Re\,k^2(U-c)\phi = -\hat p' - ik\,(\phi'' - k^2\phi)
```

Multiply both sides by ik. Since (ik)(-ik) = k^2, this gives:

```latex
ik\,Re\,k^2(U-c)\phi = -ik\,\hat p' + k^2(\phi'' - k^2\phi)
```

Rearranged, this gives -ik p̂' in terms of φ:

```latex
-ik\,\hat p' = ik\,Re\,k^2(U-c)\phi - k^2(\phi'' - k^2\phi)
```

**Step 3: substitute.** Replace -ik p̂' in the differentiated x-momentum equation:

```latex
ik\,Re\,[(U-c)\phi'' - U''\phi] = ik\,Re\,k^2(U-c)\phi - k^2(\phi'' - k^2\phi) + \phi'''' - k^2\phi''
```

**Step 4: collect the φ terms.** The right side has -k^2φ'' - k^2φ'' = -2k^2φ'' and +k^4φ. Move the inertia term ik Re k^2 (U-c)φ to the left, and factor k^2 out of the term in brackets:

```latex
\phi'''' - 2k^2\phi'' + k^4\phi = ik\,Re\,[(U-c)\phi'' - U''\phi] - ik\,Re\,k^2(U-c)\phi
```

```latex
\phi'''' - 2k^2\phi'' + k^4\phi = ik\,Re\,\big[(U-c)(\phi'' - k^2\phi) - U''\phi\big]
```

That is the Orr–Sommerfeld equation. The last line is the form in the solver's docstring.

### What each term in the Orr–Sommerfeld equation means

The equation is a vorticity balance. The perturbation vorticity is ω̃ = ∇²ψ, which is (φ'' - k²φ) e^{iθ}. The left side is viscous diffusion of ω̃. The right side is inertia, with the base flow's vorticity gradient U'' acting on the vertical velocity.

| Term | Side | Physical meaning | Origin |
| --- | --- | --- | --- |
| φ'''' | left | Viscous diffusion of perturbation vorticity across the film | z-part of ∇⁴ψ |
| -2k² φ'' | left | Mixed streamwise and vertical viscous diffusion | cross term of ∇⁴ψ |
| k⁴ φ | left | Streamwise viscous diffusion of vorticity | x-part of ∇⁴ψ |
| ik Re (U - c) φ'' | right | Inertia: the base flow advects the vorticity, seen from the wave frame at c | Re (u·∇ω̃) in the vorticity equation |
| -ik Re (U - c) k² φ | right | Inertia: the same advection, acting on the streamwise-curvature part of vorticity | the k² part of ω̃ = ∇²ψ |
| -ik Re U'' φ | right | Base-shear coupling: the vertical velocity w̃ = -ikφ carries fluid across the base vorticity gradient U'' | Re w̃ ∂\_z ω\_base, with U'' = ∂\_z ω\_base |

The first three terms are the viscous part of the equation. The last three are the inertial part, with ik Re from advection and the base shear.

The right-hand advection terms are the same physics as the inertia terms in section 3, but they are not identical expressions. The vorticity form combines the x- and z-momentum equations after the pressure is eliminated. The last term is the same base-shear coupling as the -Re ik U' φ term in the x-momentum equation, expressed through the base vorticity gradient U''.

```latex
\phi'''' - 2k^2\phi'' + k^4\phi = ik\,Re\,\big[(U-c)(\phi'' - k^2\phi) - U''\phi\big]
```

Two terms come straight from the linearization. The (U - c) factor is advection of the wave by the base flow. The -U''φ term is the base-shear coupling from step 2. Without it the equation would describe a purely advected wave.

The role of base-shear coupling: the base flow U varies with height, so a vertical wave velocity w̃ carries fluid across the shear. That changes the wave's streamwise momentum, and it appears as the -U''φ term. Without it the equation would describe a purely advected wave with no growth. This coupling is where the instability's energy comes from.

## 5. Interface conditions

The interface sits at z = 1 + η, with η = η̂ e^{iθ}. Each boundary condition holds at the moving surface, so it is transferred to z = 1 by a Taylor expansion: \[F + f̃\](1 + η) ≈ F(1) + F'(1) η + f̃(1), where F is the base value and f̃ the perturbation (as everywhere, the prime on F is d/dz). The full Taylor series also has ½F''(1)η² and f̃\_z(1)η, but both are second order in the wave amplitude and are dropped. The base gradients F'(1) η couple the surface displacement into the stress conditions.

The kinematic condition gives (c - U\_s) η̂ = φ(1), where U\_s = U(1) = 3/2 is the base velocity at the surface, so c − U\_s is the wave speed relative to the surface fluid. The tangential condition picks up the U''η̂ term from the base shear. The normal condition picks up gravity and surface tension through P'(1) η̂ and h\_xx/Ca. These are the three conditions used in the solver.

**Step-by-step derivation of the three surface conditions**

**Step 1: expand at the surface.** Each condition holds at z = 1 + η. For a quantity F with base value F(1) and base gradient F'(1), keep first order only: \[F + f̃\](1 + η) ≈ F(1) + F'(1) η + f̃(1).

**Step 2: kinematic condition.** The surface moves with the fluid, so η\_t + u η\_x = w at the surface. Substitute η = η̂ e^{iθ} and w̃ = -ik φ. To first order u at the surface is U\_s = U(1) = 3/2, since U'(1) = 0 and any η correction multiplies η\_x:

```latex
-ik\,c\,\hat\eta + ik\,U_s\,\hat\eta = -ik\,\phi(1)
```

Divide by -ik:

```latex
(c - U_s)\,\hat\eta = \phi(1)
```

**Step 3: tangential stress.** The condition is (1 - h\_x^2)(u\_z + w\_x) + 2 h\_x (w\_z - u\_x) = 0. The base flow has w\_z - u\_x = 0, and h\_x is first order, so the second term is second order and drops. Also h\_x^2 is second order. For the first term, u\_z + w\_x = U'(1 + η) + φ'' + k^2 φ at the surface, where w\_x = ik(-ikφ) = k^2φ. Expand U' at z = 1 and use U'(1) = 0 and U'' = -3:

```latex
\phi''(1) + k^2\phi(1) - 3\,\hat\eta = 0
```

**Step 4: normal stress.** With gas pressure zero, the liquid normal stress balances surface tension: -p + 2 w\_z = h\_xx / Ca. Expand the pressure at the surface. The base pressure is P = 3 cot β (1 - z), so P(1) = 0 and P'(1) = -3 cot β:

```latex
p(1+\eta) = -3\cot\beta\,\hat\eta + \hat p(1)
```

The other terms are 2 w\_z = -2ikφ'(1) and h\_xx = -k^2 η̂. Substituting these:

```latex
3\cot\beta\,\hat\eta - \hat p(1) - 2ik\,\phi'(1) = -\frac{k^2}{Ca}\,\hat\eta
```

Solve for p̂(1):

```latex
\hat p(1) = \left(3\cot\beta + \frac{k^2}{Ca}\right)\hat\eta - 2ik\,\phi'(1)
```

**Step 5: eliminate p̂(1) with the x-momentum equation.** Take equation (1) at z = 1, where U = U\_s and U' = 0:

```latex
-ik\,\hat p(1) = ik\,Re\,(U_s - c)\,\phi'(1) - \phi'''(1) + k^2\,\phi'(1)
```

Solve for p̂(1):

```latex
\hat p(1) = -Re\,(U_s - c)\,\phi'(1) + \frac{\phi'''(1) - k^2\,\phi'(1)}{ik}
```

Set this equal to the result of Step 4.

**Step 6: multiply by ik and collect terms.** Multiplying by ik gives:

```latex
-ik\,Re\,(U_s - c)\,\phi'(1) + \phi'''(1) - k^2\phi'(1) = ik\left(3\cot\beta + \frac{k^2}{Ca}\right)\hat\eta + 2k^2\phi'(1)
```

Move everything to the left. The -k^2φ'(1) and -2k^2φ'(1) combine to -3k^2φ'(1):

```latex
\phi'''(1) - 3k^2\,\phi'(1) - ik\,Re\,(U_s - c)\,\phi'(1) - ik\left(3\cot\beta + \frac{k^2}{Ca}\right)\hat\eta = 0
```

This is the normal condition in the solver, with η̂ = 1 in the code.

Why η̂ = 1: this is a normalization. The problem is linear and homogeneous, so if (φ, η̂) solves it, so does (αφ, αη̂) for any constant α. Setting η̂ = 1 fixes one amplitude, and the closure terms are then per unit η. In the code, the eigenvector is divided by its last component, which is η̂.

**Summary.** The three conditions are the kinematic condition (c - U\_s) η̂ = φ(1), the tangential condition φ''(1) + k^2φ(1) - 3η̂ = 0, and the normal condition above. The -3η̂ in the tangential condition is the base shear U'' acting on the surface displacement.

## 6. Summary

| Step | Operation | Result |
| --- | --- | --- |
| Split | u = U + ũ, p = P + p̃ | Base state cancels exactly |
| Linearize | drop ũũ\_x and similar products | Advection by U plus base-shear coupling w̃U' |
| Normal modes | e^{ik(x-ct)}, w̃ = -ik phi | Two equations, linear in c |
| Eliminate pressure | differentiate x-momentum, combine with z-momentum | Fourth-order ODE in z |

The interface linearization is section 5. Section 7 turns these equations into the matrix eigenproblem A x = c B x that operators() builds.

## 7. The discretized eigenproblem A x = c B x

The bulk equation and the five conditions are all linear in c, so after discretizing in z they collect into one generalized eigenvalue problem. This is `operators()` in os\_solver.py.

The equations being discretized, from sections 4 and 5 (U\_s = 3/2, U'' = −3):

Bulk, 0 < z < 1 (the Orr–Sommerfeld equation):

```latex
\phi'''' - 2k^2\phi'' + k^4\phi = ik\,Re\,\big[(U-c)(\phi'' - k^2\phi) - U''\phi\big]
```

Wall, z = 0 (no slip, no penetration):

```latex
\phi(0) = 0, \qquad \phi'(0) = 0
```

Surface, z = 1, tangential stress:

```latex
\phi''(1) + k^2\phi(1) + U''\,\hat\eta = 0
```

Surface, z = 1, normal stress:

```latex
\phi'''(1) - 3k^2\,\phi'(1) - ik\,Re\,(U_s - c)\,\phi'(1) - ik\left(3\cot\beta + \frac{k^2}{Ca}\right)\hat\eta = 0
```

Surface, z = 1, kinematic:

```latex
(c - U_s)\,\hat\eta = \phi(1)
```

c appears only to the first power in each one. Separating the c terms is what the steps below do.

**Step 1: grid and unknowns.** φ is represented by its values at N + 1 Chebyshev points z\_j, with z\_0 = 1 (surface) and z\_N = 0 (wall). D, D2, D3 are the matrices that differentiate those values once, twice and three times. The unknown vector also holds the surface amplitude, so it has N + 2 entries:

```latex
x = \big(\phi(z_0), \dots, \phi(z_N),\ \hat\eta\big), \qquad L = D_2 - k^2 I \ \ (\text{the discrete } d^2/dz^2 - k^2)
```

**Step 2: bulk rows.** The bulk equation must hold at every interior grid point, and each point gives one row of A and one row of B. Here is how, in five small steps.

*2a. Derivatives become matrix products.* The unknowns are the values φ\_j = φ(z\_j). φ is represented by the polynomial through these values, so its derivative at any grid point is a weighted sum of all the φ\_j. The weights form a matrix D, with (Dφ)\_j = φ'(z\_j). In the same way D2 = D·D gives φ'' and D3 gives φ'''. So "take a derivative" becomes "multiply the vector of φ values by a matrix".

*2b. Name the combination φ'' − k²φ.* It appears three times in the equation, so write it as Lφ with L = D2 − k²I. Here I is the identity matrix, so k²Iφ is just k²φ\_j at each point. Applying L twice gives the fourth-order terms:

```latex
L(L\phi) = \left(\frac{d^2}{dz^2} - k^2\right)(\phi'' - k^2\phi) = \phi'''' - 2k^2\phi'' + k^4\phi
```

So the whole left side of the Orr–Sommerfeld equation is L²φ.

*2c. Multiplying by U(z).* U changes with z, so at point j the term Uφ'' means U(z\_j) times (φ'')\_j. As a matrix this is diag(U), a diagonal matrix with U(z\_j) on the diagonal. U'' = −3 is a constant, so U''φ is −3Iφ.

An example with 3 grid points. The second derivatives at the points form the vector D2φ = (φ''₀, φ''₁, φ''₂). The term Uφ'' at each point is each entry times its own U value, with U\_j = U(z\_j): (U₀φ''₀, U₁φ''₁, U₂φ''₂). Multiplying the vector by a diagonal matrix does exactly that:

```latex
\begin{pmatrix} U_0 & 0 & 0 \\ 0 & U_1 & 0 \\ 0 & 0 & U_2 \end{pmatrix}
\begin{pmatrix} \phi''_0 \\ \phi''_1 \\ \phi''_2 \end{pmatrix}
=
\begin{pmatrix} U_0\,\phi''_0 \\ U_1\,\phi''_1 \\ U_2\,\phi''_2 \end{pmatrix}
```

Row j picks out U\_j times φ''\_j, because every off-diagonal entry is zero. So Uφ'' becomes diag(U) times the vector D2φ, not diag(U) alone. It is written as a matrix product so that the whole equation can be collected into A and B.

*2d. The equation in matrix form.* Using 2a–2c, the Orr–Sommerfeld equation at all grid points at once is

```latex
L^2\phi = ik\,Re\,\big[\,\mathrm{diag}(U)\,L\phi - c\,L\phi - U''\phi\,\big]
```

*2e. Separate the c term.* Move every term without c to the left and leave the one c term on the right:

```latex
\Big[L^2 - ik\,Re\,\big(\mathrm{diag}(U)\,L - U'' I\big)\Big]\phi \;=\; c\,\Big[-ik\,Re\,L\Big]\phi
```

This has the form (matrix) φ = c (matrix) φ. The left bracket is the bulk block of A, the right bracket the bulk block of B:

```latex
A_{bulk} = L^2 - ik\,Re\,\big(\mathrm{diag}(U)\,L - U'' I\big), \qquad B_{bulk} = -ik\,Re\,L
```

These are the two lines that fill A and B in operators(). The η̂ column is zero in these rows, because η̂ does not appear in the bulk equation.

**Step 3: replace four bulk rows with the boundary conditions.** A fourth-order ODE needs four conditions, so the bulk equation is dropped at the two points next to each boundary and the conditions take those rows:

| Row | Condition | A row | B row |
| --- | --- | --- | --- |
| N (z = 0) | wall: φ(0) = 0 | picks out φ(z\_N) | 0 |
| N − 1 (z = 0) | wall: φ'(0) = 0 | D at z\_N | 0 |
| 0 (z = 1) | tangential: φ''(1) + k²φ(1) + U''η̂ = 0 | D2 + k² at z\_0; U'' in the η̂ column | 0 |
| 1 (z = 1) | normal (section 5) | D3 − 3k²D − ik Re U\_s D at z\_0; −ik(3cotβ + k²/Ca) in the η̂ column | −ik Re D at z\_0 |

In the normal condition the only c term is +ik Re c φ'(1), from −ik Re(U\_s − c)φ'(1). Moving it to the right gives the B row.

**Step 4: the extra row for η̂.** η̂ is an extra unknown, so one more equation is needed: the kinematic condition, written with c on the right:

```latex
\phi(1) + U_s\,\hat\eta = c\,\hat\eta
```

This is row N + 1: a 1 in the φ(z\_0) column and U\_s in the η̂ column of A, and a 1 in the η̂ column of B. With these rows A x = c B x holds the bulk equation and all five conditions.

**Step 5: scale the rows.** The bulk rows are huge (L² grows like N⁸) and the condition rows are small. Each row of A and B is divided by its largest entry. That does not change the eigenvalues, but it cuts the round-off of the eigensolver by orders of magnitude.

**Step 6: solve and keep the physical modes.** A generalized eigensolver (QZ, `scipy.linalg.eig(A, B)`) returns N + 2 values of c. B is singular (the condition rows are zero in B), so some are infinite, and others are spurious artifacts of the grid. The solver keeps only finite values with |c| < 50 that reappear at a finer grid (N = 48 against 64) to a relative tolerance of 10⁻⁵. The least stable mode is the one with the largest Im c.

**Step 7: polish.** That c is refined by shooting: integrate the ODE from the wall for two independent starts and find the c at which the surface conditions can be met (`surface_det`). This gives c to about 10⁻¹⁰.

The eigenvector x gives φ(z\_j) and η̂. Dividing x by η̂ applies the normalization η̂ = 1 used in section 5.

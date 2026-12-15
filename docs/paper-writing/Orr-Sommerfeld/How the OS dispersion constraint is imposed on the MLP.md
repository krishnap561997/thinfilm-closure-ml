# How the OS dispersion constraint is imposed on the MLP

Nov 19, 2026 · @Krishnaprasad

The MLP is trained with a penalty that makes the linearized ROM reproduce the Orr–Sommerfeld spatial wavenumbers over the forced band. This doc follows the code in `ml/structured_closure` (model.py, losses.py, os\_dispersion.py, train.py).

## 1. The MLP closure and how it enters the ROM

The closure is a source term S that the ROM subtracts from the right-hand side of Lavalle's momentum equation:

```latex
\partial_t q + \partial_x\!\left(\frac{q^2}{h} + \frac{2\Lambda^2 h^5}{225} + \frac{3\cot\beta}{2Re}\,h^2\right) = \frac{1}{Re}\left(3h - \frac{3q}{h^2}\right) + \frac{h\,h_{xxx}}{We} + \frac{2}{Re}\,q_{xx} - S
```

The training target for S comes from DNS: S = δM\_x + δT\_w, the corrections to the momentum flux and the wall shear (`data.py`).

In `FlatExactMLP` (model.py), S is built from a network N in two evaluations:

```latex
S = N(h, q, h_x, q_x, h_{xx}, Re, Ca, \beta) - N(h, h^3, 0, 0, 0, Re, Ca, \beta)
```

The second term is N on a flat film of the same thickness. So S = 0 on every flat Nusselt film (q = h³, no gradients), for any weights. The base state is never changed by the closure.

Other details that matter later:

- N has 8 inputs, standardized, tanh hidden layers (default width 64, depth 2), and a linear output. The output layer starts at zero, so training starts from Lavalle exactly.
- The gradient inputs h\_x, q\_x, h\_xx are Gaussian-filtered with width σ, written D\_G(σ). The default is σ = 0.5.
- The ROM flux stays Lavalle's. All of the correction is in S.

**Why h\_xx is an input.** There are two reasons.

- **Physics.** Second-order consistent models carry h\_xx terms. Richard et al. (2019), Eq. (105), write the diffusive term as α∂\_x(h∂\_xU) + 2(1 − α)∂\_x(U∂\_xh), and the second part contains U h\_xx. The DNS correction S can hold such a term, and without h\_xx the MLP cannot represent it.
- **Linear response.** h\_xx gives the slope d, the closure's only k³ term in F (−d k³, section 3). Without it, only three coefficients (a, b, c) fit the band, as in the B.8 abc fit rather than abcd.

I have not tested how much h\_xx contributes in the trained MLP.

## 2. Linearizing the closure at h = q = 1

The constraint only sees the closure through four numbers: the slopes of S at the flat film.

**Step 1: perturb.** Write h = 1 + η and q = 1 + ξ, as in the Lavalle doc. The gradients h\_x, q\_x, h\_xx are then first order in the perturbation. At the base state S = 0.

**Step 2: expand to first order.** Keep one term per input:

```latex
S \approx S_h\,\eta + a\,\xi + b\,\eta_x + c\,\xi_x + d\,\eta_{xx}
```

```latex
a = \frac{\partial S}{\partial q},\quad b = \frac{\partial S}{\partial h_x},\quad c = \frac{\partial S}{\partial q_x},\quad d = \frac{\partial S}{\partial h_{xx}}\qquad \text{at } h = q = 1,\ \text{zero gradients}
```

The gradients here are the filtered ones, D\_G(σ).

Where this comes from: it is a first-order Taylor expansion of S in its five state inputs, with Re, Ca and β held fixed.

1. **Base point.** The flat film is P₀ = (h, q, h\_x, q\_x, h\_xx) = (1, 1, 0, 0, 0), and S(P₀) = 0.
2. **Perturbed inputs.** With h = 1 + η and q = 1 + ξ, the inputs become (1 + η, 1 + ξ, η\_x, ξ\_x, η\_xx). The filter is linear, so the gradients are the filtered gradients of η and ξ. The shift from P₀ is δ = (η, ξ, η\_x, ξ\_x, η\_xx), and every entry is first order in the amplitude.
3. **Taylor.** Expand about P₀:

```latex
S(P_0 + \delta) = S(P_0) + \sum_i \left.\frac{\partial S}{\partial x_i}\right|_{P_0}\delta_i + O(|\delta|^2)
```

4. **Drop terms.** The first term is zero. Products such as ηξ or η\_x² are second order and are dropped. One linear term per input remains, which is the expansion above.
5. **Name the slopes.** a = S\_q, b = S\_hx, c = S\_qx, d = S\_hxx, all at P₀. They are constants for a given (Re, Ca, β).
6. **In terms of N.** The subtracted term N(h, h³, 0, 0, 0) depends on h only, so a, b, c, d are N's own slopes at P₀. For h it gives S\_h = N\_h − (N\_h + 3N\_q) = −3a, the same result as Step 3 below.

**Step 3: the h-slope is fixed by a.** S vanishes on every flat film, S(h, h³, 0, 0, 0) = 0 for all h. Differentiate along that line and set h = 1:

```latex
S_h + 3h^2 S_q = 0 \quad\Rightarrow\quad S_h = -3a
```

So the closure has four free linear coefficients, not five.

**Step 4: normal modes.** Take η = η̂ e^{i(kx − ωt)}. The mass equation is unchanged by the closure, so −iωη̂ + ikξ̂ = 0, which gives ξ̂ = (ω/k)η̂. This is the Lavalle doc's ξ̂ = cη̂, with the wave speed c = ω/k. A Gaussian filter acting on e^{ikx} multiplies it by

```latex
G_f(k) = e^{-k^2\sigma^2/2}
```

so each filtered derivative ∂\_x becomes ik G\_f(k).

**Step 5: substitute.** Using steps 3 and 4:

```latex
\frac{\hat S}{\hat\eta} = a\left(\frac{\omega}{k} - 3\right) + G_f(k)\left(ik\,b + ik\,c\,\frac{\omega}{k} - k^2 d\right)
```

How this comes about, starting from Step 2 with S\_h = −3a:

```latex
S \approx -3a\,\eta + a\,\xi + b\,\eta_x + c\,\xi_x + d\,\eta_{xx}
```

1. **Normal modes.** η = η̂ e^{iθ}, ξ = ξ̂ e^{iθ}, θ = kx − ωt.
2. **Mass equation.** ∂\_t η + ∂\_x ξ = 0 gives −iω η̂ + ik ξ̂ = 0, so ξ̂ = (ω/k) η̂.
3. **Filtered derivatives.** The filtered ∂\_x of e^{ikx} is ik G\_f e^{ikx}, and the filtered ∂\_xx is (ik)² G\_f = −k² G\_f.
4. **Term by term.**

| Term in S | After substitution |
| --- | --- |
| −3a η | −3a η̂ |
| a ξ | a (ω/k) η̂ |
| b η\_x | ik G\_f b η̂ |
| c ξ\_x | ik G\_f c ξ̂ = ik G\_f c (ω/k) η̂ |
| d η\_xx | −k² G\_f d η̂ |

5. **Add and divide by η̂.** This gives the Step 5 result above.

What the terms mean:

- **a(ω/k − 3)** is the unfiltered part. ξ − 3η is the linearized q − h³, how far the flow rate is from the local Nusselt value, so a acts like a correction to wall friction. It vanishes for waves at the kinematic speed ω/k = 3.
- **ik b** comes from h\_x and is 90° out of phase with η, like a pressure-gradient term.
- **ik c ω/k** comes from q\_x and is also out of phase.
- **−k² d** comes from h\_xx and is in phase with η.

G\_f multiplies only the three gradient terms, because only those inputs are filtered.

**In the code.** `FlatExactMLP.linear()` evaluates S at h = q = 1 with zero gradients and calls `torch.autograd.grad` for (a, b, c, d). It uses `create_graph=True`, so these four numbers stay differentiable with respect to the network weights. That is what lets the penalty in section 6 train the network.

## 3. The augmented dispersion relation F(k, ω)

The closure adds terms to Lavalle's dispersion relation. Training asks that the sum vanish at the OS roots.

A note on symbols: the code calls the closure's q\_x-slope `c`, the same letter as the wave speed. Below, the wave speed is always written ω/k, and c means the closure coefficient.

**Step 1: Lavalle part.** Start from the quadratic in the Lavalle doc, section 4. Put the wave speed as ω/k and multiply through by k:

```latex
F_{Lav}(k,\omega) = \frac{i}{We}k^4 + \left(\frac{2\omega}{Re} + iG\right)k^2 + \left(2i\omega - \frac{9}{Re}\right)k + \frac{3\omega}{Re} - i\omega^2, \qquad G = -\frac{3}{5} + \frac{3\cot\beta}{Re}
```

Each term maps directly: for example −ik(ω/k)² · k = −iω², and (3/Re)(ω/k) · k = 3ω/Re.

**Step 2: closure part.** The ROM has −S on the right-hand side. The Lavalle quadratic was written as left minus right, so S moves over with a plus sign. Multiply Step 5 of section 2 by k:

```latex
F_{clo}(k,\omega) = a(\omega - 3k) + G_f(k)\left(i\,b\,k^2 + i\,c\,\omega k - d\,k^3\right)
```

**Step 3: the relation.** The linearized ROM with the closure has a nontrivial solution only when

```latex
F(k,\omega) = F_{Lav}(k,\omega) + F_{clo}(k,\omega) = 0
```

This is `disp_F` in losses.py. The DNS is forced at fixed frequency, so the problem is spatial: real ω and complex k, with spatial growth −k\_i. With σ = 0 (G\_f = 1), F is a quartic in k. It is then the augmented quartic of the B.8 fit in `linear_targets.py`.

## 4. The Orr–Sommerfeld targets

The targets are OS spatial roots, computed once before training by `os_dispersion.py`. No OS problem is solved during training.

For each case:

1. Read ω\_c and ω\_max from the OS case table (columns `os_omega_c` and `os_omega_max`). Both come from \`case\_table.py\`. ω\_c = k\_c c\_r(k\_c), where k\_c is the temporal cut-off wavenumber (growth changes sign above k\_max). At that neutral point k and c are both real, so ω\_c is also where the spatial growth goes to zero. ω\_max is the frequency of maximum spatial growth −k\_i, found by a bounded search.
2. Take 20 equally spaced frequencies over the forced band:

```latex
\omega_j \in \left[\,0.05\,\omega_c,\ \min(2\,\omega_{max},\ 0.95\,\omega_c)\,\right], \qquad j = 1,\dots,20
```

3. Solve the spatial OS problem at each ω\_j with `spatial_curve`, giving complex k\_j = k\_r,j + i k\_i,j.
4. Store D\_OS = 1.2Re − cotβ, the long-wave coefficient c₁/i from the OS doc.

By default the script covers every case that has a cache-v2 file. With `--all` it covers all 85 cases of the OS table, including cases with no DNS. The output is `os_dispersion.json` under `$THINFILM_STORE`. The script also stores `lav_err_ki`, Lavalle's growth error on the band, as a diagnostic; it is not used in the loss.

## 5. The residual

Each case gives 40 band residuals and one long-wave residual. All of them are zero when the closure reproduces OS.

**Step 1: what "match" means.** If the closure reproduced OS, every OS root would satisfy the model's relation, F(k\_j, ω\_j) = 0. The value of F itself is a poor measure: its size changes from case to case, and it is not a wavenumber.

**Step 2: one Newton step.** Let the model's root near k\_j be k\_j + δk. Expanding F(k\_j + δk, ω\_j) = 0 to first order:

```latex
F(k_j) + F'(k_j)\,\delta k \approx 0 \quad\Rightarrow\quad \delta k_j = -\frac{F(k_j,\omega_j)}{F'(k_j,\omega_j)}
```

δk\_j is the wavenumber error the model makes at ω\_j, to first order. F′ is a central difference with step 10⁻⁵|k\_j|. The step is accurate only while the model root is close to the OS root.

**How F′ is computed** (losses.py, lines 34–37):

```latex
\varepsilon = 10^{-5}|k_j|, \qquad F'(k_j) \approx \frac{F(k_j+\varepsilon,\omega_j) - F(k_j-\varepsilon,\omega_j)}{2\varepsilon}
```

The step ε is real while k\_j is complex. F is analytic in k (a polynomial times the Gaussian G\_f), so its derivative is the same in every direction and a real step is enough. ε scales with |k\_j|, so the step is relative in every case. The truncation error is O(ε²), about 10⁻¹⁰ relative. All three evaluations of F use the current (a, b, c, d), so F′ is differentiable with respect to the weights too.

**Step 3: scale.** The real and imaginary parts are scaled separately:

```latex
r^{(r)}_j = \frac{\mathrm{Re}\,\delta k_j}{k_{r,j}}, \qquad r^{(i)}_j = \frac{\mathrm{Im}\,\delta k_j}{\max_j |k_{i,j}|}
```

The first is the relative error in wavenumber, which sets the phase speed. The second is the growth error relative to the peak OS growth on the band.

**Step 4: the long-wave residual.** Expand F in small k at fixed real k, as in section 5 of the Lavalle doc, with wave speed s = s₀ + s₁k + … and ω = ks. G\_f = 1 + O(k²), so the filter drops out at these orders.

- Order k⁰: (3/Re + a)(s₀ − 3) = 0, so s₀ = 3.
- Order k¹: (3/Re + a)s₁ + i(G + 2s₀ − s₀² + b + c s₀) = 0.

With s₀ = 3 and 3 − G = 3.6 − 3cotβ/Re, this gives s₁ = iD\_aug:

```latex
D_{aug} = \frac{3.6 - 3\cot\beta/Re - b - 3c}{3/Re + a}, \qquad r_D = \frac{D_{aug} - D_{OS}}{D_{OS}}
```

With a = b = c = 0 this is 1.2Re − cotβ = D\_OS, so r\_D = 0 at initialization. r\_D keeps the closure from moving Benney's growth term and the instability threshold.

This is `dispersion_residual` in losses.py.

## 6. The training loss and where the penalty is applied

The OS condition is a soft penalty added to the data loss, with weight λ\_lin (default 1; each run's value is in its `config.json`).

```latex
\mathcal{L} = \underbrace{\sum_{\text{cases}} \frac{\overline{(S_{pred} - S)^2}}{\mathrm{rms}(S)^2}}_{\text{DNS data}} \;+\; \lambda_{lin}\,\underbrace{\frac{1}{N_c}\sum_{\text{cases}}\left[\frac{1}{40}\sum_{j}\left(r_j^{(r)2} + r_j^{(i)2}\right) + r_D^2\right]}_{\text{OS dispersion}}
```

- **Data term.** Each training case has equal weight, normalized by its own rms(S).
- **Dispersion term.** `lin_loss` averages the 40 squared band residuals per case, adds r\_D², and averages over cases.
- **Which cases.** With `--lin_cases os` (the default), the penalty covers every case in `os_dispersion.json` with no OS error, except those with the same (Re, Ca, β) as a held-out evaluation case. So it also constrains parameter points with no DNS, without leaking the held-out cases. With `--lin_cases train` it covers only the training cases.
- **When.** The dispersion term is evaluated on every minibatch, over all its cases at once. It needs only one network evaluation per case, at h = q = 1, so it is cheap.
- **How the gradient flows.** Weights → N → (a, b, c, d) through autograd with `create_graph=True` → F and F′ → δk\_j and D\_aug → the loss. Backpropagation gives the weight update that moves the model's roots toward the OS roots.

train.py has two more optional terms, λ\_F (flux anchor) and λ\_P (wave power). They are not part of the OS condition. λ\_F does nothing for this MLP, whose flux part is zero.

## 7. What the constraint does and does not control

The penalty fixes four numbers per parameter point and nothing else.

- **Four numbers, 41 conditions.** At one (Re, Ca, β) the closure enters F only through (a, b, c, d). The penalty asks for 40 band residuals and r\_D to vanish. In general no choice of four numbers does that, so the result is a least-squares compromise over the band. At best the MLP reproduces the best (a, b, c, d) fit for that case, the same kind of fit as B.8 but with the filter factor G\_f included.
- **Soft, not exact.** How close the model gets depends on λ\_lin against the data term. The two can pull in different directions when the DNS correction is not consistent with OS in the linear region.
- **Linear only.** Only the slopes of S at h = q = 1 enter. The response to finite-amplitude waves, harmonics and saturation is set by the DNS data alone.
- **Smooth across parameters.** (a, b, c, d) are outputs of one network in (Re, Ca, β). The penalty at cases with no DNS shapes how they vary between the DNS cases.
- **First-order residual.** δk = −F/F′ is exact only as the model's roots approach the OS roots. Early in training, when the error is large, it is only a guide.
- **Why F and not (a, b, c, d).** The constraint is on the dispersion relation itself, not on target values of (a, b, c, d). In the other closure variant, `StructuredV1`, the flux part is differentiated by the unfiltered finite-volume scheme while the relaxation part sees D\_G(σ). The two parts then carry different factors at finite k, and matching F accounts for that automatically. In `FlatExactMLP` all four slopes see the filter, so G\_f multiplies b, c, d together.

# Speeding up the learned ROM: `fast_mlp` (14 Dec 2026)

How the learned closure in the C++ ROM (`rom/lavalle-cpp`) was made about 6.5× faster: what was slow, what the new
code does line by line, what did not work on the way, how the result was checked, and how to use it. Context: the
learned ROM was about 10× the cost of Lavalle (argument v3, limitation 6), and the paper decision on 14 Dec was to
attempt a speed-up rather than only report the cost.

**Status (14 Dec, late): installed and the default.** Verified on a short broadband run, the uniform film, the full
oracle run and the full broadband set for seed 0 (job 55776174: case mean 0.115, identical to double precision; per case
within 0.001). `thinfilm_fast` is now installed as `rom/lavalle-cpp/thinfilm` (backup of the old binary:
`thinfilm.pre_fastmlp_20261214`), and `export_mlp.py` writes `fast_mlp = 1` into every flat-MLP config, so all new
broadband, periodic and ROM-test runs use it. Production cost: 0.76–0.83 h per broadband case on 4 cores, against
3.76–4.26 h in double precision and 0.36–0.39 h for Lavalle.

**Contents**
1. The short version
2. Where the time went
3. The idea
4. The code
5. Three things that did not work first
6. Keeping the old results and the flat film exact
7. Accuracy and speed
8. How to use it
9. What is left

---

## 1. The short version

| | Before | After |
|---|---|---|
| Network evaluation | one cell at a time, double precision, libm `tanh` | 16 cells at a time, single precision, vectorised rational `tanh` |
| Short test (Re120 β45 broadband, 2 time units, 2 threads) | 24.0 s | 3.7–3.9 s (**6.5×**) |
| Cost against Lavalle on that test (Lavalle 1.33 s) | about 18× | **2.9×** |
| Difference from the double-precision run | — | h: 3.4e-8 after 2 time units; oracle: 2.4e-5 relative after 100 time units |
| Uniform film | exactly flat | still exactly flat (max \|h − 1\| = 0 at t = 100) |
| Default path (key absent) | — | bit-identical to the installed binary |

It is switched on per run with one line in the closure file: `fast_mlp = 1`.

## 2. Where the time went

The learned ROM is the Lavalle model plus a source term S from a small network (2 × 64 tanh; 8 inputs h, q, h_x,
q_x, h_xx, Re, Ca, β). The time stepper is RK4, so S is evaluated at **4 stages × 4000 cells** every step.

`perf record` on a short single-thread run of the installed binary (Re120 β45, closure seed 0, `_sg2`):

```
37.76%  thinfilm  thinfilm   [.] MLP::eval(...)
17.75%  thinfilm  libm.so.6  [.] tanhf32x
 6.43%  thinfilm  libm.so.6  [.] 0x00000000000720e3      <- more of libm tanh
 ...                                                       (libm entries add up to ~45 %)
```

More than 80 % of the run time was the network: about 38 % in the matrix–vector loops of `MLP::eval` and about 45 %
in the C library's `tanh`. The production numbers agree: 3.46e-2 s/step for the learned ROM against 3.44e-3 s/step
for Lavalle (4 threads, 400 000 steps). That is about 8 µs of CPU per cell per network call.

The old evaluator (`src/ml/ml_closure.cpp`, unchanged and still the default) does one cell per call:

```cpp
double MLP::eval(const std::vector<const double*>& cols, int i, const Parameters& p) const {
    thread_local std::vector<double> a, o;
    ...                                              // normalise the 8 inputs of cell i into a
    for (std::size_t k = 0; k < layers_.size(); ++k) {
        const Layer& l = layers_[k];
        o.resize(l.rows);
        const bool hidden = k + 1 < layers_.size();
        for (int r = 0; r < l.rows; ++r) {
            const double* w = &l.W[std::size_t(r) * l.cols];
            double s = l.b[r];
            for (int c = 0; c < l.cols; ++c) s += w[c] * a[c];   // dot product over 8 or 64 inputs
            o[r] = hidden ? std::tanh(s) : s;                    // one libm call per neuron: 128 per cell
        }
        std::swap(a, o);
    }
    return a[0] * ys_ + ym_;
}
```

Three things make it slow:

1. **Dot products are short and serial.** Each neuron sums 8 or 64 terms into one accumulator. The compiler can
   vectorise a reduction only partly, and the loop-carried dependence on `s` limits throughput.
2. **`std::tanh` is a scalar library call:** 128 per cell, about 20 ns each, and never vectorised.
3. **Double precision** halves how many numbers fit in a vector register.

## 3. The idea

**Evaluate many cells at once, and vectorise across cells, not across inputs.** Each cell runs the same network on
different inputs. If the layer computation is written as

```
for each neuron r:
    acc[cells 0..15] = b[r]
    for each input c:
        acc[cells 0..15] += W[r][c] * a[c][cells 0..15]
    o[r][cells 0..15] = tanh(acc[cells 0..15])
```

then the innermost operation is "multiply a vector of 16 cell values by one scalar weight and add". That maps directly
onto AVX2 fused multiply-add instructions: 8 floats per instruction, so 2 instructions per weight for 16 cells. No
reductions, no dependence between lanes.

Three further choices:

- **Single precision.** Training feeds the network float32 data (`train.py`; only some loss sums are accumulated in
  double). Float32 inference is therefore at the precision the fit was made at, and the checks in §7 confirm the
  difference is negligible. It doubles the lanes per register (8 floats against 4 doubles in a 256-bit AVX2 register).
- **A `tanh` built from multiply, add, compare and one divide,** so it vectorises like the rest instead of calling libm.
- **Inputs and outputs stay in double.** Normalisation `(v − mean)/std` is done in double before the cast to float,
  and the output is rescaled in double. Only the network's internal arithmetic is float.

## 4. The code

All changes are tagged `FASTMLP` in the source. Four files:

| File | Change |
|---|---|
| `include/ml/ml_closure.hpp` | `MLP::eval_block`, `BLK = 16`, `MAXW = 256`, float weight copies, cached layer pointers |
| `src/ml/ml_closure.cpp` | the fast evaluator: vector types, `vtanh`, `mlp_block`, AVX2 dispatch, `eval_block` |
| `include/closures/structured_closure.hpp` | `bool fast_ = false` in `FlatMLPClosure` |
| `src/closures/structured_closure.cpp` | the `fast_mlp` key; flat-film table and both cell loops through `eval_block` |

### 4.1 The interface (`ml_closure.hpp`)

```cpp
class MLP {
public:
    ...
    double eval(const std::vector<const double*>& cols, int i, const Parameters& p) const;   // unchanged
    // FASTMLP: cells i0 .. i0+n-1 (n <= BLK) at once, single precision.
    static constexpr int BLK = 16, MAXW = 256;
    void eval_block(const std::vector<const double*>& cols, int i0, int n, double* out, const Parameters& p) const;
    bool fast_ok() const { return fast_ok_; }                          // false if a layer is wider than MAXW
    MLP(const MLP&) = delete; MLP& operator=(const MLP&) = delete;     // fw_, fb_ point into layers_
private:
    struct Layer { int rows, cols; std::vector<double> W, b; std::vector<float> Wf, bf; };
    std::vector<Layer> layers_;
    std::vector<int> fr_, fc_; std::vector<const float*> fw_, fb_; bool fast_ok_ = true;   // FASTMLP
};
```

- `BLK = 16` cells per block: two AVX2 registers of 8 floats. Large enough to hide latency, small enough that a whole
  layer's activations (64 neurons × 16 cells × 4 bytes = 4 KB) stay in L1 cache.
- `MAXW = 256` caps the layer width so the activation buffers can live on the stack. The widest model in the project
  is the 3 × 128 ablation.
- The copy constructor is deleted because `fw_` and `fb_` hold raw pointers into `layers_`. A copy would point into the
  original. MLPs are only ever held in `unique_ptr`, so this costs nothing and turns a silent bug into a compile error.

### 4.2 Float copies of the weights (constructor)

```cpp
for (auto& l : layers_) {   // FASTMLP: single-precision copies for eval_block
    l.Wf.assign(l.W.begin(), l.W.end()); l.bf.assign(l.b.begin(), l.b.end());
}
for (const auto& l : layers_) {
    fr_.push_back(l.rows); fc_.push_back(l.cols); fw_.push_back(l.Wf.data()); fb_.push_back(l.bf.data());
    if (l.rows > MAXW || l.cols > MAXW) fast_ok_ = false;
}
if (names_.size() > std::size_t(MAXW)) fast_ok_ = false;
```

The double weights stay for the default path. The layer shapes and pointers are collected once, so the hot loop
takes plain arrays and never touches `std::vector` bookkeeping.

### 4.3 Vector types

```cpp
typedef float vf __attribute__((vector_size(32)));   // 8 floats = one AVX2 register
constexpr int VW = 8;
```

This is GCC's vector extension. Arithmetic on `vf` (`+`, `*`, `/`, `<`, `?:`) acts lane by lane and compiles to single
SIMD instructions. A scalar mixed with a `vf` is broadcast (`wc * av[...]`). In a build without AVX the same type
compiles to pairs of 128-bit SSE instructions, so the code stays portable. Writing the lanes explicitly matters: the
loop-based version was vectorised the wrong way by the compiler (§5).

### 4.4 The vectorised `tanh`

```cpp
// tanh(x): rational minimax approximation x P(x^2) / Q(x^2), x clamped to [-9, 9] (the float tanh of Eigen 3.3,
// generic_fast_tanh_float). Max absolute error 3.4e-7 on [-12, 12].
__attribute__((always_inline)) inline vf vtanh(vf x) {
    const vf p9 = vf{} + 9.0f, m9 = vf{} - 9.0f;
    x = x < p9 ? x : p9; x = x > m9 ? x : m9;          // clamp: two vector compare-selects
    const vf x2 = x * x;
    vf pz = vf{} + -2.76076847742355e-16f;              // P: odd polynomial of degree 13, Horner in x^2
    pz = pz * x2 + 2.00018790482477e-13f; pz = pz * x2 + -8.60467152213735e-11f; pz = pz * x2 + 5.12229709037114e-08f;
    pz = pz * x2 + 1.48572235717979e-05f; pz = pz * x2 + 6.37261928875436e-04f; pz = pz * x2 + 4.89352455891786e-03f;
    vf qz = vf{} + 1.19825839466702e-06f;               // Q: even polynomial of degree 6
    qz = qz * x2 + 1.18534705686654e-04f; qz = qz * x2 + 2.26843463243900e-03f; qz = qz * x2 + 4.89352518554385e-03f;
    return x * pz / qz;
}
```

- **Why a rational function:** tanh saturates at ±1, which a polynomial cannot do but a ratio of polynomials can. With
  the input clamped to [−9, 9] (tanh(9) = 1 − 3e-8), the ratio x P(x²)/Q(x²) matches tanh to float precision.
- **Accuracy checked independently:** the same arithmetic in numpy float32 over 2 million points on [−12, 12] gives a
  maximum absolute error of **3.4e-7** (at x ≈ −5.9), relative error below 2.3e-7 for |x| < 1e-3, and |tanh| ≤ 1.0000002.
  That is at the level of float32 round-off in the dot products that feed it.
- **Cost:** about 10 fused multiply-adds, 2 selects and 1 division per 8 lanes, against one scalar libm call per lane
  before.
- The coefficients are those of Eigen 3.3's `generic_fast_tanh_float`. The accuracy figure above is our own check,
  not taken from Eigen.

### 4.5 One block through the network

```cpp
template <int NV>                                     // NV = BLK / VW = 2 vector registers per row of 16 cells
__attribute__((always_inline)) inline void mlp_block(const std::vector<int>& rows, const std::vector<int>& cols,
                                                     const std::vector<const float*>& W, const std::vector<const float*>& B,
                                                     float* a, float* o) {
    const int L = int(rows.size());
    for (int k = 0; k < L; ++k) {                     // layers
        const int R = rows[k], C = cols[k]; const float* w = W[k]; const float* b = B[k];
        const bool hidden = k + 1 < L;
        const vf* av = reinterpret_cast<const vf*>(a);   // a[c * BLK + j]: input c of cell j
        vf* ov = reinterpret_cast<vf*>(o);
        for (int r = 0; r < R; ++r) {                 // neurons
            vf acc[NV];
            for (int v = 0; v < NV; ++v) acc[v] = vf{} + b[r];                 // bias, broadcast
            const float* wr = w + std::size_t(r) * C;
            for (int c = 0; c < C; ++c) {             // inputs
                const float wc = wr[c];
                for (int v = 0; v < NV; ++v) acc[v] += wc * av[c * NV + v];    // 2 FMAs: 16 cells, one weight
            }
            for (int v = 0; v < NV; ++v) ov[r * NV + v] = hidden ? vtanh(acc[v]) : acc[v];
        }
        std::swap(a, o);                              // this layer's output is the next layer's input
    }
    std::memcpy(o, a, sizeof(float) * NV * VW);       // result into the caller's o[0 .. BLK)
}
```

- **Memory layout `a[c * BLK + j]`** ("structure of arrays"): the 16 cells' values of input c are contiguous, so
  `av[c * NV + v]` is an aligned 32-byte load. The weight `wc` is one scalar broadcast to all lanes.
- **`acc[NV]` lives in registers.** For the 64-wide hidden layer each neuron is 64 × 2 FMAs with no memory traffic
  except the activation loads, which come from L1.
- **Ping-pong buffers:** `a` and `o` swap roles each layer, so no activations are copied between layers. After the
  last swap the output is in `a`, and one 64-byte `memcpy` puts it where the caller reads it.
- **`always_inline` and a template on `NV`:** the block size is a compile-time constant, so the `v` loops unroll
  completely, and the function body gets compiled separately into each of the two wrappers below.

### 4.6 AVX2 when the CPU has it, generic otherwise

```cpp
__attribute__((target("avx2,fma"))) void mlp_block_avx2(...)  { mlp_block<MLP::BLK / VW>(R, C, W, B, a, o); }
void                                     mlp_block_generic(...) { mlp_block<MLP::BLK / VW>(R, C, W, B, a, o); }
const bool kHasAvx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
```

- `target("avx2,fma")` compiles **only this function** with AVX2 and FMA instructions. The rest of the binary keeps
  the Makefile's flags (`-O3`, no `-march`).
- This matters for two reasons. First, the binary still runs on any x86-64 node: the check at start-up picks the
  generic version if AVX2 or FMA is missing. The homebase node has AVX2; the compute nodes have not been checked one by
  one, but the check makes that unnecessary for correctness. Second, enabling FMA for the whole
  binary would let GCC contract the **double** arithmetic of the Lavalle solver and the default network path
  (`a*b + c` → one rounding instead of two), which would break bit-identity with every existing run.

### 4.7 The block entry point

```cpp
void MLP::eval_block(const std::vector<const double*>& cols, int i0, int n, double* out, const Parameters& p) const {
    constexpr int B = BLK;
    alignas(64) float a[MAXW * B], o[MAXW * B];                 // 16 KB each, on the stack: no allocation per call
    const std::size_t ni = names_.size();
    for (std::size_t k = 0; k < ni; ++k) {
        double pv = 0.0; const bool par = !cols[k];             // Re, Ca, angle come from p
        if (par) pv = names_[k] == "Re" ? p.Re : names_[k] == "Ca" ? p.Ca : p.theta;
        for (int j = 0; j < B; ++j) {
            const double v = par ? pv : cols[k][i0 + std::min(j, n - 1)];   // partial block: repeat the last cell
            a[k * B + j] = float((v - xm_[k]) / xs_[k]);         // normalise in double, then round to float
        }
    }
    if (kHasAvx2) mlp_block_avx2(fr_, fc_, fw_, fb_, a, o); else mlp_block_generic(fr_, fc_, fw_, fb_, a, o);
    for (int j = 0; j < n; ++j) out[j] = double(o[j]) * ys_ + ym_;   // rescale in double
}
```

- **Partial blocks** (the last block of the domain, or a single cell) fill the unused lanes with copies of the last
  real cell and simply do not write them out. Every block therefore runs exactly the same instruction sequence. This
  is what makes §6's flat-film argument work.
- `alignas(64)` makes the `vf` loads aligned, and the stack buffers mean nothing is allocated in the hot path.

### 4.8 Using it in the closure (`structured_closure.cpp`)

The key, read in the `FlatMLPClosure` constructor before anything else uses the network:

```cpp
if (kv.count("fast_mlp")) fast_ = std::stoi(kv["fast_mlp"]) != 0;            // FASTMLP (14 Dec 2026)
if (fast_ && !mlp_->fast_ok()) throw std::runtime_error("FlatMLPClosure: fast_mlp = 1 but a layer is wider than MLP::MAXW");
```

The safeguarded cell loop (`_sg2` runs) now evaluates the network for the whole domain in blocks first, then applies
the safeguard weight and the flat-film subtraction cell by cell as before:

```cpp
Field S;   // FASTMLP: network output for every interior cell, in blocks of MLP::BLK
if (fast_) {
    S.assign(nx, 0.0);
    const int i0 = p.ng, i1 = nx - p.ng, nb = (i1 - i0 + MLP::BLK - 1) / MLP::BLK;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < nb; ++b) { const int s = i0 + b * MLP::BLK; mlp_->eval_block(c1, s, std::min(MLP::BLK, i1 - s), &S[s], p); }
}
#pragma omp parallel for schedule(static)
for (int i = p.ng; i < nx - p.ng; ++i) {
    double w = 1.0;
    ...                                                   // taper, envelope fade, fade_h: unchanged
    if (w > 0.0) rhs_q[i] -= w * ((fast_ ? S[i] : mlp_->eval(c1, i, p)) - (flat_ ? n0_of(hc[i], p) : 0.0));
}
```

- OpenMP now parallelises over **blocks** (250 blocks for 4000 cells) instead of cells, so each thread works on whole
  vector blocks.
- The network is evaluated even where the safeguard weight is 0. At most a few per cent of cells are affected, and
  this keeps the block loop branch-free.
- The plain (unsafeguarded) loop used by the oracle and uniform tests gets the same treatment. Where h falls outside
  the flat-film table there, the reference value is also computed with `eval_block` (one cell, n = 1).

## 5. Three things that did not work first

The first versions were correct but only 1.2–1.4× faster. Each failure points at something a future change should
not undo.

1. **A `tanh` from `exp` with bit tricks.** The first `tanh` computed exp(−2|x|) by range reduction, a polynomial, and
   building 2ⁿ from the float's exponent bits (`memcpy` of an int). It was correct but only 1.2× faster overall.
   GCC would not vectorise the loop around it: rounding, int conversion and type-punning through `memcpy` blocked it.
   Lesson: inside SIMD loops, use only arithmetic and selects.
2. **Clamping with `std::min`/`std::max`, or with ternaries, in a scalar loop.** GCC's report said "unsupported
   control flow in loop". Two separate causes, found with small standalone test files:
   - By default (`-ftrapping-math`) GCC will not turn a floating-point comparison into a branch-free select, in case
     the comparison raises an FP exception. Compiling with `-fno-trapping-math` vectorised the loop. This option
     changes only exception-flag behaviour, never values. It is now applied to the fast block only, through
     `#pragma GCC optimize("no-trapping-math")`.
   - Under that `#pragma`, `std::min`/`std::max` were no longer inlined: the report showed "statement clobbers memory:
     std::min<float>(&..., &x)", a real call. This is a known side effect of `#pragma GCC optimize`. Plain selects
     avoid it.
3. **Letting the compiler choose what to vectorise.** With the lanes written as a `for (j < 16)` loop, GCC fully
   unrolled the 16-lane loop and then vectorised the loop over **inputs** `c` instead. That made every load a strided
   gather (`-fopt-info-vec`: "loop vectorized" on the `c` loop). The profile then showed 93 % of the time in the block
   function, at about 2 GFLOP/s, far below one core's AVX2 capability. Writing the lanes as `vf` vector types fixed the
   layout, and the run time fell from 16.9 s to 3.7 s on the test.

How these were found: `perf record` / `perf report` for where the time goes, and
`g++ -O3 -fopenmp -std=c++17 -Iinclude -c src/ml/ml_closure.cpp -fopt-info-vec-all` for what the compiler vectorised
and why not. The `h5c++` wrapper swallowed the `-fopt-info` output, so compile the one file with `g++` directly; it
needs no HDF5.

## 6. Keeping the old results and the flat film exact

**Old results.** The fast path is off unless the closure file says `fast_mlp = 1`. With the key absent, the new
binary reproduces the installed binary **bit for bit**: on the 2-time-unit Re120 β45 test the max difference in h and
q is exactly 0. Three choices make this hold:
- AVX2/FMA is enabled only on `mlp_block_avx2` (§4.6), so the double code is compiled exactly as before.
- `no-trapping-math` is applied only between `#pragma GCC push_options` and `pop_options` around the fast block.
- The old `MLP::eval` is untouched.

**The uniform film.** The learned correction is S = N(state) − N₀(h), where N₀(h) = N(h, h³, 0, 0, 0) is the
network on the flat film. N₀ is tabulated once per run with h = 1 as an exact node, which is why a uniform film stays
exactly flat. With single precision in the cell loop, N(1, 1, 0, 0, 0) is no longer exactly the double-precision
N₀(1), and the uniform film would drift at the 1e-7 level. So with `fast_mlp = 1` the table is built with the same
`eval_block`:

```cpp
n0_.resize(nt_);
if (fast_)   // same arithmetic as the cell loop, so N(1, 1, 0, 0, 0) - N0(1) is exactly 0 (uniform film exact)
    for (int j = 0; j < nt_; j += MLP::BLK) mlp_->eval_block(c0, j, std::min(MLP::BLK, nt_ - j), &n0_[j], p);
else
    for (int j = 0; j < nt_; ++j) n0_[j] = mlp_->eval(c0, j, p);
```

This gives identical results only if the arithmetic does not depend on where a cell sits in a block. Every block runs
the same instruction sequence (partial blocks are padded, §4.7), and in a SIMD instruction each lane does the same
operation. Hence a flat cell in the domain and the h = 1 node of the table produce the same float, bit for bit.
Checked: max |h − 1| = 0 and max |q − 1| = 0 after 100 time units of the uniform test with `fast_mlp = 1`.

## 7. Accuracy and speed

**Accuracy** (seed 0, full-band closure):

| Test | Difference fast against double |
|---|---|
| Re120 β45 broadband, 2 time units | max \|Δh\| 3.4e-8, max \|Δq\| 1.6e-7 (disturbance amplitude 0.012) |
| Oracle, Re120 β45 10 Hz, elapsed 5 / 20 / 100 | relative rms Δh 4.9e-7 / 2.3e-6 / 2.4e-5 (max \|Δh\| at t = 100: 7.3e-5) |
| Uniform film, 100 time units | 0 (exact) |

The oracle difference grows roughly exponentially, as any perturbation does in this unstable flow, but after 100 time
units it is still about 10⁴ times smaller than the model's own error against the DNS (0.1–0.8). In broadband runs
with inlet noise the two paths will eventually decorrelate pointwise, as any two runs do, so the right check there is
the statistics. That check is job 55776174 (§7, broadband table below).

**Speed** (Re120 β45, closure seed 0 `_sg2`, 400 steps, 2 threads, homebase node):

| Build | Run time | Against Lavalle |
|---|---|---|
| Installed `thinfilm`, double | 24.0 s | about 18× |
| `thinfilm_fast`, default path | 23.1–23.3 s | (same as installed) |
| Fast, first version (exp-based tanh) | 18.8 s | |
| Fast, rational tanh in a scalar loop | 16.9 s | |
| **Fast, vector types (final)** | **3.7–3.9 s** | **2.9×** |
| Lavalle | 1.33 s | 1× |

The oracle run (20 000 steps) took 192 s with `fast_mlp`, against 1761 s for the original oracle job. The hardware
and thread count differ, so treat that as indicative.

**Broadband, seed 0, all 7 held-out cases (job 55776174, t = 0–2000, 4 cores):**

| Run | Re20 | Re40 | Re80 β6.4 | Re80 β90 | Re120 β45 | Re120 β90 | Re200 β6.4 | Mean | Crest ratio |
|---|---|---|---|---|---|---|---|---|---|
| Double precision | 0.041 | 0.084 | 0.156 | 0.051 | 0.172 | 0.165 | 0.138 | 0.115 | 0.98 |
| `fast_mlp` | 0.041 | 0.085 | 0.156 | 0.051 | 0.172 | 0.165 | 0.139 | 0.115 | 0.98 |

PDF distance (Wasserstein distance of the h PDFs over DNS std). The largest per-case change is 0.001, against an
inlet-noise floor of about 0.009 per case and 0.006 on the case mean: the statistics are unchanged.

**Production cost** (`scripts/structured-closure/cost_table.py`, wall time per case, 4 cores):

| Closure | ROM wall time per case | DNS/ROM CPU-time ratio, median (range) | Against Lavalle |
|---|---|---|---|
| Lavalle | 0.36–0.39 h | 322 (221–783) | 1× |
| Learned, double | 3.76–4.26 h | 31 (20–82) | about 10× |
| **Learned, `fast_mlp`** | **0.76–0.83 h** | **150 (102–379)** | **about 2.1×** |

About 0.007 s per step in production, a 5× speed-up.

**Profile after:** `mlp_block_avx2` 57 %, the Gaussian derivative filters about 14 % (two entries of about 7 %),
the Lavalle flux and characteristics about 4 %, libm about 5 % (Lavalle's own maths).

## 8. How to use it

1. Build (HiPerGator; the project's conda `h5c++` shadows the system one, so put the module's first):

   ```bash
   cd rom/lavalle-cpp
   module load gcc/14.2.0 hdf5/1.10.5
   export PATH=/apps/hdf5/1.10.5/bin:$PATH
   make TARGET=thinfilm_fast          # or plain `make` to rebuild the installed `thinfilm`
   ```

2. Switch it on per run by adding one line to the closure file (`closure.txt`, or `sc.txt` in the ROM tests):

   ```
   fast_mlp = 1
   ```

   The run log's closure summary then ends with `; fast_mlp (single precision, blocks)`.

3. Run as usual. Since 14 Dec (late) the installed `rom/lavalle-cpp/thinfilm` is this build, so no `BIN=` override
   is needed (job 55776174 used `BIN=.../thinfilm_fast` before the install).

Since 14 Dec (late) this is automatic: `export_mlp.py` writes `fast_mlp = 1` into `sc_flatmlp.txt`, and
`safeguard.py config` (the `_sg`/`_sg2` configs) and the run makers (`broadband.py make`, `rom_tests.py make`,
`rom_periodic.py make`) all re-export through it. Run directories made before then keep their old closure files
(no key, double precision) until they are remade. To force the double-precision path, set `fast_mlp = 0`.

## 9. What is left

- **Done (14 Dec, late):** the broadband check passed (§7); `thinfilm_fast` is installed as `thinfilm`; new configs
  carry `fast_mlp = 1`; the cost table and argument v3 (limitation 6, cost figure) are updated.
- **Not redone:** earlier results (broadband, periodic, oracle, ablation) were run in double precision and stay as
  they are; the broadband check shows the two paths give the same statistics.
- **Possible further gains, not pursued:** the Gaussian derivative filters (about 14 % of the time now) and a
  wider block for AVX-512 nodes. The learned ROM is now about 2× Lavalle, which is enough for the paper.

# Algorithm and how this implementation reads the paper

G. Fu, Q. Zhang, C. Xiao, *Towards High-Quality Intrinsic Images in the Wild*, ICME 2019.

## Model (paper Eqs. 1–7)

An RGB image `I ∈ [0,1]` is split into reflectance `R` (RGB) and shading `S` (one channel,
white light) with `I = R × S` and `I ≤ S`:

    min  ||I − R×S||² + λr ||∇R||₀ + λs ||∇S||² + λa ||S − s̄||²     s.t. I ≤ S

ADMM form: `G = ∇R` (auxiliary), `X` (scaled dual / error variable),

    ||I − R×S||² + λs||∇S||² + λa||S − s̄||² + λr{ ||G||₀ + μ||∇R − G + X||² }

## Iteration (Eqs. 8–14), as implemented

Initial values `R⁰ = I`, `X⁰ = 0`, `μ⁰ = 1`, `S⁰ = 1`. For k = 1, 2, …:

1. **G** (Eqs. 8–9). `Y = ∇R^{k−1} + X^{k−1}`. L0: per pixel, if `Σ_{c∈RGB} Σ_{d∈{x,y}} Y² ≤ 1/μ^{k−1}`
   then `G = 0`, else `G = Y`. (Ablation: L1 = soft threshold `1/(2μ)` per component,
   L2 = `μY/(1+μ)`.)
2. **R** (Eqs. 10–11), per channel, with `f = I/(S^{k−1}+σ)`, `d = ∇xᵀ(Gx − Xx) + ∇yᵀ(Gy − Xy)`,
   `c = λr μ^{k−1}` and `L(u,v) = |F(∇x)|² + |F(∇y)|²`:
   `R = F⁻¹[ F(f + c·d) / (1 + c·L) ]`.
3. **X** (Eq. 12). `X ← X + ∇R^k − G^k`.
4. `μ^k = 2 μ^{k−1}`.
5. **S** (Eqs. 13–14). `S = F⁻¹[ F(λa s̄ + mean_c I_c/(R_c^k+σ)) / (1 + λa + λs·L) ]`, then
   `S = max(S, max_c I_c)`.
6. Stop when `‖R^k − R^{k−1}‖/‖R^{k−1}‖ ≤ ε1` and `‖S^k − S^{k−1}‖/‖S^{k−1}‖ ≤ ε2`, or at `max_iter`.

Gradients are periodic forward differences, `(∇x a)[y,x] = a[y,x+1] − a[y,x]`, so that the
FFT diagonalises them (as Matlab's `psf2otf([1,-1])` does); `∇ᵀ` is the adjoint,
`(∇xᵀ v)[y,x] = v[y,x−1] − v[y,x]`, and `L(u,v) = (2 − 2cos 2πu/H) + (2 − 2cos 2πv/W)`.

Defaults (paper §3.4): `λr = 0.001, λs = 0.01, λa = 0.06, s̄ = 0.5, μ⁰ = 1, ε1 = ε2 = 0.001, σ = 1e-4`.

## Where the paper is ambiguous, and the choice made here

| Point | Paper | Here | Why |
| :--- | :--- | :--- | :--- |
| `Y` in Eq. 9 | `Y = X − ∇R` | `Y = ∇R + X` | minimiser of Eq. 8 is the threshold of `∇R + X`; the sign looks like a typo |
| L0 threshold | "for a pixel p" | sum of squares over channels and both directions | per-pixel group threshold, as in Xu et al. 2011 (L0 smoothing) |
| Denominator of Eq. 11 | contains `R^{k−1}` | `1 + λr μ Σ|F∇d|²` | that is the normal equation of Eq. 10; the `R^{k−1}` factor looks like a typo |
| `I/R` in Eq. 14 | RGB ratio into a 1-channel `S` | mean over channels | keeps the paper's `F(U) = 1` coefficient |
| `S = max(S, I)` | `I` is RGB | `max(S, max_c I_c)` | `S` is one channel; this keeps `R ≤ 1` |
| `S⁰` | not given | all ones | consistent with `R⁰ = I`, satisfies `I ≤ S` |
| iteration cap | none | `max_iter = 100`, reported as `converged=False` if reached | safety |
| boundary | not given | periodic | needed for the FFT closed forms |

## Numerical reformulation of the R step

`c = λr μ` grows as `2^k`. Evaluating `F(f + c·d)` directly lets the FFT sum numbers of size
`c·|d|`; `d` is a divergence and sums to exactly zero, but its rounding error is multiplied
by `c` and destroys the mean of `R` (in float32 after ~20 iterations). Both the Go core and
the NumPy reference therefore use the identical-in-exact-arithmetic form

    mean(R) = mean(f),    R − mean(R) = F⁻¹[ F(f/c + d) / (1/c + L) ]   with the (0,0) term set to 0

and `R = f` when `c = 0`. With this, float32 backends agree with the float64 reference to
about 1e-6 (mean absolute difference of `R`), see `tests/test_backend_parity.py`.

## Low-light enhancement (paper §4.3)

`S' = S^{1/γ}` with `γ = 2.2`, enhanced image `R' = I / S'` (`intrinsic_decomp.enhance.low_light`).

# Algorithms and how this implementation reads the papers

Three methods are implemented: `fu2019` (below), `star2020` and `jiep2017` (later sections).
The package layout is described in [architecture.md](architecture.md).

# fu2019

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

The paper uses `S' = S^{1/γ}` with `γ = 2.2` and the enhanced image `I / S' = R ⊙ S^{1−1/γ}`.
To compare the three methods on equal terms, the package uses one formula for all of them,
`E = R ⊙ S^{1/γ}` (JieP §5, STAR; `intrinsic_decomp.enhance.relight`). The exponents differ
slightly (0.545 against 0.455 for γ = 2.2).

# star2020

J. Xu et al., *STAR: A Structure and Texture
Aware Retinex Model*, IEEE TIP 2020 (arXiv:1906.06690). Implemented from the paper's equations;
the official MATLAB code (github.com/csjunxu/STAR-TIP2020) was not copied: its README refers to a
License.txt whose terms could not be read from this environment.

The RGB image is converted to the HSV value `O = V = max_c I`, which is split into illumination
`L` and reflectance `R`:

```
min_{L,R} ||O − L⊙R||² + α||S₀⊙∇L||² + β||T₀⊙∇R||²                                (Eq. 10)
S₀ = 1 / (|box3(∇L)|^γs + ε_w),   T₀ = 1 / (|box3(∇R)|^γt + ε_w)                  (Eq. 9, EMLV)
L = (diag(R²) + α Gᵀdiag(S₀²)G)⁻¹ (R⊙O)                                           (Eq. 13)
R = (diag(L²) + β Gᵀdiag(T₀²)G)⁻¹ (L⊙O)                                           (Eq. 16)
```

`box3` is the 3×3 mean, `G` the forward difference, the maps are per direction (x, y).
Algorithm 2: `L₀ = R₀ = O^0.5`; the maps `S₀, T₀` are rebuilt from the current `L, R` four times
(`outer_iter`), and between rebuilds at most `K = 20` alternating updates run, stopped when
`||L_k − L_{k−1}|| / ||L_{k−1}|| ≤ ε` **or** the same for `R` (ε = 0.01). Defaults: α = 0.001,
β = 0.0001, γs = 1.5, γt = 0.5.

Choices made here (not stated in the paper):

| point | choice |
| :--- | :--- |
| ε_w in the maps | 0.01 (the paper reuses the symbol ε without a value for this use) |
| weights | squared, as Eq. 10/13 write them (`diag(S₀²)`) |
| boundary | Neumann: the last column of ∇x and the last row of ∇y are 0 |
| linear systems | Jacobi-preconditioned CG, warm start, relative residual 1e-6 |
| floor | `L ≥ σ = 1e-4` (only to guard divisions) |
| RGB output | `R_rgb = I ⊙ R_v / (V + σ)`, `S = L` (replace V in HSV, keep hue and saturation) |

Observed: on dark images the squared maps make `L` very smooth (e.g. nearly constant on the
darkened coffee photo), so STAR keeps texture well but flattens a strong illumination ramp less
than JieP (stripe test in `docs/lowlight_eval.json`).

# jiep2017

B. Cai et al., *A Joint Intrinsic-Extrinsic Prior Model for
Retinex*, ICCV 2017. Implemented from the paper's equations; the official MATLAB code
(github.com/caibolun/JieP) was not read or copied (its page could not be fetched).

On `O = V = max_c I` with the bright channel `B = max3(V)` (3×3 maximum of the channel maximum):

```
E(L, R) = ||L⊙R − O||² + α E_s(L) + β E_t(R) + λ||L − B||²
E_s(L) = Σ_d Σ |∇_d L| / (|box3(∇_d L)| + ε_w)         shape prior (local variation deviation, Eqs. 1-3)
E_t(R) = ||∇R||₁                                         texture prior
```

Both priors are replaced by weighted quadratics (IRLS), with weights from the current iterate:

```
u_d = 1 / ((|∇_d L| + ε_w)(|box3(∇_d L)| + ε_w)),   v_d = 1 / (|∇_d R| + ε_w)
L = (diag(R²) + α Σ_d D_dᵀ U_d D_d + λ)⁻¹ (R⊙O + λB)    (Eq. 12)
R = (diag(L²) + β Σ_d D_dᵀ V_d D_d)⁻¹ (L⊙O)             (Eq. 13)
```

`L₀ = O`, `R₀ = 1` (the paper's `R₀ = O / L₀`), at most K = 20 iterations, stopped when the
relative change of `L` or of `R` is ≤ ε = 0.01. Defaults: α = 0.001, β = 0.0001, λ = 0.25.
The paper solves the systems with PCG, as here.

Choices made here (not stated in, or not legible from, the paper):

| point | choice |
| :--- | :--- |
| shape weight `u_d` | **reconstructed**: the copy of the paper that could be read had the weight formula garbled. `u_d` above is the IRLS weight of the stated relative deviation `|∇L| / |mean_Ω ∇L|` (the same form as relative total variation) |
| ε_w | 0.01 |
| boundary, PCG, floor, RGB output | as for star2020 |

The enhancement is `E = R ⊙ L^{1/γ}` with γ = 2.2 (paper §5), i.e. `enhance.relight`.

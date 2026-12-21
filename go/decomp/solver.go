package decomp

import (
	"fmt"
	"math"
	"runtime"

	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/par"
	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/simd"
	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/vfft"
)

// Result of a decomposition. R is H×W×3 (interleaved RGB, row-major) and S is H×W.
type Result struct {
	R, S       []float64
	Iterations int
	Converged  bool      // false if MaxIter was reached before both tolerances
	EpsR, EpsS []float64 // relative change of R and S at every iteration
	Backend    Backend
	Workers    int
}

// planeSolver solves (a + b·L) x = f in place for each plane (see vfft.Filter2D).
type planeSolver[T simd.Float] interface {
	solve(planes [][]T, a, b float64, zeroDC bool)
}

type aosSolver struct{ f *aosFilter }

func (s aosSolver) solve(planes [][]float64, a, b float64, zeroDC bool) {
	for _, p := range planes {
		s.f.solve(p, a, b, zeroDC)
	}
}

// soaSolver packs two real planes into one complex FFT pass.
type soaSolver[T simd.Float] struct {
	f    *vfft.Filter2D[T]
	zero []T
}

func (s soaSolver[T]) solve(planes [][]T, a, b float64, zeroDC bool) {
	for i := 0; i < len(planes); i += 2 {
		if i+1 < len(planes) {
			s.f.Apply(planes[i], planes[i+1], a, b, zeroDC)
			continue
		}
		clear(s.zero)
		s.f.Apply(planes[i], s.zero, a, b, zeroDC)
	}
}

// Decompose runs the solver on an H×W×3 image with values in [0, 1]. workers <= 0
// means runtime.NumCPU(); the go-naive backend always uses one goroutine.
func Decompose(img []float64, h, w int, p Params, b Backend, workers int) (*Result, error) {
	if err := p.Validate(); err != nil {
		return nil, err
	}
	if err := b.Available(); err != nil {
		return nil, err
	}
	if h < 2 || w < 2 {
		return nil, fmt.Errorf("decomp: image must be at least 2x2, got %dx%d", h, w)
	}
	if len(img) != h*w*3 {
		return nil, fmt.Errorf("decomp: image has %d values, want H*W*3 = %d", len(img), h*w*3)
	}
	for i, v := range img {
		if !(v >= 0 && v <= 1) {
			return nil, fmt.Errorf("decomp: image value %g at index %d is outside [0, 1]", v, i)
		}
	}
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	if b == Naive {
		workers = 1
	}
	var res *Result
	switch b {
	case Naive, Parallel:
		res = run[float64](img, h, w, p, aosSolver{newAOSFilter(h, w, workers)}, workers)
	case SoA64:
		res = run[float64](img, h, w, p, soaSolver[float64]{vfft.NewFilter2D[float64](h, w, simd.GenericKernels[float64](), workers), make([]float64, h*w)}, workers)
	case SoA32:
		res = run[float32](img, h, w, p, soaSolver[float32]{vfft.NewFilter2D[float32](h, w, simd.GenericKernels[float32](), workers), make([]float32, h*w)}, workers)
	case AVX2:
		res = run[float32](img, h, w, p, soaSolver[float32]{vfft.NewFilter2D[float32](h, w, simd.AVX2Kernels(), workers), make([]float32, h*w)}, workers)
	case AVX512:
		res = run[float32](img, h, w, p, soaSolver[float32]{vfft.NewFilter2D[float32](h, w, simd.AVX512Kernels(), workers), make([]float32, h*w)}, workers)
	default:
		return nil, fmt.Errorf("decomp: unknown backend %d", int(b))
	}
	res.Backend, res.Workers = b, workers
	return res, nil
}

type state[T simd.Float] struct {
	h, w, workers int
	in, r, rOld   [3][]T
	gx, gy        [3][]T
	xx, xy        [3][]T
	s, sOld, maxI []T
	rowSum        []float64 // per-row partial sums (deterministic reductions)
	rowSum2       []float64
}

func newState[T simd.Float](img []float64, h, w, workers int) *state[T] {
	n := h * w
	st := &state[T]{h: h, w: w, workers: workers, s: make([]T, n), sOld: make([]T, n), maxI: make([]T, n),
		rowSum: make([]float64, h), rowSum2: make([]float64, h)}
	for c := 0; c < 3; c++ {
		for _, pp := range []*[]T{&st.in[c], &st.r[c], &st.rOld[c], &st.gx[c], &st.gy[c], &st.xx[c], &st.xy[c]} {
			*pp = make([]T, n)
		}
	}
	for i := 0; i < n; i++ {
		m := 0.0
		for c := 0; c < 3; c++ {
			v := img[3*i+c]
			st.in[c][i] = T(v)
			st.r[c][i] = T(v) // R⁰ = I
			m = math.Max(m, v)
		}
		st.maxI[i] = T(m)
		st.s[i] = 1 // S⁰ = 1 (consistent with R⁰ = I; satisfies I ≤ S)
	}
	return st
}

// rows runs body over row ranges on the state's goroutines.
func (st *state[T]) rows(body func(y0, y1 int)) { par.For(st.h, st.workers, 4, body) }

// relChange returns ||a - b|| / ||b|| summed over the planes, with a fixed summation order.
func (st *state[T]) relChange(a, b [][]T) float64 {
	w := st.w
	st.rows(func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			var num, den float64
			for k := range a {
				ra, rb := a[k][y*w:(y+1)*w], b[k][y*w:(y+1)*w]
				for x := range ra {
					d := float64(ra[x]) - float64(rb[x])
					num += d * d
					den += float64(rb[x]) * float64(rb[x])
				}
			}
			st.rowSum[y], st.rowSum2[y] = num, den
		}
	})
	var num, den float64
	for y := 0; y < st.h; y++ {
		num += st.rowSum[y]
		den += st.rowSum2[y]
	}
	if den == 0 {
		return math.Sqrt(num)
	}
	return math.Sqrt(num / den)
}

// gStep: Y = ∇R + X, then the sparsity proximal step (L0: per-pixel hard threshold on
// the sum of squares over channels and directions at 1/μ).
func (st *state[T]) gStep(mu float64, sp Sparsity) {
	h, w := st.h, st.w
	thr := T(1 / mu)
	soft := T(1 / (2 * mu))
	shrink := T(mu / (1 + mu))
	st.rows(func(y0, y1 int) {
		var yx, yy [3][]T // per-row scratch of Y
		for c := range yx {
			yx[c], yy[c] = make([]T, w), make([]T, w)
		}
		sum := make([]T, w)
		for y := y0; y < y1; y++ {
			yn := y + 1
			if yn == h {
				yn = 0
			}
			clear(sum)
			for c := 0; c < 3; c++ {
				r, rn := st.r[c][y*w:(y+1)*w], st.r[c][yn*w:(yn+1)*w]
				xx, xy := st.xx[c][y*w:(y+1)*w], st.xy[c][y*w:(y+1)*w]
				ax, ay := yx[c], yy[c]
				for x := 0; x < w-1; x++ {
					ax[x] = r[x+1] - r[x] + xx[x]
					ay[x] = rn[x] - r[x] + xy[x]
					sum[x] += ax[x]*ax[x] + ay[x]*ay[x]
				}
				x := w - 1 // periodic wrap
				ax[x] = r[0] - r[x] + xx[x]
				ay[x] = rn[x] - r[x] + xy[x]
				sum[x] += ax[x]*ax[x] + ay[x]*ay[x]
			}
			for c := 0; c < 3; c++ {
				gx, gy := st.gx[c][y*w:(y+1)*w], st.gy[c][y*w:(y+1)*w]
				ax, ay := yx[c], yy[c]
				switch sp {
				case L0:
					for x := range gx {
						if sum[x] <= thr {
							gx[x], gy[x] = 0, 0
						} else {
							gx[x], gy[x] = ax[x], ay[x]
						}
					}
				case L1:
					for x := range gx {
						gx[x], gy[x] = softThreshold(ax[x], soft), softThreshold(ay[x], soft)
					}
				case L2:
					for x := range gx {
						gx[x], gy[x] = shrink*ax[x], shrink*ay[x]
					}
				}
			}
		}
	})
}

func softThreshold[T simd.Float](v, t T) T {
	switch {
	case v > t:
		return v - t
	case v < -t:
		return v + t
	}
	return 0
}

// rStep solves Eq. 10 for R, after saving R to rOld. With f = I/(S+σ),
// d = ∇xᵀ(Gx - Xx) + ∇yᵀ(Gy - Xy) and c = λr·μ, Eq. 11 is R = F⁻¹[F(f + c·d)/(1 + c·L)].
// Because d sums to zero (it is a divergence), this is evaluated as
//
//	mean(R) = mean(f),   R - mean(R) = F⁻¹[F(f/c + d)/(1/c + L)] with the (0,0) term dropped,
//
// which is the same in exact arithmetic but keeps the huge c = λr·2ᵏ out of the sums
// that the FFT forms (in float32, c·d would otherwise swamp the mean). With c = 0 the
// solution is R = f. ∇ᵀ of the periodic forward difference: (∇xᵀv)[y,x] = v[y,x-1] - v[y,x].
func (st *state[T]) rStep(solver planeSolver[T], sigma, c float64) {
	h, w := st.h, st.w
	ts := T(sigma)
	invC := T(0)
	if c > 0 {
		invC = T(1 / c)
	}
	var means [3]float64
	for ch := 0; ch < 3; ch++ {
		st.rows(func(y0, y1 int) {
			copy(st.rOld[ch][y0*w:y1*w], st.r[ch][y0*w:y1*w])
			for y := y0; y < y1; y++ {
				yp := y - 1
				if yp < 0 {
					yp = h - 1
				}
				row := func(a []T, yy int) []T { return a[yy*w : (yy+1)*w] }
				in, s, r := row(st.in[ch], y), row(st.s, y), row(st.r[ch], y)
				gx, xx := row(st.gx[ch], y), row(st.xx[ch], y)
				gy, xy, gyp, xyp := row(st.gy[ch], y), row(st.xy[ch], y), row(st.gy[ch], yp), row(st.xy[ch], yp)
				var sum float64
				prev := gx[w-1] - xx[w-1] // (Gx - Xx)[y, x-1] with periodic wrap
				for x := 0; x < w; x++ {
					f := in[x] / (s[x] + ts)
					sum += float64(f)
					cur := gx[x] - xx[x]
					if c == 0 {
						r[x] = f
					} else {
						d := prev - cur + (gyp[x] - xyp[x]) - (gy[x] - xy[x])
						r[x] = f*invC + d
					}
					prev = cur
				}
				st.rowSum[y] = sum
			}
		})
		for y := 0; y < h; y++ {
			means[ch] += st.rowSum[y]
		}
		means[ch] /= float64(h * w)
	}
	if c == 0 {
		return
	}
	solver.solve([][]T{st.r[0], st.r[1], st.r[2]}, 1/c, 1, true)
	st.rows(func(y0, y1 int) {
		for ch := 0; ch < 3; ch++ {
			m := T(means[ch])
			r := st.r[ch][y0*w : y1*w]
			for i := range r {
				r[i] += m
			}
		}
	})
}

// xStep: X += ∇R - G.
func (st *state[T]) xStep() {
	h, w := st.h, st.w
	st.rows(func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			yn := y + 1
			if yn == h {
				yn = 0
			}
			for c := 0; c < 3; c++ {
				r, rn := st.r[c][y*w:(y+1)*w], st.r[c][yn*w:(yn+1)*w]
				xx, xy := st.xx[c][y*w:(y+1)*w], st.xy[c][y*w:(y+1)*w]
				gx, gy := st.gx[c][y*w:(y+1)*w], st.gy[c][y*w:(y+1)*w]
				for x := 0; x < w-1; x++ {
					xx[x] += r[x+1] - r[x] - gx[x]
					xy[x] += rn[x] - r[x] - gy[x]
				}
				x := w - 1
				xx[x] += r[0] - r[x] - gx[x]
				xy[x] += rn[x] - r[x] - gy[x]
			}
		}
	})
}

// sRHS writes λa·s̄ + mean_c I_c/(R_c+σ) into S, after saving S to sOld.
func (st *state[T]) sRHS(lambdaA, sBar, sigma float64) {
	w := st.w
	base, ts, third := T(lambdaA*sBar), T(sigma), T(1.0/3.0)
	st.rows(func(y0, y1 int) {
		copy(st.sOld[y0*w:y1*w], st.s[y0*w:y1*w])
		for i := y0 * w; i < y1*w; i++ {
			var m T
			for c := 0; c < 3; c++ {
				m += st.in[c][i] / (st.r[c][i] + ts)
			}
			st.s[i] = base + m*third
		}
	})
}

// sClamp enforces I ≤ S as S = max(S, max_c I).
func (st *state[T]) sClamp() {
	w := st.w
	st.rows(func(y0, y1 int) {
		for i := y0 * w; i < y1*w; i++ {
			st.s[i] = max(st.s[i], st.maxI[i])
		}
	})
}

func run[T simd.Float](img []float64, h, w int, p Params, solver planeSolver[T], workers int) *Result {
	st := newState[T](img, h, w, workers)
	res := &Result{}
	mu := p.Mu0
	rPlanes := [][]T{st.r[0], st.r[1], st.r[2]}
	rOld := [][]T{st.rOld[0], st.rOld[1], st.rOld[2]}
	for k := 1; k <= p.MaxIter; k++ {
		st.gStep(mu, p.Sparsity)
		st.rStep(solver, p.Sigma, p.LambdaR*mu)
		st.xStep()
		mu *= p.MuFactor
		st.sRHS(p.LambdaA, p.SBar, p.Sigma)
		solver.solve([][]T{st.s}, 1+p.LambdaA, p.LambdaS, false)
		st.sClamp()
		er := st.relChange(rPlanes, rOld)
		es := st.relChange([][]T{st.s}, [][]T{st.sOld})
		res.EpsR = append(res.EpsR, er)
		res.EpsS = append(res.EpsS, es)
		res.Iterations = k
		if er <= p.EpsR && es <= p.EpsS {
			res.Converged = true
			break
		}
	}
	res.R = make([]float64, h*w*3)
	res.S = make([]float64, h*w)
	for i := 0; i < h*w; i++ {
		for c := 0; c < 3; c++ {
			res.R[3*i+c] = float64(st.r[c][i])
		}
		res.S[i] = float64(st.s[i])
	}
	return res
}

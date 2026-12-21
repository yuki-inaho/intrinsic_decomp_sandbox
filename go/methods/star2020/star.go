// Package star2020 implements STAR: A Structure and Texture Aware Retinex Model (Xu et
// al., IEEE TIP 2020) from the paper's equations (Eqs. 9, 10, 13, 16 and Algorithm 2):
//
//	min ||O − L⊙R||² + α||S₀⊙∇L||² + β||T₀⊙∇R||²,   O = V = max_c I
//	S₀ = 1/(|box3(∇L)|^γs + ε_w),  T₀ = 1/(|box3(∇R)|^γt + ε_w)
//	L = (diag(R²) + α Gᵀdiag(S₀²)G)⁻¹ (R⊙O),  R = (diag(L²) + β Gᵀdiag(T₀²)G)⁻¹ (L⊙O)
//
// L₀ = R₀ = O^0.5; the weight maps are rebuilt OuterIter times and at most InnerIter
// alternating updates run in between, each stopped when the relative change of L or R is
// ≤ ε. The linear systems are solved by the parallel PCG of package imgops. The NumPy
// reference is src/intrinsic_decomp/methods/star2020.py.
package star2020

import (
	"math"

	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/imgops"
	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/method"
	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/methods/internal/retinex"
	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/par"
)

// Params, in the order of the params vector (11 values):
//
//	0 alpha  1 beta  2 gamma_s  3 gamma_t  4 eps  5 eps_w  6 sigma  7 cg_tol
//	8 inner_iter  9 outer_iter  10 cg_max_iter
type Params struct {
	Alpha, Beta, GammaS, GammaT, Eps, EpsW, Sigma, CGTol float64
	InnerIter, OuterIter, CGMaxIter                      int
}

// DefaultParams returns the default params vector (the paper's values, ε_w = 0.01).
func DefaultParams() []float64 {
	return []float64{1e-3, 1e-4, 1.5, 0.5, 1e-2, 1e-2, 1e-4, 1e-6, 20, 4, 2000}
}

// Method implements method.Method with a single backend "go".
type Method struct{}

var _ method.Method = Method{}

func (Method) Name() string               { return "star2020" }
func (Method) NumParams() int             { return 11 }
func (Method) HistoryNames() []string     { return retinex.HistoryNames }
func (Method) Backends() []string         { return []string{"go"} }
func (m Method) Available(b string) error { return method.CheckBackend(m, b) }

func parse(m Method, v []float64) (Params, error) {
	if err := method.ValidateParams(m, v); err != nil {
		return Params{}, err
	}
	p := Params{Alpha: v[0], Beta: v[1], GammaS: v[2], GammaT: v[3], Eps: v[4], EpsW: v[5], Sigma: v[6], CGTol: v[7]}
	if err := method.FirstError(method.NonNegative("alpha", p.Alpha), method.NonNegative("beta", p.Beta),
		method.Positive("gamma_s", p.GammaS), method.Positive("gamma_t", p.GammaT), method.NonNegative("eps", p.Eps),
		method.Positive("eps_w", p.EpsW), method.Positive("sigma", p.Sigma), method.Positive("cg_tol", p.CGTol)); err != nil {
		return p, err
	}
	var err error
	for _, f := range []struct {
		dst  *int
		name string
		v    float64
	}{{&p.InnerIter, "inner_iter", v[8]}, {&p.OuterIter, "outer_iter", v[9]}, {&p.CGMaxIter, "cg_max_iter", v[10]}} {
		if *f.dst, err = method.IntParam(f.name, f.v, 1); err != nil {
			return p, err
		}
	}
	return p, nil
}

// weights writes dst = scale / (|box3(D u)|^gamma + epsW)², D = Dx or Dy (Eq. 9, squared by Eq. 13).
func weights(dst, du, box, u []float64, h, w int, dy bool, gamma, epsW, scale float64, workers int) {
	if dy {
		imgops.DY(du, u, h, w, workers)
	} else {
		imgops.DX(du, u, h, w, workers)
	}
	imgops.Box3(box, du, h, w, workers)
	par.For(h, workers, 8, func(y0, y1 int) {
		for i := y0 * w; i < y1*w; i++ {
			s := 1 / (math.Pow(math.Abs(box[i]), gamma) + epsW)
			dst[i] = scale * (s * s)
		}
	})
}

func (m Method) Decompose(img []float64, h, w int, params []float64, backend string, workers int) (*method.Result, error) {
	if err := m.Available(backend); err != nil {
		return nil, err
	}
	p, err := parse(m, params)
	if err != nil {
		return nil, err
	}
	if err := method.ValidateImage(img, h, w); err != nil {
		return nil, err
	}
	workers = method.Workers(workers)
	n := h * w
	v, l, r := make([]float64, n), make([]float64, n), make([]float64, n)
	imgops.ValueChannel(v, img)
	for i, x := range v {
		l[i], r[i] = math.Sqrt(x), math.Sqrt(x)
	}
	du, box, rhs := make([]float64, n), make([]float64, n), make([]float64, n)
	opL := &imgops.WeightedLaplacian{H: h, W: w, A: make([]float64, n), WX: make([]float64, n), WY: make([]float64, n)}
	opR := &imgops.WeightedLaplacian{H: h, W: w, A: make([]float64, n), WX: make([]float64, n), WY: make([]float64, n)}
	pcg := imgops.NewPCG(h, w, workers)
	loop := retinex.NewLoop(n)
	hist := method.NewHistory(2, p.InnerIter*p.OuterIter)
	square := func(a, b, x []float64) { // a = x², b = x⊙v
		par.For(h, workers, 8, func(y0, y1 int) {
			for i := y0 * w; i < y1*w; i++ {
				a[i], b[i] = x[i]*x[i], x[i]*v[i]
			}
		})
	}
	step := func() {
		square(opL.A, rhs, r)
		pcg.Solve(opL, rhs, l, p.CGTol, p.CGMaxIter)
		retinex.Floor(l, p.Sigma)
		square(opR.A, rhs, l)
		pcg.Solve(opR, rhs, r, p.CGTol, p.CGMaxIter)
	}
	converged := false
	for o := 0; o < p.OuterIter; o++ {
		weights(opL.WX, du, box, l, h, w, false, p.GammaS, p.EpsW, p.Alpha, workers)
		weights(opL.WY, du, box, l, h, w, true, p.GammaS, p.EpsW, p.Alpha, workers)
		weights(opR.WX, du, box, r, h, w, false, p.GammaT, p.EpsW, p.Beta, workers)
		weights(opR.WY, du, box, r, h, w, true, p.GammaT, p.EpsW, p.Beta, workers)
		converged = loop.Run(l, r, step, p.InnerIter, p.Eps, &hist)
	}
	return retinex.RGBResult(img, v, l, r, p.Sigma, converged, hist, workers), nil
}

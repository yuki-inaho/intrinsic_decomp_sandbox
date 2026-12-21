// Package jiep2017 implements JieP: A Joint Intrinsic-Extrinsic Prior Model for Retinex
// (Cai et al., ICCV 2017) from the paper's equations (Eqs. 1-3, 12, 13):
//
//	E = ||L⊙R − O||² + α E_s(L) + β E_t(R) + λ||L − B||²,   O = V = max_c I, B = max3(V)
//	L = (diag(R²) + α Σ D_dᵀ U_d D_d + λ)⁻¹ (R⊙O + λB)
//	R = (diag(L²) + β Σ D_dᵀ V_d D_d)⁻¹ (L⊙O)
//
// with the IRLS weights u_d = 1/((|∇_d L| + ε_w)(|box3(∇_d L)| + ε_w)) (shape prior,
// a reconstruction, see docs/algorithm.md) and v_d = 1/(|∇_d R| + ε_w) (texture prior).
// L₀ = O, R₀ = 1, at most MaxIter iterations, stopped when the relative change of L or R
// is ≤ ε. The NumPy reference is src/intrinsic_decomp/methods/jiep2017.py.
package jiep2017

import (
	"math"

	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/imgops"
	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/method"
	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/methods/internal/retinex"
	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/par"
)

// Params, in the order of the params vector (9 values):
//
//	0 alpha  1 beta  2 lam  3 eps  4 eps_w  5 sigma  6 cg_tol  7 max_iter  8 cg_max_iter
type Params struct {
	Alpha, Beta, Lam, Eps, EpsW, Sigma, CGTol float64
	MaxIter, CGMaxIter                        int
}

// DefaultParams returns the default params vector (the paper's values, ε_w = 0.01).
func DefaultParams() []float64 { return []float64{1e-3, 1e-4, 0.25, 1e-2, 1e-2, 1e-4, 1e-6, 20, 2000} }

// Method implements method.Method with a single backend "go".
type Method struct{}

var _ method.Method = Method{}

func (Method) Name() string               { return "jiep2017" }
func (Method) NumParams() int             { return 9 }
func (Method) HistoryNames() []string     { return retinex.HistoryNames }
func (Method) Backends() []string         { return []string{"go"} }
func (m Method) Available(b string) error { return method.CheckBackend(m, b) }

func parse(m Method, v []float64) (Params, error) {
	if err := method.ValidateParams(m, v); err != nil {
		return Params{}, err
	}
	p := Params{Alpha: v[0], Beta: v[1], Lam: v[2], Eps: v[3], EpsW: v[4], Sigma: v[5], CGTol: v[6]}
	err := method.FirstError(method.NonNegative("alpha", p.Alpha), method.NonNegative("beta", p.Beta),
		method.NonNegative("lam", p.Lam), method.NonNegative("eps", p.Eps), method.Positive("eps_w", p.EpsW),
		method.Positive("sigma", p.Sigma), method.Positive("cg_tol", p.CGTol))
	if err != nil {
		return p, err
	}
	if p.MaxIter, err = method.IntParam("max_iter", v[7], 1); err != nil {
		return p, err
	}
	p.CGMaxIter, err = method.IntParam("cg_max_iter", v[8], 1)
	return p, err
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
	v, b, l, r := make([]float64, n), make([]float64, n), make([]float64, n), make([]float64, n)
	imgops.ValueChannel(v, img)
	imgops.Max3(b, v, h, w, workers)
	copy(l, v)
	for i := range r {
		r[i] = 1
	}
	g, box, rhs := make([]float64, n), make([]float64, n), make([]float64, n)
	op := &imgops.WeightedLaplacian{H: h, W: w, A: make([]float64, n), WX: make([]float64, n), WY: make([]float64, n)}
	pcg := imgops.NewPCG(h, w, workers)
	each := func(body func(i int)) {
		par.For(h, workers, 8, func(y0, y1 int) {
			for i := y0 * w; i < y1*w; i++ {
				body(i)
			}
		})
	}
	// shape weights u_d from the current L (dst = α / ((|g|+ε_w)(|box3 g|+ε_w)))
	shape := func(dst []float64, dy bool) {
		if dy {
			imgops.DY(g, l, h, w, workers)
		} else {
			imgops.DX(g, l, h, w, workers)
		}
		imgops.Box3(box, g, h, w, workers)
		each(func(i int) { dst[i] = p.Alpha * (1 / ((math.Abs(g[i]) + p.EpsW) * (math.Abs(box[i]) + p.EpsW))) })
	}
	// texture weights v_d from the current R (dst = β / (|∇R| + ε_w))
	texture := func(dst []float64, dy bool) {
		if dy {
			imgops.DY(g, r, h, w, workers)
		} else {
			imgops.DX(g, r, h, w, workers)
		}
		each(func(i int) { dst[i] = p.Beta / (math.Abs(g[i]) + p.EpsW) })
	}
	step := func() {
		shape(op.WX, false)
		shape(op.WY, true)
		each(func(i int) { op.A[i], rhs[i] = r[i]*r[i]+p.Lam, r[i]*v[i]+p.Lam*b[i] })
		pcg.Solve(op, rhs, l, p.CGTol, p.CGMaxIter)
		retinex.Floor(l, p.Sigma)
		texture(op.WX, false)
		texture(op.WY, true)
		each(func(i int) { op.A[i], rhs[i] = l[i]*l[i], l[i]*v[i] })
		pcg.Solve(op, rhs, r, p.CGTol, p.CGMaxIter)
	}
	hist := method.NewHistory(2, p.MaxIter)
	converged := retinex.NewLoop(n).Run(l, r, step, p.MaxIter, p.Eps, &hist)
	return retinex.RGBResult(img, v, l, r, p.Sigma, converged, hist, workers), nil
}

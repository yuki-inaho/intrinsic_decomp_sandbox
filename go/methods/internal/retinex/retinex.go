// Package retinex has the parts shared by the methods that decompose the HSV value
// channel V = max_c I into illumination L and reflectance R (star2020, jiep2017):
// the alternating-update loop with its stopping rule and history, and the RGB output.
// src/intrinsic_decomp/methods/_retinex.py is the NumPy counterpart.
package retinex

import (
	"math"

	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/method"
)

// HistoryNames are the history columns of both methods.
var HistoryNames = []string{"rel_l", "rel_r"}

// RelChange is ||a - b|| / ||b|| (or ||a - b|| when b is all zero).
func RelChange(a, b []float64) float64 {
	var num, den float64
	for i := range a {
		d := a[i] - b[i]
		num += d * d
		den += b[i] * b[i]
	}
	if den > 0 {
		return math.Sqrt(num / den)
	}
	return math.Sqrt(num)
}

// Loop runs alternating updates of (L, R) in place.
type Loop struct{ lPrev, rPrev []float64 }

// NewLoop allocates the buffers for n pixels.
func NewLoop(n int) *Loop { return &Loop{make([]float64, n), make([]float64, n)} }

// Run calls step (which updates l and r in place) until the relative change of L or of
// R is ≤ eps (both papers stop on either) or maxIter steps; it appends (rel_L, rel_R)
// to hist after every step and reports whether it stopped by eps.
func (lp *Loop) Run(l, r []float64, step func(), maxIter int, eps float64, hist *method.History) bool {
	for k := 0; k < maxIter; k++ {
		copy(lp.lPrev, l)
		copy(lp.rPrev, r)
		step()
		rl, rr := RelChange(l, lp.lPrev), RelChange(r, lp.rPrev)
		hist.Append(rl, rr)
		if rl <= eps || rr <= eps {
			return true
		}
	}
	return false
}

// RGBResult builds the method result: R_rgb = I ⊙ R_v / (V + σ) (only V is replaced, so
// hue and saturation are kept) and S = L.
func RGBResult(img, v, l, rv []float64, sigma float64, converged bool, hist method.History, workers int) *method.Result {
	n := len(v)
	out := make([]float64, 3*n)
	for i := 0; i < n; i++ {
		f := rv[i] / (v[i] + sigma)
		out[3*i], out[3*i+1], out[3*i+2] = img[3*i]*f, img[3*i+1]*f, img[3*i+2]*f
	}
	return &method.Result{R: out, S: append([]float64(nil), l...), Iterations: hist.Len(), Converged: converged,
		History: hist, Workers: workers}
}

// Floor sets every value below lo to lo.
func Floor(u []float64, lo float64) {
	for i, x := range u {
		if x < lo {
			u[i] = lo
		}
	}
}

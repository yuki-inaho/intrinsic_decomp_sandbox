// Package imgops has the image operators shared by the Retinex-type methods (star2020,
// jiep2017): forward differences with Neumann boundaries and their adjoints, 3×3 box
// mean and max filters, the HSV value channel, and a parallel preconditioned conjugate
// gradient solver for the weighted screened Laplacian
//
//	A x = a⊙x + Dxᵀ(wx⊙Dx x) + Dyᵀ(wy⊙Dy x)
//
// Planes are H×W, row-major, float64. Every function splits rows across `workers`
// goroutines; reductions are summed per row and then over rows in a fixed order, so
// results do not depend on the number of workers. src/intrinsic_decomp/ops.py has the
// same operators in NumPy.
package imgops

import (
	"math"

	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/par"
)

const grain = 8 // rows per goroutine at least

func rows(h, workers int, body func(y0, y1 int)) { par.For(h, workers, grain, body) }

// DX writes the forward difference along x: dst[y,x] = u[y,x+1] - u[y,x], 0 in the last column.
func DX(dst, u []float64, h, w, workers int) {
	rows(h, workers, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			r := u[y*w : (y+1)*w]
			d := dst[y*w : (y+1)*w]
			for x := 0; x < w-1; x++ {
				d[x] = r[x+1] - r[x]
			}
			d[w-1] = 0
		}
	})
}

// DY writes the forward difference along y, 0 in the last row.
func DY(dst, u []float64, h, w, workers int) {
	rows(h, workers, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			d := dst[y*w : (y+1)*w]
			if y == h-1 {
				clear(d)
				continue
			}
			a, b := u[y*w:(y+1)*w], u[(y+1)*w:(y+2)*w]
			for x := range d {
				d[x] = b[x] - a[x]
			}
		}
	})
}

// DXT is the adjoint of DX: dst[y,x] = p[y,x-1]·[x ≥ 1] - p[y,x]·[x ≤ W-2].
func DXT(dst, p []float64, h, w, workers int) {
	rows(h, workers, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			q := p[y*w : (y+1)*w]
			d := dst[y*w : (y+1)*w]
			for x := 0; x < w; x++ {
				v := 0.0
				if x >= 1 {
					v += q[x-1]
				}
				if x <= w-2 {
					v -= q[x]
				}
				d[x] = v
			}
		}
	})
}

// DYT is the adjoint of DY.
func DYT(dst, p []float64, h, w, workers int) {
	rows(h, workers, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			d := dst[y*w : (y+1)*w]
			for x := 0; x < w; x++ {
				v := 0.0
				if y >= 1 {
					v += p[(y-1)*w+x]
				}
				if y <= h-2 {
					v -= p[y*w+x]
				}
				d[x] = v
			}
		}
	})
}

func clampi(v, lo, hi int) int { return min(max(v, lo), hi) }

// Box3 writes the 3×3 mean with replicated edges.
func Box3(dst, u []float64, h, w, workers int) {
	rows(h, workers, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			for x := 0; x < w; x++ {
				s := 0.0
				for dy := -1; dy <= 1; dy++ {
					r := u[clampi(y+dy, 0, h-1)*w:]
					s += r[clampi(x-1, 0, w-1)] + r[x] + r[clampi(x+1, 0, w-1)]
				}
				dst[y*w+x] = s / 9
			}
		}
	})
}

// Max3 writes the 3×3 maximum with replicated edges.
func Max3(dst, u []float64, h, w, workers int) {
	rows(h, workers, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			for x := 0; x < w; x++ {
				m := math.Inf(-1)
				for dy := -1; dy <= 1; dy++ {
					r := u[clampi(y+dy, 0, h-1)*w:]
					m = max(m, r[clampi(x-1, 0, w-1)], r[x], r[clampi(x+1, 0, w-1)])
				}
				dst[y*w+x] = m
			}
		}
	})
}

// ValueChannel writes V = max over R, G, B of an interleaved RGB image (HSV value).
func ValueChannel(dst, img []float64) {
	for i := range dst {
		dst[i] = max(img[3*i], img[3*i+1], img[3*i+2])
	}
}

// WeightedLaplacian is A = diag(A) + Dxᵀ diag(WX) Dx + Dyᵀ diag(WY) Dy. The last
// column of WX and the last row of WY are never used (Neumann boundary).
type WeightedLaplacian struct {
	H, W      int
	A, WX, WY []float64
}

// Apply writes dst = A x (dst and x must not alias). Fused stencil, no temporaries.
func (op *WeightedLaplacian) Apply(dst, x []float64, workers int) {
	h, w := op.H, op.W
	rows(h, workers, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			for xx := 0; xx < w; xx++ {
				i := y*w + xx
				c := x[i]
				v := op.A[i] * c
				if xx >= 1 {
					v += op.WX[i-1] * (c - x[i-1])
				}
				if xx <= w-2 {
					v += op.WX[i] * (c - x[i+1])
				}
				if y >= 1 {
					v += op.WY[i-w] * (c - x[i-w])
				}
				if y <= h-2 {
					v += op.WY[i] * (c - x[i+w])
				}
				dst[i] = v
			}
		}
	})
}

// Diagonal writes the diagonal of A (the Jacobi preconditioner).
func (op *WeightedLaplacian) Diagonal(dst []float64) {
	h, w := op.H, op.W
	for y := 0; y < h; y++ {
		for xx := 0; xx < w; xx++ {
			i := y*w + xx
			v := op.A[i]
			if xx >= 1 {
				v += op.WX[i-1]
			}
			if xx <= w-2 {
				v += op.WX[i]
			}
			if y >= 1 {
				v += op.WY[i-w]
			}
			if y <= h-2 {
				v += op.WY[i]
			}
			dst[i] = v
		}
	}
}

// PCG holds the work buffers of the Jacobi-preconditioned conjugate gradient solver.
type PCG struct {
	h, w, workers        int
	r, z, p, ap, invDiag []float64
	rowA, rowB           []float64 // per-row partial sums (deterministic reductions)
}

// NewPCG allocates a solver for H×W planes.
func NewPCG(h, w, workers int) *PCG {
	n := h * w
	return &PCG{h: h, w: w, workers: workers, r: make([]float64, n), z: make([]float64, n), p: make([]float64, n),
		ap: make([]float64, n), invDiag: make([]float64, n), rowA: make([]float64, h), rowB: make([]float64, h)}
}

func (s *PCG) sumRows(v []float64) float64 {
	t := 0.0
	for _, x := range v {
		t += x
	}
	return t
}

// dot2 returns (Σ a⊙b, Σ c⊙d) with per-row partial sums.
func (s *PCG) dot2(a, b, c, d []float64) (float64, float64) {
	w := s.w
	rows(s.h, s.workers, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			var u, v float64
			for i := y * w; i < (y+1)*w; i++ {
				u += a[i] * b[i]
				v += c[i] * d[i]
			}
			s.rowA[y], s.rowB[y] = u, v
		}
	})
	return s.sumRows(s.rowA), s.sumRows(s.rowB)
}

// Solve overwrites x (the initial guess on entry) with the solution of A x = b and
// returns the number of iterations. It stops when ||b - A x|| ≤ tol·||b|| or after
// maxIter iterations. For b = 0 it sets x = 0 and returns 0.
func (s *PCG) Solve(op *WeightedLaplacian, b, x []float64, tol float64, maxIter int) int {
	op.Diagonal(s.invDiag)
	for i, d := range s.invDiag {
		s.invDiag[i] = 1 / d
	}
	bb, _ := s.dot2(b, b, b, b)
	if bb == 0 {
		clear(x)
		return 0
	}
	stop := tol * tol * bb
	op.Apply(s.ap, x, s.workers)
	w := s.w
	rows(s.h, s.workers, func(y0, y1 int) {
		for i := y0 * w; i < y1*w; i++ {
			s.r[i] = b[i] - s.ap[i]
			s.z[i] = s.r[i] * s.invDiag[i]
			s.p[i] = s.z[i]
		}
	})
	rz, rr := s.dot2(s.r, s.z, s.r, s.r)
	k := 0
	for ; k < maxIter && rr > stop; k++ {
		op.Apply(s.ap, s.p, s.workers)
		pap, _ := s.dot2(s.p, s.ap, s.p, s.ap)
		alpha := rz / pap
		rows(s.h, s.workers, func(y0, y1 int) {
			for y := y0; y < y1; y++ {
				var u, v float64
				for i := y * w; i < (y+1)*w; i++ {
					x[i] += alpha * s.p[i]
					s.r[i] -= alpha * s.ap[i]
					s.z[i] = s.r[i] * s.invDiag[i]
					u += s.r[i] * s.z[i]
					v += s.r[i] * s.r[i]
				}
				s.rowA[y], s.rowB[y] = u, v
			}
		})
		rzNew := s.sumRows(s.rowA)
		rr = s.sumRows(s.rowB)
		beta := rzNew / rz
		rz = rzNew
		rows(s.h, s.workers, func(y0, y1 int) {
			for i := y0 * w; i < y1*w; i++ {
				s.p[i] = s.z[i] + beta*s.p[i]
			}
		})
	}
	return k
}

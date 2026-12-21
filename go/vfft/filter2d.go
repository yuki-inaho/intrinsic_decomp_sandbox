package vfft

import (
	"fmt"
	"math"

	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/par"
)

const tileSize = 32

// Transpose writes the w×h transpose of the h×w row-major array src into dst,
// tile by tile, splitting the tile rows of src across `workers` goroutines.
func Transpose[T Float](dst, src []T, h, w, workers int) {
	if len(src) < h*w || len(dst) < h*w {
		panic(fmt.Sprintf("vfft: transpose buffers too small for %dx%d", h, w))
	}
	tilesY := (h + tileSize - 1) / tileSize
	par.For(tilesY, workers, 1, func(lo, hi int) {
		for ty := lo; ty < hi; ty++ {
			y0, y1 := ty*tileSize, min((ty+1)*tileSize, h)
			for x0 := 0; x0 < w; x0 += tileSize {
				x1 := min(x0+tileSize, w)
				for y := y0; y < y1; y++ {
					row := src[y*w : y*w+w]
					for x := x0; x < x1; x++ {
						dst[x*h+y] = row[x]
					}
				}
			}
		}
	})
}

// Filter2D solves the screened-Poisson-type system (a + b*L) x = f on a periodic H×W
// grid by FFT, where L is the eigenvalue of the forward-difference gradient energy,
// L(u, v) = (2 - 2cos(2πu/H)) + (2 - 2cos(2πv/W)) = |F(∇y)|² + |F(∇x)|²:
// x = F^-1( F(f) / (a + b*L) ). The multiplier is real and even, so two real images
// packed as the real and imaginary planes are solved at once:
// F^-1(K F(f1 + i f2)) = (K*f1) + i (K*f2).
type Filter2D[T Float] struct {
	H, W, workers int
	colF, colI    *Plan[T] // length H, W lanes
	rowF, rowI    *Plan[T] // length W, H lanes (transposed layout)
	lap           []T      // L(u, v) in transposed W×H layout
	tr, ti        []T
	workCol       *Work[T]
	workRow       *Work[T]
}

// LaplacianEigen returns L(u, v) for an H×W periodic grid (u vertical, v horizontal).
func LaplacianEigen(h, w, u, v int) float64 {
	return (2 - 2*math.Cos(2*math.Pi*float64(u)/float64(h))) + (2 - 2*math.Cos(2*math.Pi*float64(v)/float64(w)))
}

// NewFilter2D precomputes plans, L(u, v) and scratch buffers. A Filter2D is not safe
// for concurrent Apply calls (it owns its scratch buffers).
func NewFilter2D[T Float](h, w int, kern Kernels[T], workers int) *Filter2D[T] {
	if h < 1 || w < 1 {
		panic(fmt.Sprintf("vfft: invalid filter size %dx%d", h, w))
	}
	f := &Filter2D[T]{H: h, W: w, workers: max(workers, 1)}
	f.colF, f.colI = NewPlan[T](h, false, kern), NewPlan[T](h, true, kern)
	f.rowF, f.rowI = NewPlan[T](w, false, kern), NewPlan[T](w, true, kern)
	f.lap = make([]T, h*w)
	for v := 0; v < w; v++ {
		for u := 0; u < h; u++ {
			f.lap[v*h+u] = T(LaplacianEigen(h, w, u, v))
		}
	}
	f.tr, f.ti = make([]T, h*w), make([]T, h*w)
	f.workCol = NewWork[T](f.colF.WorkLen(w))
	f.workRow = NewWork[T](f.rowF.WorkLen(h))
	return f
}

// laneGrain keeps each goroutine's lane run long enough for the vector kernels.
const laneGrain = 32

// LaneBlock is the number of lanes transformed through all FFT stages at a time. A
// block of n rows × LaneBlock lanes (both planes and the work planes) stays in the
// L2 cache, so the log(n) stages do not stream the whole image from memory each time.
var LaneBlock = 32

func (f *Filter2D[T]) transform(p *Plan[T], re, im []T, lanes int, work *Work[T]) {
	par.For(lanes, f.workers, laneGrain, func(lo, hi int) {
		for b := lo; b < hi; b += LaneBlock {
			p.Transform(re, im, lanes, b, min(b+LaneBlock, hi), work)
		}
	})
}

// Apply solves (a + b*L) x = f in place for the packed H×W planes (re, im). With
// zeroDC the mean (u = v = 0 component) of the result is set to 0 instead, which lets
// callers solve with a = 0 or handle the mean themselves.
func (f *Filter2D[T]) Apply(re, im []T, a, b float64, zeroDC bool) {
	h, w := f.H, f.W
	if len(re) < h*w || len(im) < h*w {
		panic("vfft: Filter2D.Apply planes too small")
	}
	f.transform(f.colF, re, im, w, f.workCol)
	Transpose(f.tr, re, h, w, f.workers)
	Transpose(f.ti, im, h, w, f.workers)
	f.transform(f.rowF, f.tr, f.ti, h, f.workRow)
	scale := 1 / float64(h*w)
	ta, tb := T(a/scale), T(b/scale) // multiplier 1/((a + b*L)/scale)
	par.For(h*w, f.workers, 4096, func(lo, hi int) {
		lap, tr, ti := f.lap[lo:hi], f.tr[lo:hi], f.ti[lo:hi]
		for i := range lap {
			m := 1 / (ta + tb*lap[i])
			tr[i] *= m
			ti[i] *= m
		}
	})
	if zeroDC { // index 0 of the transposed spectrum is (u, v) = (0, 0)
		f.tr[0], f.ti[0] = 0, 0
	}
	f.transform(f.rowI, f.tr, f.ti, h, f.workRow)
	Transpose(re, f.tr, w, h, f.workers)
	Transpose(im, f.ti, w, h, f.workers)
	f.transform(f.colI, re, im, w, f.workCol)
}

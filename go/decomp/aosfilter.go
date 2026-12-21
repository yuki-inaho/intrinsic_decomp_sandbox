package decomp

import (
	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/fft"
	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/par"
	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/vfft"
)

// aosFilter is the straightforward screened-Poisson solve used by go-naive and
// go-parallel: one real plane at a time is copied into a complex128 array, row FFTs,
// column FFTs (gathered into a buffer), division by a + b·L, and the inverse.
type aosFilter struct {
	h, w, workers int
	rowPlan       *fft.Plan
	colPlan       *fft.Plan
	lap           []float64 // L(u, v), row-major H×W
	z             []complex128
}

func newAOSFilter(h, w, workers int) *aosFilter {
	f := &aosFilter{h: h, w: w, workers: workers, rowPlan: fft.NewPlan(w), colPlan: fft.NewPlan(h),
		lap: make([]float64, h*w), z: make([]complex128, h*w)}
	for u := 0; u < h; u++ {
		for v := 0; v < w; v++ {
			f.lap[u*w+v] = vfft.LaplacianEigen(h, w, u, v)
		}
	}
	return f
}

func (f *aosFilter) rows(inverse bool) {
	par.For(f.h, f.workers, 8, func(lo, hi int) {
		work := make([]complex128, f.rowPlan.WorkLen())
		for y := lo; y < hi; y++ {
			row := f.z[y*f.w : (y+1)*f.w]
			if inverse {
				f.rowPlan.Inverse(row, work)
			} else {
				f.rowPlan.Forward(row, work)
			}
		}
	})
}

func (f *aosFilter) cols(inverse bool) {
	par.For(f.w, f.workers, 8, func(lo, hi int) {
		work := make([]complex128, f.colPlan.WorkLen())
		col := make([]complex128, f.h)
		for x := lo; x < hi; x++ {
			for y := 0; y < f.h; y++ {
				col[y] = f.z[y*f.w+x]
			}
			if inverse {
				f.colPlan.Inverse(col, work)
			} else {
				f.colPlan.Forward(col, work)
			}
			for y := 0; y < f.h; y++ {
				f.z[y*f.w+x] = col[y]
			}
		}
	})
}

// solve replaces plane by F^-1(F(plane) / (a + b·L)); with zeroDC the mean of the
// result is set to 0 (see vfft.Filter2D.Apply).
func (f *aosFilter) solve(plane []float64, a, b float64, zeroDC bool) {
	for i, v := range plane {
		f.z[i] = complex(v, 0)
	}
	f.rows(false)
	f.cols(false)
	scale := float64(f.h * f.w)
	par.For(len(f.z), f.workers, 4096, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			f.z[i] /= complex((a+b*f.lap[i])*scale, 0)
		}
	})
	if zeroDC {
		f.z[0] = 0
	}
	f.cols(true)
	f.rows(true)
	for i := range plane {
		plane[i] = real(f.z[i])
	}
}

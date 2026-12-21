package vfft

import (
	"fmt"
	"math"
	"testing"

	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/fft"
	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/simd"
)

// screenedSpectrum is 1/(a + b*L) written out independently of LaplacianEigen.
func screenedSpectrum(h, w int, a, b float64) func(u, v int) float64 {
	return func(u, v int) float64 {
		ex := 2 - 2*math.Cos(2*math.Pi*float64(v)/float64(w))
		ey := 2 - 2*math.Cos(2*math.Pi*float64(u)/float64(h))
		return 1 / (a + b*(ex+ey))
	}
}

// filterDirect applies the spectrum to a + i b with complex128 2D FFTs from package fft.
func filterDirect(a, b []float64, h, w int, spec func(u, v int) float64) ([]float64, []float64) {
	z := make([]complex128, h*w)
	for i := range z {
		z[i] = complex(a[i], b[i])
	}
	pr, pc := fft.NewPlan(w), fft.NewPlan(h)
	wr, wc := make([]complex128, pr.WorkLen()), make([]complex128, pc.WorkLen())
	col := make([]complex128, h)
	pass := func(inverse bool) {
		for y := 0; y < h; y++ {
			if inverse {
				pr.Inverse(z[y*w:(y+1)*w], wr)
			} else {
				pr.Forward(z[y*w:(y+1)*w], wr)
			}
		}
		for x := 0; x < w; x++ {
			for y := 0; y < h; y++ {
				col[y] = z[y*w+x]
			}
			if inverse {
				pc.Inverse(col, wc)
			} else {
				pc.Forward(col, wc)
			}
			for y := 0; y < h; y++ {
				z[y*w+x] = col[y]
			}
		}
	}
	pass(false)
	for u := 0; u < h; u++ {
		for v := 0; v < w; v++ {
			z[u*w+v] *= complex(spec(u, v)/float64(h*w), 0)
		}
	}
	pass(true)
	ra, rb := make([]float64, h*w), make([]float64, h*w)
	for i, c := range z {
		ra[i], rb[i] = real(c), imag(c)
	}
	return ra, rb
}

func filterCase[T Float](t *testing.T, name string, k Kernels[T], conv func([]float64) []T, tol float64) {
	for _, sz := range [][2]int{{64, 64}, {48, 80}, {97, 61}, {480, 640}} {
		h, w := sz[0], sz[1]
		for _, workers := range []int{1, 3} {
			a, b := randPlanes(h*w, int64(h+w))
			wa, wb := filterDirect(a, b, h, w, screenedSpectrum(h, w, 1.3, 0.7))
			f := NewFilter2D[T](h, w, k, workers)
			ga, gb := conv(a), conv(b)
			f.Apply(ga, gb, 1.3, 0.7, false)
			if e := maxErr(ga, gb, wa, wb); e > tol {
				t.Errorf("%s %dx%d workers=%d: max error %g", name, h, w, workers, e)
			}
		}
	}
}

func TestFilter2DGeneric64(t *testing.T) {
	filterCase[float64](t, "generic64", simd.GenericKernels[float64](), ident, 1e-11)
}

func TestFilter2DGeneric32(t *testing.T) {
	filterCase[float32](t, "generic32", simd.GenericKernels[float32](), to32, 2e-5)
}

func TestFilter2DAVX2(t *testing.T) {
	if !simd.HasAVX2() {
		t.Skip("CPU lacks AVX2+FMA")
	}
	filterCase[float32](t, "avx2", simd.AVX2Kernels(), to32, 2e-5)
}

func TestFilter2DAVX512(t *testing.T) {
	if !simd.HasAVX512() {
		t.Skip("CPU lacks AVX-512F")
	}
	filterCase[float32](t, "avx512", simd.AVX512Kernels(), to32, 2e-5)
}

func TestTranspose(t *testing.T) {
	for _, sz := range [][2]int{{1, 1}, {3, 70}, {65, 33}, {128, 96}} {
		h, w := sz[0], sz[1]
		src := make([]float64, h*w)
		for i := range src {
			src[i] = float64(i)
		}
		dst := make([]float64, h*w)
		Transpose(dst, src, h, w, 2)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				if dst[x*h+y] != src[y*w+x] {
					t.Fatalf("%dx%d: mismatch at (%d,%d)", h, w, y, x)
				}
			}
		}
	}
}

func benchFilter[T Float](b *testing.B, k Kernels[T], workers int) {
	h, w := 480, 640
	f := NewFilter2D[T](h, w, k, workers)
	re, im := make([]T, h*w), make([]T, h*w)
	for i := range re {
		re[i] = T(i % 7)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		f.Apply(re, im, 1, 0.7, false)
	}
}

func BenchmarkFilter2D480x640Generic64W4(b *testing.B) {
	benchFilter[float64](b, simd.GenericKernels[float64](), 4)
}
func BenchmarkFilter2D480x640Generic32W4(b *testing.B) {
	benchFilter[float32](b, simd.GenericKernels[float32](), 4)
}
func BenchmarkFilter2D480x640AVX2W4(b *testing.B)   { benchFilter[float32](b, simd.AVX2Kernels(), 4) }
func BenchmarkFilter2D480x640AVX512W4(b *testing.B) { benchFilter[float32](b, simd.AVX512Kernels(), 4) }
func BenchmarkFilter2D480x640AVX512W1(b *testing.B) { benchFilter[float32](b, simd.AVX512Kernels(), 1) }

func TestFilter2DZeroDC(t *testing.T) {
	h, w := 24, 36
	a, b := randPlanes(h*w, 3)
	wa, wb := filterDirect(a, b, h, w, func(u, v int) float64 {
		if u == 0 && v == 0 {
			return 0
		}
		return 1 / (0 + 2*LaplacianEigen(h, w, u, v))
	})
	f := NewFilter2D[float64](h, w, simd.GenericKernels[float64](), 2)
	ga, gb := ident(a), ident(b)
	f.Apply(ga, gb, 0, 2, true)
	if e := maxErr(ga, gb, wa, wb); e > 1e-11 {
		t.Fatalf("zero-DC solve error %g", e)
	}
}
func BenchmarkFilter2D480x640AVX2W1(b *testing.B) { benchFilter[float32](b, simd.AVX2Kernels(), 1) }
func BenchmarkFilter2D480x640AVX2W2(b *testing.B) { benchFilter[float32](b, simd.AVX2Kernels(), 2) }

// Cache blocking ablation: lanes per block through all FFT stages (math.MaxInt32 = no blocking).
func BenchmarkFilter2DLaneBlockAVX2W4(b *testing.B) {
	if !simd.HasAVX2() {
		b.Skip("CPU lacks AVX2+FMA")
	}
	saved := LaneBlock
	defer func() { LaneBlock = saved }()
	for _, lb := range []int{16, 32, 64, 128, math.MaxInt32} {
		b.Run(fmt.Sprintf("block=%d", lb), func(b *testing.B) {
			LaneBlock = lb
			benchFilter[float32](b, simd.AVX2Kernels(), 4)
		})
	}
}

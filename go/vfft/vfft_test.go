package vfft

import (
	"math"
	"math/cmplx"
	"math/rand"
	"testing"

	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/fft"
	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/simd"
)

var sizes = []int{1, 2, 3, 5, 8, 12, 16, 60, 64, 97, 100, 128, 243, 427, 480, 640}
var laneCounts = []int{1, 3, 17, 40}

// expected computes per-lane complex128 FFTs with package fft.
func expected(re, im []float64, n, lanes int, inverse bool) ([]float64, []float64) {
	p := fft.NewPlan(n)
	work := make([]complex128, p.WorkLen())
	or, oi := make([]float64, n*lanes), make([]float64, n*lanes)
	col := make([]complex128, n)
	for l := 0; l < lanes; l++ {
		for k := 0; k < n; k++ {
			col[k] = complex(re[k*lanes+l], im[k*lanes+l])
		}
		if inverse {
			p.Inverse(col, work)
		} else {
			p.Forward(col, work)
		}
		for k := 0; k < n; k++ {
			or[k*lanes+l], oi[k*lanes+l] = real(col[k]), imag(col[k])
		}
	}
	return or, oi
}

func randPlanes(n int, seed int64) ([]float64, []float64) {
	r := rand.New(rand.NewSource(seed))
	a, b := make([]float64, n), make([]float64, n)
	for i := range a {
		a[i], b[i] = r.Float64()*2-1, r.Float64()*2-1
	}
	return a, b
}

func to32(x []float64) []float32 {
	y := make([]float32, len(x))
	for i, v := range x {
		y[i] = float32(v)
	}
	return y
}

func maxErr[T Float](gr, gi []T, wr, wi []float64) float64 {
	m := 0.0
	for i := range wr {
		m = math.Max(m, cmplx.Abs(complex(float64(gr[i])-wr[i], float64(gi[i])-wi[i])))
	}
	return m
}

func runCase[T Float](t *testing.T, name string, k Kernels[T], conv func([]float64) []T, tol float64) {
	for _, n := range sizes {
		for _, lanes := range laneCounts {
			for _, inverse := range []bool{false, true} {
				re, im := randPlanes(n*lanes, int64(n*1000+lanes))
				wr, wi := expected(re, im, n, lanes, inverse)
				p := NewPlan[T](n, inverse, k)
				gr, gi := conv(re), conv(im)
				work := NewWork[T](p.WorkLen(lanes))
				p.Transform(gr, gi, lanes, 0, lanes, work)
				if e := maxErr(gr, gi, wr, wi); e > tol*float64(n)*math.Log2(float64(n)+1)+tol {
					t.Errorf("%s n=%d lanes=%d inverse=%v: max error %g", name, n, lanes, inverse, e)
				}
			}
		}
	}
}

func ident(x []float64) []float64 { return append([]float64(nil), x...) }

func TestTransformGeneric64(t *testing.T) {
	runCase[float64](t, "generic64", simd.GenericKernels[float64](), ident, 1e-12)
}
func TestTransformGeneric32(t *testing.T) {
	runCase[float32](t, "generic32", simd.GenericKernels[float32](), to32, 2e-6)
}

func TestTransformAVX2(t *testing.T) {
	if !simd.HasAVX2() {
		t.Skip("CPU lacks AVX2+FMA")
	}
	runCase[float32](t, "avx2", simd.AVX2Kernels(), to32, 2e-6)
}

func TestTransformAVX512(t *testing.T) {
	if !simd.HasAVX512() {
		t.Skip("CPU lacks AVX-512F")
	}
	runCase[float32](t, "avx512", simd.AVX512Kernels(), to32, 2e-6)
}

// Transforming lane sub-ranges separately must equal transforming all lanes at once.
func TestLaneRangesIndependent(t *testing.T) {
	for _, n := range []int{60, 97} {
		lanes := 23
		re, im := randPlanes(n*lanes, 7)
		p := NewPlan[float64](n, false, simd.GenericKernels[float64]())
		ar, ai := ident(re), ident(im)
		p.Transform(ar, ai, lanes, 0, lanes, NewWork[float64](p.WorkLen(lanes)))
		br, bi := ident(re), ident(im)
		work := NewWork[float64](p.WorkLen(lanes))
		for _, rg := range [][2]int{{0, 5}, {5, 6}, {6, 23}} {
			p.Transform(br, bi, lanes, rg[0], rg[1], work)
		}
		if e := maxErr(br, bi, ar, ai); e > 1e-12 {
			t.Fatalf("n=%d: lane-range transform differs by %g", n, e)
		}
	}
}

func TestBluesteinLength(t *testing.T) {
	for n, want := range map[int]int{97: 256, 427: 1024, 11: 32} {
		if got := NewPlan[float64](n, false, simd.GenericKernels[float64]()).BluesteinLen(); got != want {
			t.Errorf("n=%d: Bluestein length %d, want %d", n, got, want)
		}
	}
	if got := NewPlan[float64](480, false, simd.GenericKernels[float64]()).BluesteinLen(); got != 0 {
		t.Errorf("n=480 should not use Bluestein, got %d", got)
	}
}

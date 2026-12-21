package simd

import (
	"math"
	"math/rand"
	"testing"
)

type bfCase struct {
	n, r, xs, ys int
}

func randSlice32(n int, r *rand.Rand) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(r.Float64()*2 - 1)
	}
	return s
}

// reference computes y_t = sum_k c[t][k] * x_k in float64 for every lane.
func reference(xr, xi []float32, xs, n, r int, coef []float32) (yr, yi [][]float64) {
	yr = make([][]float64, r)
	yi = make([][]float64, r)
	for t := 0; t < r; t++ {
		yr[t] = make([]float64, n)
		yi[t] = make([]float64, n)
		for i := 0; i < n; i++ {
			var sr, si float64
			for k := 0; k < r; k++ {
				cr, ci := float64(coef[2*(t*r+k)]), float64(coef[2*(t*r+k)+1])
				ar, ai := float64(xr[k*xs+i]), float64(xi[k*xs+i])
				sr += cr*ar - ci*ai
				si += cr*ai + ci*ar
			}
			yr[t][i], yi[t][i] = sr, si
		}
	}
	return
}

func cases() []bfCase {
	var cs []bfCase
	for _, r := range []int{1, 2, 3, 4, 5, 7} {
		for n := 0; n <= 67; n++ {
			cs = append(cs, bfCase{n: n, r: r, xs: n + 5, ys: n + 3})
		}
	}
	return cs
}

func checkKernel(t *testing.T, name string, f Butterfly32) {
	rng := rand.New(rand.NewSource(1))
	for _, c := range cases() {
		xr := randSlice32(c.r*c.xs, rng)
		xi := randSlice32(c.r*c.xs, rng)
		coef := randSlice32(2*c.r*c.r, rng)
		yr := make([]float32, c.r*c.ys)
		yi := make([]float32, c.r*c.ys)
		f(yr, yi, c.ys, xr, xi, c.xs, c.n, c.r, coef)
		wr, wi := reference(xr, xi, c.xs, c.n, c.r, coef)
		for tt := 0; tt < c.r; tt++ {
			for i := 0; i < c.n; i++ {
				if math.Abs(float64(yr[tt*c.ys+i])-wr[tt][i]) > 1e-5 || math.Abs(float64(yi[tt*c.ys+i])-wi[tt][i]) > 1e-5 {
					t.Fatalf("%s n=%d r=%d t=%d i=%d: got (%g,%g) want (%g,%g)", name, c.n, c.r, tt, i, yr[tt*c.ys+i], yi[tt*c.ys+i], wr[tt][i], wi[tt][i])
				}
			}
		}
	}
}

func TestButterflyGeneric32(t *testing.T) { checkKernel(t, "generic", ButterflyGeneric[float32]) }

func TestButterflyAVX2(t *testing.T) {
	if !HasAVX2() {
		t.Skip("CPU lacks AVX2+FMA")
	}
	checkKernel(t, "avx2", ButterflyAVX2)
}

func TestButterflyAVX512(t *testing.T) {
	if !HasAVX512() {
		t.Skip("CPU lacks AVX-512F")
	}
	checkKernel(t, "avx512", ButterflyAVX512)
}

// In-place use with r == 1 (y aliases x) is part of the contract (Bluestein chirp products).
func TestButterflyInPlaceR1(t *testing.T) {
	for name, f := range Kernels32() {
		rng := rand.New(rand.NewSource(2))
		n := 37
		xr, xi := randSlice32(n, rng), randSlice32(n, rng)
		coef := []float32{0.3, -0.7}
		wr, wi := reference(xr, xi, n, n, 1, coef)
		f(xr, xi, n, xr, xi, n, n, 1, coef)
		for i := 0; i < n; i++ {
			if math.Abs(float64(xr[i])-wr[0][i]) > 1e-6 || math.Abs(float64(xi[i])-wi[0][i]) > 1e-6 {
				t.Fatalf("%s: in-place mismatch at %d", name, i)
			}
		}
	}
}

func TestButterflyPanicsOnShortSlices(t *testing.T) {
	for name, f := range Kernels32() {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: no panic for short input", name)
				}
			}()
			f(make([]float32, 8), make([]float32, 8), 8, make([]float32, 4), make([]float32, 4), 8, 8, 1, []float32{1, 0})
		}()
	}
}

func TestButterflyGeneric64(t *testing.T) {
	x := []float64{1, 2, 3, 4}
	y := []float64{0, 0, 0, 0}
	yi := []float64{0, 0, 0, 0}
	xi := []float64{0, 0, 0, 0}
	// r=2 sum/difference: y0 = x0 + x1, y1 = x0 - x1 with lanes n=2, stride 2.
	ButterflyGeneric(y, yi, 2, x, xi, 2, 2, 2, []float64{1, 0, 1, 0, 1, 0, -1, 0})
	want := []float64{4, 6, -2, -2}
	for i := range want {
		if y[i] != want[i] {
			t.Fatalf("got %v want %v", y, want)
		}
	}
}

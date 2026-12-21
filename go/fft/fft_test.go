package fft

import (
	"math"
	"math/cmplx"
	"math/rand"
	"testing"
)

// naiveDFT is the O(n^2) definition X_k = sum_j x_j exp(-2*pi*i*j*k/n).
func naiveDFT(x []complex128) []complex128 {
	n := len(x)
	out := make([]complex128, n)
	for k := 0; k < n; k++ {
		var acc complex128
		for j := 0; j < n; j++ {
			ang := -2 * math.Pi * float64((j*k)%n) / float64(n)
			acc += x[j] * cmplx.Exp(complex(0, ang))
		}
		out[k] = acc
	}
	return out
}

func randomVec(n int, seed int64) []complex128 {
	r := rand.New(rand.NewSource(seed))
	x := make([]complex128, n)
	for i := range x {
		x[i] = complex(r.Float64()*2-1, r.Float64()*2-1)
	}
	return x
}

func maxAbsDiff(a, b []complex128) float64 {
	m := 0.0
	for i := range a {
		m = math.Max(m, cmplx.Abs(a[i]-b[i]))
	}
	return m
}

var testSizes = []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 60, 64, 97, 100, 128, 243, 427, 480, 640}

func TestForwardMatchesNaiveDFT(t *testing.T) {
	for _, n := range testSizes {
		x := randomVec(n, int64(n))
		want := naiveDFT(x)
		p := NewPlan(n)
		got := append([]complex128(nil), x...)
		p.Forward(got, make([]complex128, p.WorkLen()))
		if d := maxAbsDiff(got, want); d > 1e-10*float64(n) {
			t.Errorf("n=%d (bluestein=%v): max |FFT-DFT| = %g", n, p.UsesBluestein(), d)
		}
	}
}

func TestInverseRoundTrip(t *testing.T) {
	for _, n := range testSizes {
		x := randomVec(n, 100+int64(n))
		p := NewPlan(n)
		y := append([]complex128(nil), x...)
		work := make([]complex128, p.WorkLen())
		p.Forward(y, work)
		p.Inverse(y, work)
		for i := range y {
			y[i] /= complex(float64(n), 0)
		}
		if d := maxAbsDiff(x, y); d > 1e-12*float64(n) {
			t.Errorf("n=%d: round trip error %g", n, d)
		}
	}
}

func TestBluesteinSelection(t *testing.T) {
	cases := map[int]bool{60: false, 64: false, 243: false, 480: false, 640: false, 97: true, 427: true, 11: true}
	for n, want := range cases {
		if got := NewPlan(n).UsesBluestein(); got != want {
			t.Errorf("n=%d: UsesBluestein=%v, want %v", n, got, want)
		}
	}
}

func TestNewPlanPanicsOnNonPositive(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("NewPlan(0) did not panic")
		}
	}()
	NewPlan(0)
}

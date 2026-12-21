package simd

import (
	"math"
	"math/cmplx"
	"math/rand"
	"testing"
)

// generalCoef builds the r×r matrix c[t][k] = w_t·ω^(k·t) (w_0 = 1, ω = s·i for r = 4,
// ω = -1 for r = 2) that the specialised kernels must reproduce.
func generalCoef(r int, w []complex128, s float64) []float32 {
	omega := complex(-1, 0)
	if r == 4 {
		omega = complex(0, s)
	}
	c := make([]float32, 2*r*r)
	for t := 0; t < r; t++ {
		wt := complex(1, 0)
		if t > 0 {
			wt = w[t-1]
		}
		for k := 0; k < r; k++ {
			v := wt * cmplx.Pow(omega, complex(float64(k*t), 0))
			c[2*(t*r+k)], c[2*(t*r+k)+1] = float32(real(v)), float32(imag(v))
		}
	}
	return c
}

func checkRadix(t *testing.T, name string, r int, f Butterfly32) {
	rng := rand.New(rand.NewSource(int64(r)))
	for _, s := range []float64{-1, 1} {
		for n := 0; n <= 70; n++ {
			xs, ys := n+3, n+1
			xr, xi := randSlice32(r*xs, rng), randSlice32(r*xs, rng)
			w := make([]complex128, r-1)
			fixed := []float32{}
			for i := range w {
				w[i] = cmplx.Exp(complex(0, rng.Float64()*2*math.Pi))
				fixed = append(fixed, float32(real(w[i])), float32(imag(w[i])))
			}
			if r == 4 {
				fixed = append(fixed, float32(s))
			}
			wantR, wantI := make([]float32, r*ys), make([]float32, r*ys)
			ButterflyGeneric(wantR, wantI, ys, xr, xi, xs, n, r, generalCoef(r, w, s))
			gotR, gotI := make([]float32, r*ys), make([]float32, r*ys)
			f(gotR, gotI, ys, xr, xi, xs, n, r, fixed)
			for tt := 0; tt < r; tt++ {
				for i := 0; i < n; i++ {
					j := tt*ys + i
					if math.Abs(float64(gotR[j]-wantR[j])) > 2e-6 || math.Abs(float64(gotI[j]-wantI[j])) > 2e-6 {
						t.Fatalf("%s r=%d s=%v n=%d out %d lane %d: got (%g,%g) want (%g,%g)", name, r, s, n, tt, i,
							gotR[j], gotI[j], wantR[j], wantI[j])
					}
				}
			}
		}
	}
}

func TestRadixKernels(t *testing.T) {
	sets := []Kernels[float32]{GenericKernels[float32]()}
	if HasAVX2() {
		sets = append(sets, AVX2Kernels())
	}
	if HasAVX512() {
		sets = append(sets, AVX512Kernels())
	}
	for _, k := range sets {
		checkRadix(t, k.Name+"/radix2", 2, Butterfly32(k.Radix2))
		checkRadix(t, k.Name+"/radix4", 4, Butterfly32(k.Radix4))
	}
}

func TestRadixKernelRejectsWrongR(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("Radix4Generic accepted r=2")
		}
	}()
	Radix4Generic(make([]float32, 8), make([]float32, 8), 4, make([]float32, 8), make([]float32, 8), 4, 2, 2, make([]float32, 8))
}

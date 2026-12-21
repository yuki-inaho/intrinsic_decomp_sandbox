// Package simd provides the one vector kernel the batched FFT needs, a complex
// "butterfly" over r strided input vectors:
//
//	y_t[i] = sum_{k<r} c[t][k] * x_k[i],   t < r, i < n
//
// where x_k starts at element k*xs, y_t at element t*ys, and c is a complex r×r
// matrix stored as interleaved (re, im) pairs in row-major (t, k) order. Data are
// split into separate real and imaginary planes (structure of arrays).
//
// With c[t][k] = w^t * omega_r^(k*t) this is one Stockham radix-r stage; with r = 1
// it is a complex scalar times a vector (Bluestein chirps). There is a portable
// generic implementation and float32 AVX2+FMA and AVX-512F implementations in Go
// assembly.
package simd

import "fmt"

// Float is the element type of the generic kernels.
type Float interface{ ~float32 | ~float64 }

// Butterfly32 is the signature shared by the float32 kernels.
type Butterfly32 func(yr, yi []float32, ys int, xr, xi []float32, xs int, n, r int, coef []float32)

// MaxRadix is the largest r accepted by the kernels.
const MaxRadix = 8

func checkArgs(lyr, lyi, ys, lxr, lxi, xs, n, r, lc int) {
	if r < 1 || r > MaxRadix || n < 0 {
		panic(fmt.Sprintf("simd: invalid r=%d n=%d", r, n))
	}
	if lc < 2*r*r {
		panic(fmt.Sprintf("simd: coef has %d values, need %d", lc, 2*r*r))
	}
	if n == 0 {
		return
	}
	needX := (r-1)*xs + n
	needY := (r-1)*ys + n
	if (r > 1 && (xs < n || ys < n)) || lxr < needX || lxi < needX || lyr < needY || lyi < needY {
		panic(fmt.Sprintf("simd: slices too short or strides overlap (n=%d r=%d xs=%d ys=%d len x=%d,%d y=%d,%d)",
			n, r, xs, ys, lxr, lxi, lyr, lyi))
	}
}

// ButterflyGeneric is the portable kernel. For r == 1, y may alias x.
func ButterflyGeneric[T Float](yr, yi []T, ys int, xr, xi []T, xs int, n, r int, coef []T) {
	checkArgs(len(yr), len(yi), ys, len(xr), len(xi), xs, n, r, len(coef))
	butterflyGeneric(yr, yi, ys, xr, xi, xs, 0, n, r, coef)
}

// butterflyGeneric processes lanes [lo, hi) without argument checks.
func butterflyGeneric[T Float](yr, yi []T, ys int, xr, xi []T, xs int, lo, hi, r int, coef []T) {
	var ar, ai [MaxRadix]T
	for i := lo; i < hi; i++ {
		for k := 0; k < r; k++ {
			ar[k] = xr[k*xs+i]
			ai[k] = xi[k*xs+i]
		}
		for t := 0; t < r; t++ {
			c := coef[2*t*r : 2*(t+1)*r]
			var sr, si T
			for k := 0; k < r; k++ {
				cr, ci := c[2*k], c[2*k+1]
				sr += cr*ar[k] - ci*ai[k]
				si += cr*ai[k] + ci*ar[k]
			}
			yr[t*ys+i] = sr
			yi[t*ys+i] = si
		}
	}
}

// Kernels32 lists the float32 kernels usable on this CPU, by name.
func Kernels32() map[string]Butterfly32 {
	m := map[string]Butterfly32{"generic": ButterflyGeneric[float32]}
	if HasAVX2() {
		m["avx2"] = ButterflyAVX2
	}
	if HasAVX512() {
		m["avx512"] = ButterflyAVX512
	}
	return m
}

//go:build amd64

package simd

import "golang.org/x/sys/cpu"

// HasAVX2 reports AVX2 and FMA support (both are needed by ButterflyAVX2).
func HasAVX2() bool { return cpu.X86.HasAVX2 && cpu.X86.HasFMA }

// HasAVX512 reports AVX-512 Foundation support.
func HasAVX512() bool { return cpu.X86.HasAVX512F }

//go:noescape
func butterflyAVX2(yr, yi *float32, ys int, xr, xi *float32, xs int, n, r int, coef *float32)

//go:noescape
func butterflyAVX512(yr, yi *float32, ys int, xr, xi *float32, xs int, n, r int, coef *float32)

// ButterflyAVX2 runs 8 lanes at a time with AVX2+FMA; the tail (n mod 8) runs in Go.
// It panics if the CPU lacks AVX2/FMA.
func ButterflyAVX2(yr, yi []float32, ys int, xr, xi []float32, xs int, n, r int, coef []float32) {
	if !HasAVX2() {
		panic("simd: AVX2/FMA not supported by this CPU")
	}
	checkArgs(len(yr), len(yi), ys, len(xr), len(xi), xs, n, r, len(coef))
	body := n &^ 7
	if body > 0 {
		butterflyAVX2(&yr[0], &yi[0], ys, &xr[0], &xi[0], xs, body, r, &coef[0])
	}
	butterflyGeneric(yr, yi, ys, xr, xi, xs, body, n, r, coef)
}

// ButterflyAVX512 runs 16 lanes at a time with AVX-512F; the tail runs in Go.
// It panics if the CPU lacks AVX-512F.
func ButterflyAVX512(yr, yi []float32, ys int, xr, xi []float32, xs int, n, r int, coef []float32) {
	if !HasAVX512() {
		panic("simd: AVX-512F not supported by this CPU")
	}
	checkArgs(len(yr), len(yi), ys, len(xr), len(xi), xs, n, r, len(coef))
	body := n &^ 15
	if body > 0 {
		butterflyAVX512(&yr[0], &yi[0], ys, &xr[0], &xi[0], xs, body, r, &coef[0])
	}
	butterflyGeneric(yr, yi, ys, xr, xi, xs, body, n, r, coef)
}

//go:noescape
func radix2AVX2(yr, yi *float32, ys int, xr, xi *float32, xs int, n, r int, coef *float32)

//go:noescape
func radix4AVX2(yr, yi *float32, ys int, xr, xi *float32, xs int, n, r int, coef *float32)

//go:noescape
func radix2AVX512(yr, yi *float32, ys int, xr, xi *float32, xs int, n, r int, coef *float32)

//go:noescape
func radix4AVX512(yr, yi *float32, ys int, xr, xi *float32, xs int, n, r int, coef *float32)

// Radix2AVX2 is the radix-2 butterfly with AVX2 (8 lanes per step, Go tail).
func Radix2AVX2(yr, yi []float32, ys int, xr, xi []float32, xs int, n, r int, coef []float32) {
	if !HasAVX2() {
		panic("simd: AVX2/FMA not supported by this CPU")
	}
	checkFixed(len(yr), len(yi), ys, len(xr), len(xi), xs, n, r, len(coef), 2, 2)
	if body := n &^ 7; body > 0 {
		radix2AVX2(&yr[0], &yi[0], ys, &xr[0], &xi[0], xs, body, r, &coef[0])
	}
	radix2Generic(yr, yi, ys, xr, xi, xs, n&^7, n, coef)
}

// Radix4AVX2 is the radix-4 butterfly with AVX2+FMA (8 lanes per step, Go tail).
func Radix4AVX2(yr, yi []float32, ys int, xr, xi []float32, xs int, n, r int, coef []float32) {
	if !HasAVX2() {
		panic("simd: AVX2/FMA not supported by this CPU")
	}
	checkFixed(len(yr), len(yi), ys, len(xr), len(xi), xs, n, r, len(coef), 4, 7)
	if body := n &^ 7; body > 0 {
		radix4AVX2(&yr[0], &yi[0], ys, &xr[0], &xi[0], xs, body, r, &coef[0])
	}
	radix4Generic(yr, yi, ys, xr, xi, xs, n&^7, n, coef)
}

// Radix2AVX512 is the radix-2 butterfly with AVX-512F (16 lanes per step, Go tail).
func Radix2AVX512(yr, yi []float32, ys int, xr, xi []float32, xs int, n, r int, coef []float32) {
	if !HasAVX512() {
		panic("simd: AVX-512F not supported by this CPU")
	}
	checkFixed(len(yr), len(yi), ys, len(xr), len(xi), xs, n, r, len(coef), 2, 2)
	if body := n &^ 15; body > 0 {
		radix2AVX512(&yr[0], &yi[0], ys, &xr[0], &xi[0], xs, body, r, &coef[0])
	}
	radix2Generic(yr, yi, ys, xr, xi, xs, n&^15, n, coef)
}

// Radix4AVX512 is the radix-4 butterfly with AVX-512F (16 lanes per step, Go tail).
func Radix4AVX512(yr, yi []float32, ys int, xr, xi []float32, xs int, n, r int, coef []float32) {
	if !HasAVX512() {
		panic("simd: AVX-512F not supported by this CPU")
	}
	checkFixed(len(yr), len(yi), ys, len(xr), len(xi), xs, n, r, len(coef), 4, 7)
	if body := n &^ 15; body > 0 {
		radix4AVX512(&yr[0], &yi[0], ys, &xr[0], &xi[0], xs, body, r, &coef[0])
	}
	radix4Generic(yr, yi, ys, xr, xi, xs, n&^15, n, coef)
}

// AVX2Kernels is the AVX2+FMA kernel set (float32).
func AVX2Kernels() Kernels[float32] {
	return Kernels[float32]{Name: "avx2", General: ButterflyAVX2, Radix2: Radix2AVX2, Radix4: Radix4AVX2}
}

// AVX512Kernels is the AVX-512F kernel set (float32).
func AVX512Kernels() Kernels[float32] {
	return Kernels[float32]{Name: "avx512", General: ButterflyAVX512, Radix2: Radix2AVX512, Radix4: Radix4AVX512}
}

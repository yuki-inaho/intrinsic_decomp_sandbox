//go:build !amd64

package simd

// HasAVX2 is always false on non-amd64 architectures.
func HasAVX2() bool { return false }

// HasAVX512 is always false on non-amd64 architectures.
func HasAVX512() bool { return false }

// ButterflyAVX2 is unavailable on this architecture.
func ButterflyAVX2(yr, yi []float32, ys int, xr, xi []float32, xs int, n, r int, coef []float32) {
	panic("simd: AVX2 kernels exist only on amd64")
}

// ButterflyAVX512 is unavailable on this architecture.
func ButterflyAVX512(yr, yi []float32, ys int, xr, xi []float32, xs int, n, r int, coef []float32) {
	panic("simd: AVX-512 kernels exist only on amd64")
}

// AVX2Kernels is unavailable on this architecture.
func AVX2Kernels() Kernels[float32] { panic("simd: AVX2 kernels exist only on amd64") }

// AVX512Kernels is unavailable on this architecture.
func AVX512Kernels() Kernels[float32] { panic("simd: AVX-512 kernels exist only on amd64") }

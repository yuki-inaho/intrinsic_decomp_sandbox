package decomp

import "testing"

func benchDecompose(b *testing.B, backend Backend, workers int) {
	if err := backend.Available(); err != nil {
		b.Skip(err)
	}
	img := testImage(480, 640, 1)
	p := DefaultParams()
	p.MaxIter, p.EpsR, p.EpsS = 30, 0, 0
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Decompose(img, 480, 640, p, backend, workers); err != nil {
			b.Fatal(err)
		}
	}
}

// 480×640, 30 iterations (tolerances disabled), 4 goroutines unless stated.
func BenchmarkDecomposeSoA32(b *testing.B)    { benchDecompose(b, SoA32, 4) }
func BenchmarkDecomposeAVX2(b *testing.B)     { benchDecompose(b, AVX2, 4) }
func BenchmarkDecomposeAVX512(b *testing.B)   { benchDecompose(b, AVX512, 4) }
func BenchmarkDecomposeAVX2W1(b *testing.B)   { benchDecompose(b, AVX2, 1) }
func BenchmarkDecomposeParallel(b *testing.B) { benchDecompose(b, Parallel, 4) }

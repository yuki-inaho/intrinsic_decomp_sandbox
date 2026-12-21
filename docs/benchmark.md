# Backend benchmark

Input: synthetic scene seed 0 (patches), 480×640, 30 iterations (tolerances off), 1 warm-up + 5 timed runs, median of wall clock of `intrinsic_decomp.decompose()`, 4 workers.
Machine: Intel(R) Xeon(R) Processor, 4 CPUs, SIMD avx, avx2, fma, avx512f; go version go1.27.5 linux/amd64; NumPy 2.5.5; commit 9c9b063.

| backend | what it adds | median [s] | min–max [s] | per iteration [ms] | speed-up vs numpy |
| :--- | :--- | ---: | ---: | ---: | ---: |
| numpy | NumPy reference (float64, pocketfft rfft2) | 2.024 | 1.957–2.047 | 67.5 | 1.00× |
| go-naive | Go float64, complex128 row/column FFT, 1 goroutine | 9.358 | 9.090–9.628 | 311.9 | 0.22× |
| go-parallel | go-naive + goroutines | 2.628 | 2.584–2.678 | 87.6 | 0.77× |
| go-soa64 | SoA planes + batched FFT + real-pair packing + cache blocking, float64 | 1.085 | 1.013–1.115 | 36.2 | 1.86× |
| go-soa32 | go-soa64 in float32 | 0.983 | 0.903–1.089 | 32.8 | 2.06× |
| go-avx2 | go-soa32 + AVX2/FMA assembly kernels | 0.392 | 0.387–0.395 | 13.1 | 5.16× |
| go-avx512 | go-soa32 + AVX-512F assembly kernels | 0.406 | 0.385–0.413 | 13.5 | 4.99× |

## Thread scaling

| backend | workers | median [s] | speed-up vs 1 worker |
| :--- | ---: | ---: | ---: |
| go-avx2 | 1 | 0.868 | 1.00× |
| go-avx2 | 2 | 0.556 | 1.56× |
| go-avx2 | 4 | 0.417 | 2.08× |
| go-parallel | 1 | 9.301 | 1.00× |
| go-parallel | 2 | 5.202 | 1.79× |
| go-parallel | 4 | 2.850 | 3.26× |

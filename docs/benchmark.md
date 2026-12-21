# Backend benchmark

Input: synthetic scene seed 0 (patches), 480×640, 30 iterations (tolerances off), 1 warm-up + 5 timed runs, median of wall clock of `intrinsic_decomp.decompose()`, 4 workers.
Machine: Intel(R) Xeon(R) Processor, 4 CPUs, SIMD avx, avx2, fma, avx512f; go version go1.27.5 linux/amd64; NumPy 2.5.5; commit ffe5353 (dirty).

| backend | what it adds | median [s] | min–max [s] | per iteration [ms] | speed-up vs numpy |
| :--- | :--- | ---: | ---: | ---: | ---: |
| numpy | NumPy reference (float64, pocketfft rfft2) | 1.977 | 1.971–2.025 | 65.9 | 1.00× |
| go-naive | Go float64, complex128 row/column FFT, 1 goroutine | 9.198 | 9.119–9.221 | 306.6 | 0.21× |
| go-parallel | go-naive + goroutines | 2.547 | 2.524–2.585 | 84.9 | 0.78× |
| go-soa64 | SoA planes + batched FFT + real-pair packing + cache blocking, float64 | 0.945 | 0.925–0.963 | 31.5 | 2.09× |
| go-soa32 | go-soa64 in float32 | 0.814 | 0.791–0.821 | 27.1 | 2.43× |
| go-avx2 | go-soa32 + AVX2/FMA assembly kernels | 0.331 | 0.324–0.362 | 11.0 | 5.97× |
| go-avx512 | go-soa32 + AVX-512F assembly kernels | 0.366 | 0.355–0.377 | 12.2 | 5.40× |

## Thread scaling

| backend | workers | median [s] | speed-up vs 1 worker |
| :--- | ---: | ---: | ---: |
| go-avx2 | 1 | 0.797 | 1.00× |
| go-avx2 | 2 | 0.495 | 1.61× |
| go-avx2 | 4 | 0.333 | 2.39× |
| go-parallel | 1 | 9.050 | 1.00× |
| go-parallel | 2 | 4.658 | 1.94× |
| go-parallel | 4 | 2.510 | 3.61× |

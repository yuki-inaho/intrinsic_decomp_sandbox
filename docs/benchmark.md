# Backend benchmark

Input: synthetic scene seed 0 (patches), 480×640, 30 iterations (tolerances off), 1 warm-up + 5 timed runs, median of wall clock of `intrinsic_fu.decompose()`, 4 workers.
Machine: Intel(R) Xeon(R) Processor, 4 CPUs, SIMD avx, avx2, fma, avx512f; go version go1.27.5 linux/amd64; NumPy 2.5.5; commit 10eafd3 (dirty).

| backend | what it adds | median [s] | min–max [s] | per iteration [ms] | speed-up vs numpy |
| :--- | :--- | ---: | ---: | ---: | ---: |
| numpy | NumPy reference (float64, pocketfft rfft2) | 1.935 | 1.905–2.028 | 64.5 | 1.00× |
| go-naive | Go float64, complex128 row/column FFT, 1 goroutine | 9.113 | 9.085–9.130 | 303.8 | 0.21× |
| go-parallel | go-naive + goroutines | 2.851 | 2.669–2.966 | 95.0 | 0.68× |
| go-soa64 | SoA planes + batched FFT + real-pair packing + cache blocking, float64 | 1.025 | 0.977–1.066 | 34.2 | 1.89× |
| go-soa32 | go-soa64 in float32 | 0.948 | 0.874–0.982 | 31.6 | 2.04× |
| go-avx2 | go-soa32 + AVX2/FMA assembly kernels | 0.379 | 0.355–0.397 | 12.6 | 5.10× |
| go-avx512 | go-soa32 + AVX-512F assembly kernels | 0.435 | 0.393–0.460 | 14.5 | 4.45× |

## Thread scaling

| backend | workers | median [s] | speed-up vs 1 worker |
| :--- | ---: | ---: | ---: |
| go-avx2 | 1 | 0.853 | 1.00× |
| go-avx2 | 2 | 0.596 | 1.43× |
| go-avx2 | 4 | 0.457 | 1.87× |
| go-parallel | 1 | 9.153 | 1.00× |
| go-parallel | 2 | 5.166 | 1.77× |
| go-parallel | 4 | 3.477 | 2.63× |

# Run time per method (480×640, darkened coffee, default parameters)

Median of 3 runs of `intrinsic_decomp.decompose()` after one untimed run. CPU: Intel(R) Xeon(R) Processor.

| method | backend | workers | iterations | median [s] | speed-up vs numpy |
| :--- | :--- | ---: | ---: | ---: | ---: |
| fu2019 | numpy | 1 | 59 | 4.116 | 1.0× |
| fu2019 | go-avx512 | 1 | 59 | 1.544 | 2.7× |
| fu2019 | go-avx512 | 4 | 59 | 0.681 | 6.0× |
| star2020 | numpy | 1 | 7 | 20.952 | 1.0× |
| star2020 | go | 1 | 7 | 9.801 | 2.1× |
| star2020 | go | 4 | 7 | 4.427 | 4.7× |
| jiep2017 | numpy | 1 | 6 | 7.756 | 1.0× |
| jiep2017 | go | 1 | 6 | 3.576 | 2.2× |
| jiep2017 | go | 4 | 6 | 1.584 | 4.9× |

SC-5 (Go with 4 workers ≥ 3.0× NumPy): {'star2020': True, 'jiep2017': True}

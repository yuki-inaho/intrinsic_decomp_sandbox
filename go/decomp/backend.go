package decomp

import (
	"fmt"

	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/simd"
)

// Backend selects the implementation of the FFT solves and the data layout.
type Backend int

const (
	Naive    Backend = iota // float64, complex128 row/column FFTs (package fft), one goroutine
	Parallel                // as Naive, rows/columns/element loops split across goroutines
	SoA64                   // float64 planes, batched FFT (package vfft), packed real pairs, generic Go kernel
	SoA32                   // as SoA64 in float32
	AVX2                    // as SoA32 with the AVX2+FMA kernel
	AVX512                  // as SoA32 with the AVX-512F kernel
)

var backendNames = map[Backend]string{Naive: "go-naive", Parallel: "go-parallel", SoA64: "go-soa64",
	SoA32: "go-soa32", AVX2: "go-avx2", AVX512: "go-avx512"}

func (b Backend) String() string {
	if s, ok := backendNames[b]; ok {
		return s
	}
	return fmt.Sprintf("Backend(%d)", int(b))
}

// AllBackends lists every backend, available on this CPU or not.
func AllBackends() []Backend { return []Backend{Naive, Parallel, SoA64, SoA32, AVX2, AVX512} }

// ParseBackend maps a name such as "go-avx2" to its Backend.
func ParseBackend(name string) (Backend, error) {
	for b, s := range backendNames {
		if s == name {
			return b, nil
		}
	}
	return 0, fmt.Errorf("decomp: unknown backend %q", name)
}

// Available returns nil if the backend can run on this CPU, else the reason it cannot.
func (b Backend) Available() error {
	switch b {
	case Naive, Parallel, SoA64, SoA32:
		return nil
	case AVX2:
		if simd.HasAVX2() {
			return nil
		}
		return fmt.Errorf("decomp: backend go-avx2 needs AVX2 and FMA, which this CPU lacks")
	case AVX512:
		if simd.HasAVX512() {
			return nil
		}
		return fmt.Errorf("decomp: backend go-avx512 needs AVX-512F, which this CPU lacks")
	}
	return fmt.Errorf("decomp: unknown backend %d", int(b))
}

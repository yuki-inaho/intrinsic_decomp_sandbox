// Package fft is a straightforward scalar complex128 FFT: mixed-radix (2, 3, 4, 5, 7)
// Stockham autosort for lengths made of those factors, and Bluestein's chirp-z
// algorithm for every other length. It is the baseline FFT used by the "go-naive"
// and "go-parallel" backends and the reference for the vectorised package vfft.
package fft

import (
	"fmt"
	"math"
	"math/cmplx"
)

// Plan holds precomputed tables for transforms of one length. A Plan is read-only
// after construction, so one Plan may be shared by goroutines as long as each
// goroutine passes its own work buffer.
type Plan struct {
	n       int
	radices []int          // Stockham stages, empty when Bluestein is used
	twiddle [][]complex128 // per stage: w^t for j in [0,m), t in [1,p), index j*(p-1)+(t-1)
	roots   [][]complex128 // per stage: omega_p^k for k in [0,p)
	blue    *bluestein
}

type bluestein struct {
	m     int          // power-of-two convolution length >= 2n-1
	chirp []complex128 // w_k = exp(-i*pi*k^2/n), k in [0,n)
	kernF []complex128 // FFT_m of b, b[j] = conj(w_j) (wrapped)
	inner *Plan        // plan of length m (pure radix 2/4)
}

// SmallFactors splits n into Stockham radices (4 first, then 2, 3, 5, 7) and returns
// the radices and the part of n that is not made of those factors.
func SmallFactors(n int) (radices []int, rest int) {
	rest = n
	for rest%4 == 0 {
		radices = append(radices, 4)
		rest /= 4
	}
	for _, p := range []int{2, 3, 5, 7} {
		for rest%p == 0 {
			radices = append(radices, p)
			rest /= p
		}
	}
	return radices, rest
}

// NewPlan builds a plan for length n. It panics if n < 1.
func NewPlan(n int) *Plan {
	if n < 1 {
		panic(fmt.Sprintf("fft: invalid length %d", n))
	}
	p := &Plan{n: n}
	radices, rest := SmallFactors(n)
	if rest != 1 {
		p.blue = newBluestein(n)
		return p
	}
	p.radices = radices
	nn := n
	for _, r := range radices {
		m := nn / r
		tw := make([]complex128, m*(r-1))
		for j := 0; j < m; j++ {
			for t := 1; t < r; t++ {
				tw[j*(r-1)+t-1] = expi(-2 * math.Pi * float64(j*t) / float64(nn))
			}
		}
		rt := make([]complex128, r)
		for k := 0; k < r; k++ {
			rt[k] = expi(-2 * math.Pi * float64(k) / float64(r))
		}
		p.twiddle = append(p.twiddle, tw)
		p.roots = append(p.roots, rt)
		nn = m
	}
	return p
}

func newBluestein(n int) *bluestein {
	m := 1
	for m < 2*n-1 {
		m <<= 1
	}
	b := &bluestein{m: m, chirp: make([]complex128, n), kernF: make([]complex128, m), inner: NewPlan(m)}
	for k := 0; k < n; k++ {
		// k^2 mod 2n keeps the angle small and exact for large k.
		b.chirp[k] = expi(-math.Pi * float64((k*k)%(2*n)) / float64(n))
	}
	b.kernF[0] = cmplx.Conj(b.chirp[0])
	for k := 1; k < n; k++ {
		c := cmplx.Conj(b.chirp[k])
		b.kernF[k] = c
		b.kernF[m-k] = c
	}
	b.inner.Forward(b.kernF, make([]complex128, b.inner.WorkLen()))
	return b
}

func expi(a float64) complex128 { return complex(math.Cos(a), math.Sin(a)) }

// Len returns the transform length.
func (p *Plan) Len() int { return p.n }

// UsesBluestein reports whether the length needs the chirp-z algorithm.
func (p *Plan) UsesBluestein() bool { return p.blue != nil }

// WorkLen is the length of the work buffer that Forward and Inverse need.
func (p *Plan) WorkLen() int {
	if p.blue != nil {
		return 2 * p.blue.m
	}
	return p.n
}

// Forward computes the unnormalised DFT of x in place.
func (p *Plan) Forward(x, work []complex128) { p.transform(x, work, false) }

// Inverse computes the unnormalised inverse DFT of x in place (no 1/n factor).
func (p *Plan) Inverse(x, work []complex128) { p.transform(x, work, true) }

func (p *Plan) transform(x, work []complex128, inverse bool) {
	if len(x) != p.n || len(work) < p.WorkLen() {
		panic(fmt.Sprintf("fft: len(x)=%d len(work)=%d, plan wants %d and %d", len(x), len(work), p.n, p.WorkLen()))
	}
	if inverse { // IDFT(x) = conj(DFT(conj(x)))
		conjInPlace(x)
		defer conjInPlace(x)
	}
	if p.blue != nil {
		p.bluesteinForward(x, work)
		return
	}
	p.stockhamForward(x, work[:p.n])
}

func conjInPlace(x []complex128) {
	for i, v := range x {
		x[i] = cmplx.Conj(v)
	}
}

// stockhamForward runs the decimation-in-frequency Stockham stages. At a stage with
// current length nn, radix r and stride s (m = nn/r):
//
//	y[q + s*(r*j + t)] = w^(j*t) * sum_k x[q + s*(j + k*m)] * omega_r^(k*t)
func (p *Plan) stockhamForward(x, y []complex128) {
	src, dst := x, y
	nn, s := p.n, 1
	var a [7]complex128
	for st, r := range p.radices {
		m := nn / r
		tw, rt := p.twiddle[st], p.roots[st]
		for j := 0; j < m; j++ {
			for q := 0; q < s; q++ {
				for k := 0; k < r; k++ {
					a[k] = src[q+s*(j+k*m)]
				}
				for t := 0; t < r; t++ {
					var acc complex128
					for k := 0; k < r; k++ {
						acc += a[k] * rt[(k*t)%r]
					}
					if t > 0 {
						acc *= tw[j*(r-1)+t-1]
					}
					dst[q+s*(r*j+t)] = acc
				}
			}
		}
		src, dst = dst, src
		nn = m
		s *= r
	}
	if &src[0] != &x[0] {
		copy(x, src)
	}
}

func (p *Plan) bluesteinForward(x, work []complex128) {
	b := p.blue
	a := work[:b.m]
	inner := work[b.m : 2*b.m]
	for k := 0; k < p.n; k++ {
		a[k] = x[k] * b.chirp[k]
	}
	for k := p.n; k < b.m; k++ {
		a[k] = 0
	}
	b.inner.Forward(a, inner)
	for k := range a {
		a[k] *= b.kernF[k]
	}
	b.inner.Inverse(a, inner)
	scale := complex(1/float64(b.m), 0)
	for k := 0; k < p.n; k++ {
		x[k] = a[k] * scale * b.chirp[k]
	}
}

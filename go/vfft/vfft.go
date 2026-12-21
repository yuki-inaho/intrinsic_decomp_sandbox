// Package vfft is a batched FFT on structure-of-arrays data: an n×L array (row-major,
// separate real and imaginary planes) is transformed along its n axis for every lane
// (column) at once. Each Stockham stage is a sequence of calls to one vector kernel
// (package simd) on contiguous runs of lanes, so the same code runs on the portable
// Go kernel or on the AVX2 / AVX-512 kernels. Lengths with prime factors other than
// 2, 3, 5 and 7 use Bluestein's algorithm on top of a power-of-two plan.
package vfft

import (
	"fmt"
	"math"

	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/fft"
	"github.com/yuki-inaho/intrinsic_image_fu_sandbox/go/simd"
)

// Float is float32 or float64.
type Float = simd.Float

// Kernels is the kernel set a plan runs on (see package simd).
type Kernels[T Float] = simd.Kernels[T]

// Work holds the scratch planes of a transform; see Plan.WorkLen.
type Work[T Float] struct{ Re, Im []T }

// NewWork allocates scratch planes of the given length.
func NewWork[T Float](n int) *Work[T] { return &Work[T]{Re: make([]T, n), Im: make([]T, n)} }

type stage[T Float] struct {
	r, m   int
	stride int               // coefficient values per j
	kern   simd.Butterfly[T] // specialised radix-2/4 kernel, or the general one
	coef   []T               // m blocks of `stride` values (layout depends on kern, see simd.Kernels)
}

type bluestein[T Float] struct {
	m        int
	chirp    []T // n pairs (re, im): exp(sign*i*pi*k^2/n)
	kernF    []T // m pairs: FFT_m of the conjugate chirp, divided by m
	outer    []T // n pairs: chirp (applied after the inverse convolution FFT)
	fwd, inv *Plan[T]
}

// Plan is a transform of one length and direction. It is read-only after
// construction and may be shared by goroutines that use disjoint lane ranges.
type Plan[T Float] struct {
	n      int
	kern   Kernels[T]
	stages []stage[T]
	blue   *bluestein[T]
}

func expi(a float64) (float64, float64) { return math.Cos(a), math.Sin(a) }

// NewPlan builds a forward (inverse == false) or unnormalised inverse transform of length n.
func NewPlan[T Float](n int, inverse bool, kern Kernels[T]) *Plan[T] {
	if n < 1 {
		panic(fmt.Sprintf("vfft: invalid length %d", n))
	}
	sign := -1.0
	if inverse {
		sign = 1.0
	}
	p := &Plan[T]{n: n, kern: kern}
	radices, rest := fft.SmallFactors(n)
	if rest != 1 {
		p.blue = newBluestein[T](n, sign, kern)
		return p
	}
	nn := n
	for _, r := range radices {
		m := nn / r
		st := stage[T]{r: r, m: m}
		twiddle := func(j, t int) (T, T) { // w^(j*t), w = exp(sign*2*pi*i/nn)
			cr, ci := expi(sign * 2 * math.Pi * float64((j*t)%nn) / float64(nn))
			return T(cr), T(ci)
		}
		switch r {
		case 2:
			st.kern, st.stride = kern.Radix2, 2
			st.coef = make([]T, m*2)
			for j := 0; j < m; j++ {
				st.coef[2*j], st.coef[2*j+1] = twiddle(j, 1)
			}
		case 4:
			st.kern, st.stride = kern.Radix4, 8
			st.coef = make([]T, m*8)
			for j := 0; j < m; j++ {
				c := st.coef[8*j : 8*j+8]
				for t := 1; t < 4; t++ {
					c[2*(t-1)], c[2*(t-1)+1] = twiddle(j, t)
				}
				c[6] = T(sign)
			}
		default:
			st.kern, st.stride = kern.General, 2*r*r
			st.coef = make([]T, m*st.stride)
			for j := 0; j < m; j++ {
				c := st.coef[j*st.stride : (j+1)*st.stride]
				for t := 0; t < r; t++ {
					for k := 0; k < r; k++ {
						// exponent of exp(sign*2*pi*i*(.)/nn): j*t from the twiddle, k*t*m from omega_r
						e := (j*t + k*t*m) % nn
						cr, ci := expi(sign * 2 * math.Pi * float64(e) / float64(nn))
						c[2*(t*r+k)], c[2*(t*r+k)+1] = T(cr), T(ci)
					}
				}
			}
		}
		p.stages = append(p.stages, st)
		nn = m
	}
	return p
}

func newBluestein[T Float](n int, sign float64, kern Kernels[T]) *bluestein[T] {
	m := 1
	for m < 2*n-1 {
		m <<= 1
	}
	b := &bluestein[T]{m: m, chirp: make([]T, 2*n), outer: make([]T, 2*n), kernF: make([]T, 2*m)}
	b.fwd = NewPlan[T](m, false, kern)
	b.inv = NewPlan[T](m, true, kern)
	// Kernel spectrum computed in float64 with package fft for accuracy.
	w := make([]complex128, n)
	for k := 0; k < n; k++ {
		cr, ci := expi(sign * math.Pi * float64((k*k)%(2*n)) / float64(n))
		w[k] = complex(cr, ci)
		b.chirp[2*k], b.chirp[2*k+1] = T(cr), T(ci)
		b.outer[2*k], b.outer[2*k+1] = T(cr), T(ci)
	}
	kf := make([]complex128, m)
	kf[0] = conj(w[0])
	for k := 1; k < n; k++ {
		kf[k] = conj(w[k])
		kf[m-k] = conj(w[k])
	}
	fp := fft.NewPlan(m)
	fp.Forward(kf, make([]complex128, fp.WorkLen()))
	for k := 0; k < m; k++ {
		v := kf[k] / complex(float64(m), 0)
		b.kernF[2*k], b.kernF[2*k+1] = T(real(v)), T(imag(v))
	}
	return b
}

func conj(c complex128) complex128 { return complex(real(c), -imag(c)) }

// Len returns the transform length.
func (p *Plan[T]) Len() int { return p.n }

// BluesteinLen returns the convolution length, or 0 if the plan is pure Stockham.
func (p *Plan[T]) BluesteinLen() int {
	if p.blue == nil {
		return 0
	}
	return p.blue.m
}

// WorkLen is the length of each scratch plane needed to transform `lanes` lanes.
func (p *Plan[T]) WorkLen(lanes int) int {
	if p.blue != nil {
		return 2 * p.blue.m * lanes
	}
	return p.n * lanes
}

// Transform runs the transform in place on lanes [lo, hi) of the n×lanes planes
// (re, im). Calls on disjoint lane ranges may run concurrently with the same work.
func (p *Plan[T]) Transform(re, im []T, lanes, lo, hi int, work *Work[T]) {
	if len(re) < p.n*lanes || len(im) < p.n*lanes || lo < 0 || hi > lanes || lo > hi {
		panic(fmt.Sprintf("vfft: bad planes/lane range (len %d,%d, n=%d lanes=%d [%d,%d))", len(re), len(im), p.n, lanes, lo, hi))
	}
	if len(work.Re) < p.WorkLen(lanes) || len(work.Im) < p.WorkLen(lanes) {
		panic("vfft: work buffer too small")
	}
	if lo == hi {
		return
	}
	if p.blue != nil {
		p.bluesteinTransform(re, im, lanes, lo, hi, work)
		return
	}
	p.stockham(re, im, work.Re, work.Im, lanes, lo, hi)
}

// stockham: at a stage with radix r, stride s and m = nn/r,
// y[q + s*(r*j + t)] = sum_k c_j[t][k] * x[q + s*(j + k*m)]; one kernel call per (j, q)
// on the contiguous lanes [lo, hi) of those rows.
func (p *Plan[T]) stockham(re, im, wr, wi []T, lanes, lo, hi int) {
	srcR, srcI, dstR, dstI := re, im, wr, wi
	s := 1
	n := hi - lo
	for _, st := range p.stages {
		r, m := st.r, st.m
		xs := s * m * lanes
		ys := s * lanes
		for j := 0; j < m; j++ {
			c := st.coef[j*st.stride : (j+1)*st.stride]
			for q := 0; q < s; q++ {
				xo := (q+s*j)*lanes + lo
				yo := (q+s*r*j)*lanes + lo
				st.kern(dstR[yo:], dstI[yo:], ys, srcR[xo:], srcI[xo:], xs, n, r, c)
			}
		}
		srcR, srcI, dstR, dstI = dstR, dstI, srcR, srcI
		s *= r
	}
	if len(p.stages)%2 == 1 { // result is in the work planes
		for row := 0; row < p.n; row++ {
			o := row*lanes + lo
			copy(re[o:o+n], wr[o:o+n])
			copy(im[o:o+n], wi[o:o+n])
		}
	}
}

func (p *Plan[T]) bluesteinTransform(re, im []T, lanes, lo, hi int, work *Work[T]) {
	b := p.blue
	n := hi - lo
	ml := b.m * lanes
	ar, ai := work.Re[:ml], work.Im[:ml]
	inner := &Work[T]{Re: work.Re[ml : 2*ml], Im: work.Im[ml : 2*ml]}
	for k := 0; k < p.n; k++ {
		o := k*lanes + lo
		p.kern.General(ar[o:], ai[o:], 0, re[o:], im[o:], 0, n, 1, b.chirp[2*k:2*k+2])
	}
	for k := p.n; k < b.m; k++ {
		o := k*lanes + lo
		clear(ar[o : o+n])
		clear(ai[o : o+n])
	}
	b.fwd.Transform(ar, ai, lanes, lo, hi, inner)
	for k := 0; k < b.m; k++ {
		o := k*lanes + lo
		p.kern.General(ar[o:], ai[o:], 0, ar[o:], ai[o:], 0, n, 1, b.kernF[2*k:2*k+2])
	}
	b.inv.Transform(ar, ai, lanes, lo, hi, inner)
	for k := 0; k < p.n; k++ {
		o := k*lanes + lo
		p.kern.General(re[o:], im[o:], 0, ar[o:], ai[o:], 0, n, 1, b.outer[2*k:2*k+2])
	}
}

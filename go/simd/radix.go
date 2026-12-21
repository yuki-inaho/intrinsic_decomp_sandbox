package simd

import "fmt"

// Butterfly is the kernel signature shared by all kernels (see the package comment).
type Butterfly[T Float] func(yr, yi []T, ys int, xr, xi []T, xs int, n, r int, coef []T)

// Kernels is a set of kernels for one instruction set: the general radix-r kernel and
// specialised radix-2 and radix-4 Stockham butterflies, which need far fewer
// operations than the general r×r complex matrix product.
//
//	Radix2: y0 = x0 + x1, y1 = (x0 - x1)·w                    coef = [wr, wi]
//	Radix4: with ω = s·i (s = -1 forward, +1 inverse)          coef = [w1r, w1i, w2r, w2i, w3r, w3i, s]
//	        t0 = x0 + x2, t1 = x0 - x2, t2 = x1 + x3, t3 = ω(x1 - x3)
//	        y0 = t0 + t2, y1 = (t1 + t3)·w1, y2 = (t0 - t2)·w2, y3 = (t1 - t3)·w3
//
// The r argument of Radix2/Radix4 must be 2/4.
type Kernels[T Float] struct {
	Name           string
	General        Butterfly[T]
	Radix2, Radix4 Butterfly[T]
}

// GenericKernels are the portable Go kernels.
func GenericKernels[T Float]() Kernels[T] {
	return Kernels[T]{Name: "generic", General: ButterflyGeneric[T], Radix2: Radix2Generic[T], Radix4: Radix4Generic[T]}
}

func checkFixed(lyr, lyi, ys, lxr, lxi, xs, n, r, lc, wantR, wantC int) {
	if r != wantR || n < 0 || lc < wantC {
		panic(fmt.Sprintf("simd: radix-%d kernel called with r=%d n=%d len(coef)=%d", wantR, r, n, lc))
	}
	checkArgs(lyr, lyi, ys, lxr, lxi, xs, n, r, 2*r*r)
}

// Radix2Generic is the portable radix-2 butterfly.
func Radix2Generic[T Float](yr, yi []T, ys int, xr, xi []T, xs int, n, r int, coef []T) {
	checkFixed(len(yr), len(yi), ys, len(xr), len(xi), xs, n, r, len(coef), 2, 2)
	radix2Generic(yr, yi, ys, xr, xi, xs, 0, n, coef)
}

func radix2Generic[T Float](yr, yi []T, ys int, xr, xi []T, xs int, lo, hi int, coef []T) {
	wr, wi := coef[0], coef[1]
	for i := lo; i < hi; i++ {
		ar, ai, br, bi := xr[i], xi[i], xr[xs+i], xi[xs+i]
		yr[i], yi[i] = ar+br, ai+bi
		dr, di := ar-br, ai-bi
		yr[ys+i], yi[ys+i] = dr*wr-di*wi, dr*wi+di*wr
	}
}

// Radix4Generic is the portable radix-4 butterfly.
func Radix4Generic[T Float](yr, yi []T, ys int, xr, xi []T, xs int, n, r int, coef []T) {
	checkFixed(len(yr), len(yi), ys, len(xr), len(xi), xs, n, r, len(coef), 4, 7)
	radix4Generic(yr, yi, ys, xr, xi, xs, 0, n, coef)
}

func radix4Generic[T Float](yr, yi []T, ys int, xr, xi []T, xs int, lo, hi int, coef []T) {
	w1r, w1i, w2r, w2i, w3r, w3i, s := coef[0], coef[1], coef[2], coef[3], coef[4], coef[5], coef[6]
	for i := lo; i < hi; i++ {
		x0r, x0i := xr[i], xi[i]
		x1r, x1i := xr[xs+i], xi[xs+i]
		x2r, x2i := xr[2*xs+i], xi[2*xs+i]
		x3r, x3i := xr[3*xs+i], xi[3*xs+i]
		t0r, t0i := x0r+x2r, x0i+x2i
		t1r, t1i := x0r-x2r, x0i-x2i
		t2r, t2i := x1r+x3r, x1i+x3i
		t3r, t3i := -s*(x1i-x3i), s*(x1r-x3r)
		yr[i], yi[i] = t0r+t2r, t0i+t2i
		ar, ai := t1r+t3r, t1i+t3i
		yr[ys+i], yi[ys+i] = ar*w1r-ai*w1i, ar*w1i+ai*w1r
		ar, ai = t0r-t2r, t0i-t2i
		yr[2*ys+i], yi[2*ys+i] = ar*w2r-ai*w2i, ar*w2i+ai*w2r
		ar, ai = t1r-t3r, t1i-t3i
		yr[3*ys+i], yi[3*ys+i] = ar*w3r-ai*w3i, ar*w3i+ai*w3r
	}
}

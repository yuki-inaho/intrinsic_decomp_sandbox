package imgops

import (
	"math"
	"math/rand"
	"testing"
)

func randPlane(r *rand.Rand, n int, lo, hi float64) []float64 {
	v := make([]float64, n)
	for i := range v {
		v[i] = lo + (hi-lo)*r.Float64()
	}
	return v
}

func dot(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func TestGradientAdjoints(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	h, w := 7, 9
	x, y := randPlane(r, h*w, -1, 1), randPlane(r, h*w, -1, 1)
	dx, dxt := make([]float64, h*w), make([]float64, h*w)
	DX(dx, x, h, w, 2)
	DXT(dxt, y, h, w, 2)
	if d := dot(dx, y) - dot(x, dxt); math.Abs(d) > 1e-12 {
		t.Fatalf("<Dx x, y> - <x, Dxᵀ y> = %g", d)
	}
	DY(dx, x, h, w, 3)
	DYT(dxt, y, h, w, 3)
	if d := dot(dx, y) - dot(x, dxt); math.Abs(d) > 1e-12 {
		t.Fatalf("<Dy x, y> - <x, Dyᵀ y> = %g", d)
	}
	// Neumann: the last column of DX and the last row of DY are zero.
	DX(dx, x, h, w, 1)
	for yy := 0; yy < h; yy++ {
		if dx[yy*w+w-1] != 0 || dx[yy*w] != x[yy*w+1]-x[yy*w] {
			t.Fatal("DX boundary")
		}
	}
}

func TestBox3AndMax3(t *testing.T) {
	h, w := 3, 4
	u := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	b, m := make([]float64, 12), make([]float64, 12)
	Box3(b, u, h, w, 2)
	Max3(m, u, h, w, 2)
	// corner (0,0): replicated neighbourhood {1,1,2,1,1,2,5,5,6}
	if math.Abs(b[0]-24.0/9) > 1e-14 || m[0] != 6 || m[5] != 11 {
		t.Fatalf("box %v max %v", b, m)
	}
	if math.Abs(b[5]-(1+2+3+5+6+7+9+10+11)/9.0) > 1e-14 {
		t.Fatalf("box interior %g", b[5])
	}
}

func TestValueChannel(t *testing.T) {
	v := make([]float64, 2)
	ValueChannel(v, []float64{0.1, 0.5, 0.2, 0.9, 0.3, 0.4})
	if v[0] != 0.5 || v[1] != 0.9 {
		t.Fatal(v)
	}
}

func denseSolve(op *WeightedLaplacian, b []float64) []float64 {
	n := len(b)
	a := make([][]float64, n)
	e, col := make([]float64, n), make([]float64, n)
	for j := 0; j < n; j++ {
		clear(e)
		e[j] = 1
		op.Apply(col, e, 1)
		for i := 0; i < n; i++ {
			if a[i] == nil {
				a[i] = make([]float64, n+1)
			}
			a[i][j] = col[i]
		}
	}
	for i := range a {
		a[i][n] = b[i]
	}
	for c := 0; c < n; c++ { // Gaussian elimination with partial pivoting
		p := c
		for i := c + 1; i < n; i++ {
			if math.Abs(a[i][c]) > math.Abs(a[p][c]) {
				p = i
			}
		}
		a[c], a[p] = a[p], a[c]
		for i := c + 1; i < n; i++ {
			f := a[i][c] / a[c][c]
			for k := c; k <= n; k++ {
				a[i][k] -= f * a[c][k]
			}
		}
	}
	x := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		s := a[i][n]
		for k := i + 1; k < n; k++ {
			s -= a[i][k] * x[k]
		}
		x[i] = s / a[i][i]
	}
	return x
}

func testOp(seed int64, h, w int) (*WeightedLaplacian, []float64) {
	r := rand.New(rand.NewSource(seed))
	op := &WeightedLaplacian{H: h, W: w, A: randPlane(r, h*w, 0.01, 1), WX: randPlane(r, h*w, 0, 2), WY: randPlane(r, h*w, 0, 2)}
	return op, randPlane(r, h*w, 0, 1)
}

func TestApplyIsSymmetricAndDiagonalMatches(t *testing.T) {
	op, _ := testOp(2, 5, 6)
	n := 30
	e, col := make([]float64, n), make([]float64, n)
	m := make([][]float64, n)
	for j := 0; j < n; j++ {
		clear(e)
		e[j] = 1
		op.Apply(col, e, 3)
		m[j] = append([]float64(nil), col...)
	}
	d := make([]float64, n)
	op.Diagonal(d)
	for i := 0; i < n; i++ {
		if math.Abs(m[i][i]-d[i]) > 1e-14 {
			t.Fatalf("diag %d: %g vs %g", i, m[i][i], d[i])
		}
		for j := 0; j < n; j++ {
			if math.Abs(m[i][j]-m[j][i]) > 1e-14 {
				t.Fatalf("not symmetric at %d,%d", i, j)
			}
		}
	}
}

func TestPCGMatchesDenseSolve(t *testing.T) {
	h, w := 8, 8
	op, b := testOp(3, h, w)
	want := denseSolve(op, b)
	for _, workers := range []int{1, 4} {
		x := make([]float64, h*w)
		it := NewPCG(h, w, workers).Solve(op, b, x, 1e-12, 2000)
		if it <= 0 || it >= 2000 {
			t.Fatalf("workers %d: %d iterations", workers, it)
		}
		e := 0.0
		for i := range x {
			e = math.Max(e, math.Abs(x[i]-want[i]))
		}
		if e > 1e-9 {
			t.Fatalf("workers %d: max error %g", workers, e)
		}
	}
}

func TestPCGIsIndependentOfWorkers(t *testing.T) {
	h, w := 33, 47
	op, b := testOp(4, h, w)
	x1, x4 := make([]float64, h*w), make([]float64, h*w)
	i1 := NewPCG(h, w, 1).Solve(op, b, x1, 1e-8, 2000)
	i4 := NewPCG(h, w, 4).Solve(op, b, x4, 1e-8, 2000)
	if i1 != i4 {
		t.Fatalf("iterations %d vs %d", i1, i4)
	}
	for i := range x1 {
		if x1[i] != x4[i] {
			t.Fatalf("pixel %d differs: %g vs %g", i, x1[i], x4[i])
		}
	}
}

func TestPCGZeroRHS(t *testing.T) {
	op, _ := testOp(5, 4, 4)
	x := randPlane(rand.New(rand.NewSource(6)), 16, 0, 1)
	if it := NewPCG(4, 4, 1).Solve(op, make([]float64, 16), x, 1e-6, 100); it != 0 {
		t.Fatal(it)
	}
	for _, v := range x {
		if v != 0 {
			t.Fatal("x should be zero for b = 0")
		}
	}
}

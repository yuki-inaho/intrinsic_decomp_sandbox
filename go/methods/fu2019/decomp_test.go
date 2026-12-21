package fu2019

import (
	"math"
	"math/rand"
	"strings"
	"testing"
)

// testImage is a smooth-shading × piecewise-constant-albedo image with values in [0, 1].
func testImage(h, w int, seed int64) []float64 {
	r := rand.New(rand.NewSource(seed))
	alb := [][3]float64{{0.8, 0.3, 0.2}, {0.2, 0.6, 0.3}, {0.3, 0.3, 0.9}, {0.9, 0.9, 0.8}}
	cx, cy := make([]float64, 4), make([]float64, 4)
	for i := range cx {
		cx[i], cy[i] = r.Float64()*float64(w), r.Float64()*float64(h)
	}
	img := make([]float64, h*w*3)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			best, bd := 0, math.Inf(1)
			for i := range cx {
				d := math.Hypot(float64(x)-cx[i], float64(y)-cy[i])
				if d < bd {
					best, bd = i, d
				}
			}
			s := 0.35 + 0.6*(0.5+0.5*math.Sin(float64(x)/9)*math.Cos(float64(y)/13))
			for c := 0; c < 3; c++ {
				img[(y*w+x)*3+c] = alb[best][c] * s
			}
		}
	}
	return img
}

func meanAbsDiff(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += math.Abs(a[i] - b[i])
	}
	return s / float64(len(a))
}

func mustRun(t *testing.T, img []float64, h, w int, p Params, b Backend, workers int) *Result {
	t.Helper()
	res, err := Decompose(img, h, w, p, b, workers)
	if err != nil {
		t.Fatalf("%v: %v", b, err)
	}
	return res
}

func TestDefaultParamsMatchPaper(t *testing.T) {
	p := DefaultParams()
	if p.LambdaR != 0.001 || p.LambdaS != 0.01 || p.LambdaA != 0.06 || p.SBar != 0.5 || p.Mu0 != 1 ||
		p.MuFactor != 2 || p.EpsR != 0.001 || p.EpsS != 0.001 || p.Sigma != 1e-4 || p.Sparsity != L0 {
		t.Fatalf("defaults differ from the paper: %+v", p)
	}
}

func TestParamsValidate(t *testing.T) {
	bad := []func(*Params){
		func(p *Params) { p.LambdaR = -1 },
		func(p *Params) { p.LambdaS = math.NaN() },
		func(p *Params) { p.Mu0 = 0 },
		func(p *Params) { p.MuFactor = 0.5 },
		func(p *Params) { p.Sigma = 0 },
		func(p *Params) { p.MaxIter = 0 },
		func(p *Params) { p.EpsR = -0.1 },
		func(p *Params) { p.Sparsity = Sparsity(9) },
	}
	for i, mod := range bad {
		p := DefaultParams()
		mod(&p)
		if err := p.Validate(); err == nil {
			t.Errorf("case %d: invalid params accepted: %+v", i, p)
		}
	}
	if err := DefaultParams().Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestInputValidation(t *testing.T) {
	img := testImage(8, 8, 1)
	if _, err := Decompose(img[:10], 8, 8, DefaultParams(), Naive, 1); err == nil {
		t.Error("short input accepted")
	}
	img[5] = 1.5
	if _, err := Decompose(img, 8, 8, DefaultParams(), Naive, 1); err == nil || !strings.Contains(err.Error(), "[0, 1]") {
		t.Errorf("out-of-range input not rejected: %v", err)
	}
}

func TestParseBackend(t *testing.T) {
	for _, b := range AllBackends() {
		got, err := ParseBackend(b.String())
		if err != nil || got != b {
			t.Errorf("round trip %v: %v %v", b, got, err)
		}
	}
	if _, err := ParseBackend("go-quantum"); err == nil {
		t.Error("unknown backend accepted")
	}
}

func TestShadingConstraintAndShapes(t *testing.T) {
	h, w := 24, 32
	img := testImage(h, w, 3)
	res := mustRun(t, img, h, w, DefaultParams(), Naive, 1)
	if len(res.R) != h*w*3 || len(res.S) != h*w {
		t.Fatalf("output sizes %d %d", len(res.R), len(res.S))
	}
	for i := 0; i < h*w; i++ {
		m := math.Max(img[3*i], math.Max(img[3*i+1], img[3*i+2]))
		if res.S[i] < m-1e-12 {
			t.Fatalf("pixel %d: S=%g < max_c I=%g", i, res.S[i], m)
		}
	}
	if res.Iterations < 1 || len(res.EpsR) != res.Iterations || len(res.EpsS) != res.Iterations {
		t.Fatalf("history lengths: it=%d %d %d", res.Iterations, len(res.EpsR), len(res.EpsS))
	}
}

func TestFlatImageGivesConstantLayers(t *testing.T) {
	h, w := 16, 20
	img := make([]float64, h*w*3)
	for i := 0; i < h*w; i++ {
		img[3*i], img[3*i+1], img[3*i+2] = 0.4, 0.2, 0.1
	}
	res := mustRun(t, img, h, w, DefaultParams(), Naive, 1)
	for i := 1; i < h*w; i++ {
		if math.Abs(res.S[i]-res.S[0]) > 1e-9 || math.Abs(res.R[3*i]-res.R[0]) > 1e-9 {
			t.Fatalf("non-constant output at pixel %d", i)
		}
	}
}

func TestParallelMatchesNaive(t *testing.T) {
	h, w := 40, 60
	img := testImage(h, w, 5)
	a := mustRun(t, img, h, w, DefaultParams(), Naive, 1)
	b := mustRun(t, img, h, w, DefaultParams(), Parallel, 4)
	if d := meanAbsDiff(a.R, b.R) + meanAbsDiff(a.S, b.S); d > 1e-12 {
		t.Fatalf("go-parallel differs from go-naive: %g", d)
	}
	if a.Iterations != b.Iterations {
		t.Fatalf("iterations differ: %d vs %d", a.Iterations, b.Iterations)
	}
}

func TestSparsityVariantsRun(t *testing.T) {
	h, w := 16, 24
	img := testImage(h, w, 7)
	for _, s := range []Sparsity{L0, L1, L2} {
		p := DefaultParams()
		p.Sparsity = s
		res := mustRun(t, img, h, w, p, Naive, 1)
		for _, v := range res.R {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatalf("%v produced non-finite reflectance", s)
			}
		}
	}
}

func TestSoABackendsMatchNaive(t *testing.T) {
	cases := []struct {
		h, w int
		seed int64
	}{{40, 60, 11}, {97, 61, 12}, {48, 80, 13}}
	tol := map[Backend]float64{SoA64: 1e-9, SoA32: 2e-3, AVX2: 2e-3, AVX512: 2e-3}
	for _, c := range cases {
		img := testImage(c.h, c.w, c.seed)
		ref := mustRun(t, img, c.h, c.w, DefaultParams(), Naive, 1)
		for _, b := range []Backend{SoA64, SoA32, AVX2, AVX512} {
			if err := b.Available(); err != nil {
				t.Logf("skip %v: %v", b, err)
				continue
			}
			got := mustRun(t, img, c.h, c.w, DefaultParams(), b, 3)
			dr, ds := meanAbsDiff(ref.R, got.R), meanAbsDiff(ref.S, got.S)
			if dr > tol[b] || ds > tol[b] {
				t.Errorf("%dx%d %v: mean |ΔR|=%g |ΔS|=%g (tol %g)", c.h, c.w, b, dr, ds, tol[b])
			}
		}
	}
}

func TestUnavailableBackendIsAnError(t *testing.T) {
	for _, b := range AllBackends() {
		if b.Available() != nil {
			if _, err := Decompose(testImage(8, 8, 1), 8, 8, DefaultParams(), b, 1); err == nil {
				t.Errorf("%v is unavailable but Decompose did not fail", b)
			}
		}
	}
	if _, err := Decompose(testImage(8, 8, 1), 8, 8, DefaultParams(), Backend(42), 1); err == nil {
		t.Error("unknown backend accepted")
	}
}

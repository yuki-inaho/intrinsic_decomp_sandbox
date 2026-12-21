package star2020

import (
	"math"
	"slices"
	"testing"

	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/method"
)

func darkImage(h, w int) []float64 {
	img := make([]float64, h*w*3)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			a := [3]float64{0.8, 0.5, 0.3}
			if (x/7+y/9)%2 == 1 {
				a = [3]float64{0.3, 0.4, 0.7}
			}
			l := 0.04 + 0.3*math.Pow(float64(x)/float64(w), 2)
			for c := 0; c < 3; c++ {
				img[(y*w+x)*3+c] = a[c] * l
			}
		}
	}
	return img
}

func TestInterface(t *testing.T) {
	var m method.Method = Method{}
	if m.Name() != "star2020" || m.NumParams() != 11 || !slices.Equal(m.Backends(), []string{"go"}) {
		t.Fatal(m.Name(), m.NumParams(), m.Backends())
	}
	if m.Available("go") != nil || m.Available("go-avx2") == nil {
		t.Fatal("Available")
	}
}

func TestRejectsBadParams(t *testing.T) {
	m := Method{}
	img := darkImage(8, 8)
	for name, f := range map[string]func([]float64){
		"alpha<0":      func(v []float64) { v[0] = -1 },
		"gamma_s=0":    func(v []float64) { v[2] = 0 },
		"eps_w=0":      func(v []float64) { v[5] = 0 },
		"inner=0":      func(v []float64) { v[8] = 0 },
		"outer=1.5":    func(v []float64) { v[9] = 1.5 },
		"cg_max_iter0": func(v []float64) { v[10] = 0 },
	} {
		v := DefaultParams()
		f(v)
		if _, err := m.Decompose(img, 8, 8, v, "go", 1); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	if _, err := m.Decompose(img, 8, 8, DefaultParams()[:3], "go", 1); err == nil {
		t.Error("short params accepted")
	}
}

func TestWorkersDoNotChangeTheResult(t *testing.T) {
	h, w := 40, 56
	img := darkImage(h, w)
	a, err := Method{}.Decompose(img, h, w, DefaultParams(), "go", 1)
	if err != nil {
		t.Fatal(err)
	}
	b, err := Method{}.Decompose(img, h, w, DefaultParams(), "go", 4)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(a.R, b.R) || !slices.Equal(a.S, b.S) || a.Iterations != b.Iterations || b.Workers != 4 {
		t.Fatal("1 and 4 workers differ")
	}
	if a.Iterations < 1 || a.Iterations > 80 || a.History.Len() != a.Iterations {
		t.Fatal(a.Iterations, a.History.Len())
	}
	for i, s := range a.S {
		if !(s > 0) || math.IsNaN(a.R[3*i]) {
			t.Fatalf("pixel %d: S=%g R=%g", i, s, a.R[3*i])
		}
	}
}

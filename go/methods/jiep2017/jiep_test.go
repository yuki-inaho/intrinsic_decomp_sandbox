package jiep2017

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
	if m.Name() != "jiep2017" || m.NumParams() != 9 || !slices.Equal(m.Backends(), []string{"go"}) {
		t.Fatal(m.Name(), m.NumParams(), m.Backends())
	}
}

func TestRejectsBadParams(t *testing.T) {
	img := darkImage(8, 8)
	for name, f := range map[string]func([]float64){
		"lam<0":     func(v []float64) { v[2] = -1 },
		"eps_w=0":   func(v []float64) { v[4] = 0 },
		"sigma=0":   func(v []float64) { v[5] = 0 },
		"max_iter0": func(v []float64) { v[7] = 0 },
		"cg 2.5":    func(v []float64) { v[8] = 2.5 },
	} {
		v := DefaultParams()
		f(v)
		if _, err := (Method{}).Decompose(img, 8, 8, v, "go", 1); err == nil {
			t.Errorf("%s accepted", name)
		}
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
	if !slices.Equal(a.R, b.R) || !slices.Equal(a.S, b.S) || a.Iterations != b.Iterations {
		t.Fatal("1 and 4 workers differ")
	}
	if a.Iterations < 1 || a.Iterations > 20 {
		t.Fatal(a.Iterations)
	}
}

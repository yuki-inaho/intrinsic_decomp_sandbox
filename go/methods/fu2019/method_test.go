package fu2019

import (
	"slices"
	"testing"

	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/method"
)

func TestMethodAdapterMatchesDecompose(t *testing.T) {
	var m method.Method = Method{}
	if m.Name() != "fu2019" || m.NumParams() != 11 || !slices.Equal(m.HistoryNames(), []string{"eps_r", "eps_s"}) {
		t.Fatal(m.Name(), m.NumParams(), m.HistoryNames())
	}
	h, w := 20, 28
	img := testImage(h, w, 3)
	p := DefaultParams()
	p.MaxIter, p.Sparsity = 40, L1
	want := mustRun(t, img, h, w, p, SoA64, 2)
	got, err := m.Decompose(img, h, w, ParamsVector(p), "go-soa64", 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.R, want.R) || !slices.Equal(got.S, want.S) || got.Iterations != want.Iterations ||
		got.Converged != want.Converged || got.Workers != 2 ||
		!slices.Equal(got.History.Cols[0], want.EpsR) || !slices.Equal(got.History.Cols[1], want.EpsS) {
		t.Fatal("adapter result differs from Decompose")
	}
}

func TestMethodAdapterRejectsBadParams(t *testing.T) {
	m := Method{}
	img := testImage(8, 8, 1)
	good := ParamsVector(DefaultParams())
	cases := map[string]func([]float64) []float64{
		"short":        func(v []float64) []float64 { return v[:10] },
		"max_iter 2.5": func(v []float64) []float64 { v[9] = 2.5; return v },
		"sparsity 7":   func(v []float64) []float64 { v[10] = 7; return v },
		"negative λr":  func(v []float64) []float64 { v[0] = -1; return v },
	}
	for name, f := range cases {
		if _, err := m.Decompose(img, 8, 8, f(slices.Clone(good)), "go-naive", 1); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	if _, err := m.Decompose(img, 8, 8, good, "go-nope", 1); err == nil {
		t.Error("unknown backend accepted")
	}
}

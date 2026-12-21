package method

import (
	"math"
	"strings"
	"testing"
)

type fake struct{ name string }

func (f fake) Name() string             { return f.name }
func (f fake) NumParams() int           { return 2 }
func (f fake) HistoryNames() []string   { return []string{"a"} }
func (f fake) Backends() []string       { return []string{"go"} }
func (f fake) Available(b string) error { return CheckBackend(f, b) }
func (f fake) Decompose(img []float64, h, w int, params []float64, backend string, workers int) (*Result, error) {
	return nil, nil
}

func TestRegistry(t *testing.T) {
	r := NewRegistry()
	if err := r.Register(fake{"b"}); err != nil {
		t.Fatal(err)
	}
	if err := r.Register(fake{"a"}); err != nil {
		t.Fatal(err)
	}
	if err := r.Register(fake{"a"}); err == nil {
		t.Fatal("duplicate registration accepted")
	}
	if got := strings.Join(r.Names(), ","); got != "b,a" {
		t.Fatalf("Names() = %s, want registration order b,a", got)
	}
	if _, err := r.Lookup("zzz"); err == nil || !strings.Contains(err.Error(), "b, a") {
		t.Fatalf("unknown method error should list the known ones, got %v", err)
	}
	m, err := r.Lookup("a")
	if err != nil || m.Name() != "a" {
		t.Fatal(m, err)
	}
}

func TestCheckBackend(t *testing.T) {
	if err := CheckBackend(fake{"x"}, "go"); err != nil {
		t.Fatal(err)
	}
	if err := CheckBackend(fake{"x"}, "go-avx2"); err == nil {
		t.Fatal("unknown backend accepted")
	}
}

func TestValidateImage(t *testing.T) {
	ok := make([]float64, 2*3*3)
	if err := ValidateImage(ok, 2, 3); err != nil {
		t.Fatal(err)
	}
	bad := map[string]func() error{
		"small":  func() error { return ValidateImage(make([]float64, 3), 1, 1) },
		"length": func() error { return ValidateImage(ok, 3, 3) },
		"range":  func() error { v := append([]float64(nil), ok...); v[4] = 1.5; return ValidateImage(v, 2, 3) },
		"nan":    func() error { v := append([]float64(nil), ok...); v[0] = math.NaN(); return ValidateImage(v, 2, 3) },
	}
	for name, f := range bad {
		if f() == nil {
			t.Errorf("%s: invalid image accepted", name)
		}
	}
}

func TestValidateParams(t *testing.T) {
	if err := ValidateParams(fake{"x"}, []float64{1, 2}); err != nil {
		t.Fatal(err)
	}
	if err := ValidateParams(fake{"x"}, []float64{1}); err == nil {
		t.Fatal("wrong length accepted")
	}
	if err := ValidateParams(fake{"x"}, []float64{1, math.Inf(1)}); err == nil {
		t.Fatal("Inf accepted")
	}
}

func TestIntParam(t *testing.T) {
	if v, err := IntParam("k", 3, 1); err != nil || v != 3 {
		t.Fatal(v, err)
	}
	for _, v := range []float64{2.5, 0} {
		if _, err := IntParam("k", v, 1); err == nil {
			t.Errorf("IntParam(%g) accepted", v)
		}
	}
}

func TestWorkers(t *testing.T) {
	if Workers(3) != 3 || Workers(0) < 1 {
		t.Fatal(Workers(3), Workers(0))
	}
}

func TestNewHistory(t *testing.T) {
	h := NewHistory(2, 5)
	h.Append(1, 2)
	h.Append(3, 4)
	if h.Len() != 2 || h.Cols[0][1] != 3 || h.Cols[1][0] != 2 {
		t.Fatalf("%+v", h)
	}
}

func TestScalarChecks(t *testing.T) {
	if NonNegative("a", 0) != nil || NonNegative("a", -1) == nil || Positive("b", 0) == nil || Positive("b", 1) != nil {
		t.Fatal("scalar checks")
	}
	if FirstError(nil, Positive("x", -1), NonNegative("y", -1)).Error() != "method: x must be > 0, got -1" {
		t.Fatal("FirstError order")
	}
}

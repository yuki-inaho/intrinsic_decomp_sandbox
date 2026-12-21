package retinex

import (
	"math"
	"testing"

	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/method"
)

func TestRelChange(t *testing.T) {
	if RelChange([]float64{2}, []float64{1}) != 1 || RelChange([]float64{2}, []float64{0}) != 2 {
		t.Fatal("RelChange")
	}
}

func TestLoopStopsOnEitherTolerance(t *testing.T) {
	l, r := []float64{1}, []float64{1}
	k := 0
	step := func() { // L halves its change each time, R is constant after the first step
		k++
		l[0] += math.Pow(0.5, float64(k))
		if k == 1 {
			r[0] = 2
		}
	}
	h := method.NewHistory(2, 10)
	if !NewLoop(1).Run(l, r, step, 10, 0.01, &h) || h.Len() != 2 || h.Cols[1][1] != 0 {
		t.Fatalf("stopped after %d steps, history %+v", h.Len(), h)
	}
	h = method.NewHistory(2, 10)
	if NewLoop(1).Run([]float64{1}, []float64{1}, func() {}, 3, -1, &h) || h.Len() != 3 {
		t.Fatal("eps < 0 must run maxIter steps and report not converged")
	}
}

func TestRGBResultKeepsHue(t *testing.T) {
	img := []float64{0.2, 0.1, 0.05}
	res := RGBResult(img, []float64{0.2}, []float64{0.4}, []float64{0.5}, 0, true, method.NewHistory(2, 1), 1)
	if math.Abs(res.R[0]-0.5) > 1e-15 || math.Abs(res.R[1]-0.25) > 1e-15 || res.S[0] != 0.4 {
		t.Fatal(res.R, res.S)
	}
}

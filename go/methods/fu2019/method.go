package fu2019

import (
	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/method"
)

// Method adapts Decompose to method.Method. Its params vector has 11 values:
//
//	0 lambda_r  1 lambda_s  2 lambda_a  3 s_bar  4 mu0  5 mu_factor
//	6 eps_r     7 eps_s     8 sigma     9 max_iter (integer >= 1)  10 sparsity (0 L0, 1 L1, 2 L2)
type Method struct{}

var _ method.Method = Method{}

func (Method) Name() string           { return "fu2019" }
func (Method) NumParams() int         { return 11 }
func (Method) HistoryNames() []string { return []string{"eps_r", "eps_s"} }

func (Method) Backends() []string {
	names := make([]string, 0, len(AllBackends()))
	for _, b := range AllBackends() {
		names = append(names, b.String())
	}
	return names
}

func (Method) Available(backend string) error {
	b, err := ParseBackend(backend)
	if err != nil {
		return err
	}
	return b.Available()
}

// ParamsVector is the inverse of the params layout above.
func ParamsVector(p Params) []float64 {
	return []float64{p.LambdaR, p.LambdaS, p.LambdaA, p.SBar, p.Mu0, p.MuFactor, p.EpsR, p.EpsS, p.Sigma,
		float64(p.MaxIter), float64(p.Sparsity)}
}

func paramsFromVector(m Method, v []float64) (Params, error) {
	if err := method.ValidateParams(m, v); err != nil {
		return Params{}, err
	}
	maxIter, err := method.IntParam("max_iter", v[9], 1)
	if err != nil {
		return Params{}, err
	}
	sp, err := method.IntParam("sparsity", v[10], 0)
	if err != nil {
		return Params{}, err
	}
	return Params{LambdaR: v[0], LambdaS: v[1], LambdaA: v[2], SBar: v[3], Mu0: v[4], MuFactor: v[5],
		EpsR: v[6], EpsS: v[7], Sigma: v[8], MaxIter: maxIter, Sparsity: Sparsity(sp)}, nil
}

func (m Method) Decompose(img []float64, h, w int, params []float64, backend string, workers int) (*method.Result, error) {
	b, err := ParseBackend(backend)
	if err != nil {
		return nil, err
	}
	p, err := paramsFromVector(m, params)
	if err != nil {
		return nil, err
	}
	res, err := Decompose(img, h, w, p, b, workers)
	if err != nil {
		return nil, err
	}
	return &method.Result{R: res.R, S: res.S, Iterations: res.Iterations, Converged: res.Converged,
		History: method.History{Cols: [][]float64{res.EpsR, res.EpsS}}, Workers: res.Workers}, nil
}

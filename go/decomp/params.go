// Package decomp implements the intrinsic image decomposition of Fu, Zhang and Xiao,
// "Towards High-Quality Intrinsic Images in the Wild" (ICME 2019): an image I is
// split into RGB reflectance R and grey shading S (I = R × S, I ≤ S) by minimising
//
//	||I - R×S||² + λs||∇S||² + λa||S - s̄||² + λr{||G||₀ + μ||∇R - G + X||²}
//
// with the ADMM / FFT scheme of the paper (Eqs. 8-14). See docs/algorithm.md for the
// equations and for the points where the paper is ambiguous and how they are read.
package decomp

import (
	"fmt"
	"math"
)

// Sparsity selects the reflectance-gradient penalty (Table 1 of the paper compares them).
type Sparsity int

const (
	L0 Sparsity = iota // ||G||₀: hard threshold (the paper's method)
	L1                 // ||G||₁: soft threshold
	L2                 // ||G||₂²: shrinkage
)

func (s Sparsity) String() string {
	switch s {
	case L0:
		return "l0"
	case L1:
		return "l1"
	case L2:
		return "l2"
	}
	return fmt.Sprintf("Sparsity(%d)", int(s))
}

// Params are the model and solver parameters. Field names follow the paper.
type Params struct {
	LambdaR, LambdaS, LambdaA float64 // λr, λs, λa
	SBar                      float64 // s̄, target shading level of the absolute scale term
	Mu0, MuFactor             float64 // μ⁰ and the per-iteration factor (μᵏ = factor·μᵏ⁻¹)
	EpsR, EpsS                float64 // ε1, ε2: stop when both relative changes are at or below them
	Sigma                     float64 // σ in the divisions I/(S+σ), I/(R+σ)
	MaxIter                   int     // safety cap on iterations (not in the paper)
	Sparsity                  Sparsity
}

// DefaultParams returns the paper's settings (§3.4) and MaxIter = 100.
func DefaultParams() Params {
	return Params{LambdaR: 0.001, LambdaS: 0.01, LambdaA: 0.06, SBar: 0.5, Mu0: 1, MuFactor: 2,
		EpsR: 0.001, EpsS: 0.001, Sigma: 1e-4, MaxIter: 100, Sparsity: L0}
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// Validate reports the first invalid field.
func (p Params) Validate() error {
	for name, v := range map[string]float64{"LambdaR": p.LambdaR, "LambdaS": p.LambdaS, "LambdaA": p.LambdaA,
		"SBar": p.SBar, "EpsR": p.EpsR, "EpsS": p.EpsS} {
		if !finite(v) || v < 0 {
			return fmt.Errorf("decomp: %s must be finite and >= 0, got %g", name, v)
		}
	}
	if !finite(p.Mu0) || p.Mu0 <= 0 {
		return fmt.Errorf("decomp: Mu0 must be > 0, got %g", p.Mu0)
	}
	if !finite(p.MuFactor) || p.MuFactor < 1 {
		return fmt.Errorf("decomp: MuFactor must be >= 1, got %g", p.MuFactor)
	}
	if !finite(p.Sigma) || p.Sigma <= 0 {
		return fmt.Errorf("decomp: Sigma must be > 0, got %g", p.Sigma)
	}
	if p.MaxIter < 1 {
		return fmt.Errorf("decomp: MaxIter must be >= 1, got %d", p.MaxIter)
	}
	if p.Sparsity < L0 || p.Sparsity > L2 {
		return fmt.Errorf("decomp: unknown sparsity %d", int(p.Sparsity))
	}
	return nil
}

// Package method defines what every decomposition method provides, so that the C API
// (package capi) and the Python wrapper depend on this abstraction and not on any one
// method. A method splits an H×W×3 image I in [0, 1] into RGB reflectance R and grey
// shading (illumination) S with I ≈ R × S.
//
// Adding a method means writing one package that implements Method and adding one
// Register call in capi. Nothing else changes (docs/architecture.md).
package method

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"strings"
)

// History holds per-iteration convergence measures, one column per name in
// Method.HistoryNames (for example the relative changes of R and S).
type History struct {
	Cols [][]float64
}

// NewHistory makes an empty history with ncols columns and room for capacity rows.
func NewHistory(ncols, capacity int) History {
	h := History{Cols: make([][]float64, ncols)}
	for i := range h.Cols {
		h.Cols[i] = make([]float64, 0, capacity)
	}
	return h
}

// Append adds one row; it must have one value per column.
func (h *History) Append(row ...float64) {
	if len(row) != len(h.Cols) {
		panic(fmt.Sprintf("method: history row has %d values, want %d", len(row), len(h.Cols)))
	}
	for i, v := range row {
		h.Cols[i] = append(h.Cols[i], v)
	}
}

// Len is the number of rows (iterations recorded).
func (h History) Len() int {
	if len(h.Cols) == 0 {
		return 0
	}
	return len(h.Cols[0])
}

// Result of a decomposition. R is H×W×3 (interleaved RGB, row-major), S is H×W.
type Result struct {
	R, S       []float64
	Iterations int
	Converged  bool // false if the iteration cap was reached first
	History    History
	Workers    int // goroutines actually used
}

// Method is one decomposition algorithm with one or more backends.
type Method interface {
	// Name is the identifier used by the C API and Python, e.g. "fu2019".
	Name() string
	// NumParams is the length of the params slice that Decompose takes. Its order is
	// documented by each method and mirrored by the Python Params class.
	NumParams() int
	// HistoryNames names the columns of Result.History.
	HistoryNames() []string
	// Backends lists every backend name, available on this CPU or not.
	Backends() []string
	// Available returns nil if the backend can run here, else the reason it cannot.
	Available(backend string) error
	// Decompose runs the method. workers <= 0 means runtime.NumCPU().
	Decompose(img []float64, h, w int, params []float64, backend string, workers int) (*Result, error)
}

// Registry maps names to methods and keeps registration order.
type Registry struct {
	byName map[string]Method
	order  []string
}

// NewRegistry returns an empty registry.
func NewRegistry() *Registry { return &Registry{byName: map[string]Method{}} }

// Register adds m; a second method with the same name is an error.
func (r *Registry) Register(m Method) error {
	if _, dup := r.byName[m.Name()]; dup {
		return fmt.Errorf("method: %q is already registered", m.Name())
	}
	r.byName[m.Name()] = m
	r.order = append(r.order, m.Name())
	return nil
}

// Lookup returns the method called name, or an error listing the known names.
func (r *Registry) Lookup(name string) (Method, error) {
	if m, ok := r.byName[name]; ok {
		return m, nil
	}
	return nil, fmt.Errorf("method: unknown method %q (known: %s)", name, strings.Join(r.order, ", "))
}

// Names lists the registered methods in registration order.
func (r *Registry) Names() []string { return slices.Clone(r.order) }

// CheckBackend reports an error if backend is not one of m.Backends().
func CheckBackend(m Method, backend string) error {
	if slices.Contains(m.Backends(), backend) {
		return nil
	}
	return fmt.Errorf("method: %s has no backend %q (choose one of %s)", m.Name(), backend,
		strings.Join(m.Backends(), ", "))
}

// ValidateImage checks the shape and the [0, 1] range of an interleaved RGB image.
func ValidateImage(img []float64, h, w int) error {
	if h < 2 || w < 2 {
		return fmt.Errorf("method: image must be at least 2x2, got %dx%d", h, w)
	}
	if len(img) != h*w*3 {
		return fmt.Errorf("method: image has %d values, want H*W*3 = %d", len(img), h*w*3)
	}
	for i, v := range img {
		if !(v >= 0 && v <= 1) {
			return fmt.Errorf("method: image value %g at index %d is outside [0, 1]", v, i)
		}
	}
	return nil
}

// ValidateParams checks the length of params and that every value is finite.
func ValidateParams(m Method, params []float64) error {
	if len(params) != m.NumParams() {
		return fmt.Errorf("method: %s takes %d params, got %d", m.Name(), m.NumParams(), len(params))
	}
	for i, v := range params {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("method: %s param %d is not finite (%g)", m.Name(), i, v)
		}
	}
	return nil
}

// IntParam converts a params value that must be an integer >= min.
func IntParam(name string, v float64, min int) (int, error) {
	if v != math.Trunc(v) || v < float64(min) {
		return 0, fmt.Errorf("method: %s must be an integer >= %d, got %g", name, min, v)
	}
	return int(v), nil
}

// Workers resolves a requested goroutine count (<= 0 means runtime.NumCPU()).
func Workers(n int) int {
	if n <= 0 {
		return runtime.NumCPU()
	}
	return n
}

// NonNegative reports an error unless v >= 0.
func NonNegative(name string, v float64) error {
	if v >= 0 {
		return nil
	}
	return fmt.Errorf("method: %s must be >= 0, got %g", name, v)
}

// Positive reports an error unless v > 0.
func Positive(name string, v float64) error {
	if v > 0 {
		return nil
	}
	return fmt.Errorf("method: %s must be > 0, got %g", name, v)
}

// FirstError returns the first non-nil error.
func FirstError(errs ...error) error {
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	return nil
}

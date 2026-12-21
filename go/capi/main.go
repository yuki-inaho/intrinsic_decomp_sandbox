// Command capi is built with -buildmode=c-shared into libintrinsicdecomp.so, the C ABI
// that the Python package loads with ctypes. All functions return 0 on success and
// -1 on error; idc_last_error then describes the error.
package main

/*
#include <stdlib.h>
*/
import "C"

import (
	"sync"
	"unsafe"

	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/methods/fu2019"
)

// Version of the C ABI and of the solver.
const Version = "0.1.0"

// NumParams is the length of the params array of idc_decompose.
const NumParams = 9

var (
	errMu   sync.Mutex
	lastErr *C.char
	version = C.CString(Version)
)

func setError(err error) C.int {
	errMu.Lock()
	defer errMu.Unlock()
	if lastErr != nil {
		C.free(unsafe.Pointer(lastErr))
	}
	lastErr = C.CString(err.Error())
	return -1
}

//export idc_version
func idc_version() *C.char { return version }

//export idc_last_error
func idc_last_error() *C.char {
	errMu.Lock()
	defer errMu.Unlock()
	return lastErr
}

//export idc_backend_available
func idc_backend_available(name *C.char) C.int {
	b, err := fu2019.ParseBackend(C.GoString(name))
	if err != nil {
		return setError(err)
	}
	if err := b.Available(); err != nil {
		return setError(err)
	}
	return 0
}

// idc_decompose runs the solver.
//
//	img       H*W*3 doubles, interleaved RGB, values in [0, 1]
//	params    9 doubles: lambda_r, lambda_s, lambda_a, s_bar, mu0, mu_factor, eps_r, eps_s, sigma
//	max_iter  iteration cap; eps_r_out / eps_s_out must hold max_iter doubles
//	sparsity  0 = L0, 1 = L1, 2 = L2
//	backend   backend name, e.g. "go-avx2"
//	workers   goroutines (<= 0: number of CPUs)
//	r_out     H*W*3 doubles, s_out H*W doubles
//	info_out  3 ints: iterations, converged (0/1), workers used
//
//export idc_decompose
func idc_decompose(img *C.double, h, w C.int, params *C.double, maxIter, sparsity C.int, backend *C.char, workers C.int,
	rOut, sOut, epsROut, epsSOut *C.double, infoOut *C.int) C.int {
	b, err := fu2019.ParseBackend(C.GoString(backend))
	if err != nil {
		return setError(err)
	}
	if h < 2 || w < 2 || maxIter < 1 {
		return setError(errorf("invalid size %dx%d or max_iter %d", int(h), int(w), int(maxIter)))
	}
	n := int(h) * int(w)
	pv := unsafe.Slice((*float64)(unsafe.Pointer(params)), NumParams)
	p := fu2019.Params{LambdaR: pv[0], LambdaS: pv[1], LambdaA: pv[2], SBar: pv[3], Mu0: pv[4], MuFactor: pv[5],
		EpsR: pv[6], EpsS: pv[7], Sigma: pv[8], MaxIter: int(maxIter), Sparsity: fu2019.Sparsity(sparsity)}
	in := unsafe.Slice((*float64)(unsafe.Pointer(img)), 3*n)
	res, err := fu2019.Decompose(in, int(h), int(w), p, b, int(workers))
	if err != nil {
		return setError(err)
	}
	copy(unsafe.Slice((*float64)(unsafe.Pointer(rOut)), 3*n), res.R)
	copy(unsafe.Slice((*float64)(unsafe.Pointer(sOut)), n), res.S)
	copy(unsafe.Slice((*float64)(unsafe.Pointer(epsROut)), int(maxIter)), res.EpsR)
	copy(unsafe.Slice((*float64)(unsafe.Pointer(epsSOut)), int(maxIter)), res.EpsS)
	info := unsafe.Slice((*C.int)(unsafe.Pointer(infoOut)), 3)
	info[0] = C.int(res.Iterations)
	info[1] = 0
	if res.Converged {
		info[1] = 1
	}
	info[2] = C.int(res.Workers)
	return 0
}

func main() {}

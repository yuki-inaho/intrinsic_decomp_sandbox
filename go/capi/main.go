// Command capi is built with -buildmode=c-shared into libintrinsicdecomp.so, the C ABI
// that the Python package loads with ctypes. It knows methods only through the
// method.Method interface (see registry.go). Functions returning int return 0 on
// success and -1 on error; idc_last_error then describes the error.
package main

/*
#include <stdlib.h>
*/
import "C"

import (
	"strings"
	"sync"
	"unsafe"

	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/method"
)

// Version of the C ABI.
const Version = "0.2.0"

var (
	registry = newRegistry()

	errMu   sync.Mutex
	lastErr *C.char

	strMu    sync.Mutex
	cstrings = map[string]*C.char{} // interned C strings returned to the caller (never freed)
)

func cstr(s string) *C.char {
	strMu.Lock()
	defer strMu.Unlock()
	if p, ok := cstrings[s]; ok {
		return p
	}
	p := C.CString(s)
	cstrings[s] = p
	return p
}

func setError(err error) C.int {
	errMu.Lock()
	defer errMu.Unlock()
	if lastErr != nil {
		C.free(unsafe.Pointer(lastErr))
	}
	lastErr = C.CString(err.Error())
	return -1
}

func lookup(name *C.char) (method.Method, error) { return registry.Lookup(C.GoString(name)) }

//export idc_version
func idc_version() *C.char { return cstr(Version) }

//export idc_last_error
func idc_last_error() *C.char {
	errMu.Lock()
	defer errMu.Unlock()
	return lastErr
}

// idc_method_names returns the registered methods, comma-separated.
//
//export idc_method_names
func idc_method_names() *C.char { return cstr(strings.Join(registry.Names(), ",")) }

// idc_method_info writes the params-vector length and the number of history columns.
//
//export idc_method_info
func idc_method_info(name *C.char, nParams, nHist *C.int) C.int {
	m, err := lookup(name)
	if err != nil {
		return setError(err)
	}
	*nParams, *nHist = C.int(m.NumParams()), C.int(len(m.HistoryNames()))
	return 0
}

// idc_backends returns the method's backends, comma-separated (NULL on error).
//
//export idc_backends
func idc_backends(name *C.char) *C.char {
	m, err := lookup(name)
	if err != nil {
		setError(err)
		return nil
	}
	return cstr(strings.Join(m.Backends(), ","))
}

// idc_history_names returns the names of the history columns, comma-separated (NULL on error).
//
//export idc_history_names
func idc_history_names(name *C.char) *C.char {
	m, err := lookup(name)
	if err != nil {
		setError(err)
		return nil
	}
	return cstr(strings.Join(m.HistoryNames(), ","))
}

//export idc_backend_available
func idc_backend_available(name, backend *C.char) C.int {
	m, err := lookup(name)
	if err != nil {
		return setError(err)
	}
	if err := method.CheckBackend(m, C.GoString(backend)); err != nil {
		return setError(err)
	}
	if err := m.Available(C.GoString(backend)); err != nil {
		return setError(err)
	}
	return 0
}

// idc_decompose runs a method.
//
//	img       H*W*3 doubles, interleaved RGB, values in [0, 1]
//	params    nparams doubles in the method's documented order
//	r_out     H*W*3 doubles; s_out H*W doubles
//	hist_out  nhist*hist_cap doubles, column c at hist_out[c*hist_cap:]; rows beyond
//	          hist_cap are dropped (info_out[0] still reports every iteration)
//	info_out  3 ints: iterations, converged (0/1), workers used
//
//export idc_decompose
func idc_decompose(name, backend *C.char, workers C.int, img *C.double, h, w C.int, params *C.double, nparams C.int,
	rOut, sOut, histOut *C.double, histCap C.int, infoOut *C.int) C.int {
	m, err := lookup(name)
	if err != nil {
		return setError(err)
	}
	if h < 2 || w < 2 || nparams < 0 || histCap < 0 {
		return setError(errorf("invalid size %dx%d, nparams %d or hist_cap %d", int(h), int(w), int(nparams), int(histCap)))
	}
	n := int(h) * int(w)
	in := unsafe.Slice((*float64)(unsafe.Pointer(img)), 3*n)
	var pv []float64
	if nparams > 0 {
		pv = unsafe.Slice((*float64)(unsafe.Pointer(params)), int(nparams))
	}
	if err := method.CheckBackend(m, C.GoString(backend)); err != nil {
		return setError(err)
	}
	res, err := m.Decompose(in, int(h), int(w), pv, C.GoString(backend), int(workers))
	if err != nil {
		return setError(err)
	}
	copy(unsafe.Slice((*float64)(unsafe.Pointer(rOut)), 3*n), res.R)
	copy(unsafe.Slice((*float64)(unsafe.Pointer(sOut)), n), res.S)
	if histCap > 0 && len(res.History.Cols) > 0 {
		hist := unsafe.Slice((*float64)(unsafe.Pointer(histOut)), len(res.History.Cols)*int(histCap))
		for c, col := range res.History.Cols {
			copy(hist[c*int(histCap):(c+1)*int(histCap)], col)
		}
	}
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

package main

import (
	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/method"
	"github.com/yuki-inaho/intrinsic_decomp_sandbox/go/methods/fu2019"
)

// newRegistry lists every method exposed by the C API: one line per method.
func newRegistry() *method.Registry {
	r := method.NewRegistry()
	for _, m := range []method.Method{
		fu2019.Method{},
	} {
		if err := r.Register(m); err != nil {
			panic(err)
		}
	}
	return r
}

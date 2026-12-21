// Package par has the small parallel-for helper shared by the solver backends.
package par

import "sync"

// For splits [0, n) into at most `workers` contiguous ranges of at least `grain`
// items and runs body(lo, hi) on each range in its own goroutine, waiting for all.
// With workers <= 1 (or a single range) body runs on the calling goroutine.
func For(n, workers, grain int, body func(lo, hi int)) {
	if n <= 0 {
		return
	}
	if grain < 1 {
		grain = 1
	}
	chunks := workers
	if maxChunks := (n + grain - 1) / grain; chunks > maxChunks {
		chunks = maxChunks
	}
	if chunks <= 1 {
		body(0, n)
		return
	}
	var wg sync.WaitGroup
	for c := 0; c < chunks; c++ {
		lo, hi := c*n/chunks, (c+1)*n/chunks
		wg.Add(1)
		go func() {
			defer wg.Done()
			body(lo, hi)
		}()
	}
	wg.Wait()
}

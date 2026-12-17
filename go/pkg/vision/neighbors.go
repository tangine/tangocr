package vision

import (
	"fmt"
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
	"runtime"
	"strconv"
	"sync"
)

// Neighbors measures support, without choosing a winning label.
// Use the 256 pooled spatial features, retaining their relative intensities.
func Neighbors(ctx toulmin.Context, b toulmin.Backing) error {
	train, err := toulmin.Arg[[][587]float32](ctx, b, "reference")
	if err != nil {
		return err
	}
	query, err := toulmin.Arg[[][587]float32](ctx, b, "features")
	if err != nil {
		return err
	}
	labels, err := toulmin.Arg[[]byte](ctx, b, "labels")
	if err != nil {
		return err
	}
	k, err := toulmin.Arg[int64](ctx, b, "count")
	if err != nil {
		return err
	}
	if len(train) != len(labels) || k < 1 || k > int64(len(labels)) {
		return fmt.Errorf("invalid reference or neighbor count")
	}
	ref := make([][256]float32, len(train))
	for i := range train {
		copy(ref[i][:], train[i][331:])
	}
	samples := make([]any, len(query))
	jobs := make(chan int)
	var wg sync.WaitGroup
	for range min(12, runtime.GOMAXPROCS(0), len(query)) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				votes := nearest(ref, labels, (*[256]float32)(query[i][331:]), int(k))
				for j, v := range query[i] {
					votes["f"+strconv.Itoa(j)] = v
				}
				samples[i] = votes
			}
		}()
	}
	for i := range query {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	return b.Set(ctx, "samples", samples)
}

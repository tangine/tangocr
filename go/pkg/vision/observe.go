package vision

import (
	"github.com/toulminhq/tangocr/go/pkg/codeblock"
	"runtime"
	"sync"
)

type support []map[byte]float64

func observe(train, labels, query []byte, k int, skew, decay float64, ridge bool) support {
	descriptor, measure := codeblock.StrokeHistogram, strokeWeights
	if ridge {
		descriptor, measure = func(img *codeblock.Image, f float64) [300]float32 { return codeblock.NormalizedHistogram(img, f) }, ridgeWeights
	}
	ref := make([][300]float32, len(labels))
	for i := range ref {
		ref[i] = descriptor((*codeblock.Image)(train[i*784:]), skew)
	}
	out := make(support, len(query)/784)
	workers := min(12, runtime.GOMAXPROCS(0), len(out))
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := range workers {
		go func() {
			defer wg.Done()
			for i := w; i < len(out); i += workers {
				h := descriptor((*codeblock.Image)(query[i*784:]), skew)
				out[i] = measure(ref, labels, &h, k, decay)
			}
		}()
	}
	wg.Wait()
	return out
}

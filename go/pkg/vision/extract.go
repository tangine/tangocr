package vision

import (
	"fmt"
	"github.com/toulminhq/tangocr/go/pkg/codeblock"
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
	"runtime"
	"sync"
)

func Extract(ctx toulmin.Context, b toulmin.Backing) error {
	raw, err := toulmin.Arg[[]byte](ctx, b, "pixels")
	if err != nil {
		return err
	}
	if len(raw) == 0 || len(raw)%784 != 0 {
		return fmt.Errorf("expected 28x28 grayscale images")
	}
	result := make([][587]float32, len(raw)/784)
	var batches []map[string][]float64
	if b.Find("out:trajectory") != nil {
		batches = make([]map[string][]float64, (len(result)+199)/200)
	}
	var wg sync.WaitGroup
	jobs := make(chan int)
	for range min(8, runtime.GOMAXPROCS(0), (len(result)+199)/200) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for offset := range jobs {
				imgs := make([]codeblock.Image, min(200, len(result)-offset))
				for i := range imgs {
					copy(imgs[i][:], raw[(offset+i)*784:])
				}
				var cols map[string][]float64
				if batches != nil {
					cols = make(map[string][]float64)
					batches[offset/200] = cols
				}
				for j, x := range codeblock.Extract(imgs, cols) {
					result[offset+j] = x
				}
			}
		}()
	}
	for i := 0; i < len(result); i += 200 {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	if batches != nil {
		all := make(map[string][]float64, len(batches[0]))
		for key := range batches[0] {
			values := make([]float64, len(result))
			for i, chunk := range batches {
				copy(values[i*200:], chunk[key])
			}
			all[key] = values
		}
		if err := b.Set(ctx, "trajectory", all); err != nil {
			return err
		}
	}
	return b.Set(ctx, "features", result)
}

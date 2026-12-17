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
				for j, x := range codeblock.Extract(imgs) {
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
	return b.Set(ctx, "features", result)
}

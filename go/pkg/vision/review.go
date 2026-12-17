package vision

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/toulminhq/tangocr/go/pkg/codeblock"
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
)

type reviewEvidence struct{ grid, rotation [3][10]float64 }

func reviewScores(ctx toulmin.Context, b toulmin.Backing, labels []byte, n int) ([]reviewEvidence, error) {
	ref, err := toulmin.Arg[[]byte](ctx, b, "reference")
	if err != nil {
		return nil, err
	}
	pixels, err := toulmin.Arg[[]byte](ctx, b, "pixels")
	if err != nil {
		return nil, err
	}
	data, err := toulmin.Arg[[]byte](ctx, b, "review")
	if err != nil {
		return nil, err
	}
	if len(ref) != len(labels)*784 || len(pixels) != n*784 || len(data) != 32+240*len(labels) {
		return nil, fmt.Errorf("inconsistent review data")
	}
	for _, d := range labels {
		if d > 9 {
			return nil, fmt.Errorf("invalid digit %d", d)
		}
	}
	h := sha256.New()
	h.Write(ref)
	h.Write(labels)
	h.Write(data[32:])
	if !bytes.Equal(data[:32], h.Sum(nil)) {
		return nil, fmt.Errorf("review coefficients do not match training data")
	}
	r := bytes.NewReader(data[32:])
	out := make([]reviewEvidence, n)
	rows := make([][1604]float32, len(labels))
	grid, rot := make([][10]float32, len(labels)), make([][10]float32, len(labels))
	for j := range 3 {
		for _, weights := range [][][10]float32{grid, rot} {
			if err := binary.Read(r, binary.LittleEndian, weights); err != nil {
				return nil, err
			}
		}
		fraction := float64(j) / 2
		reviewParallel(len(rows), func(i int) {
			codeblock.NormalizedHistogram((*codeblock.Image)(ref[784*i:]), fraction, &rows[i])
		})
		reviewParallel(n, func(i int) {
			var x [1604]float32
			codeblock.NormalizedHistogram((*codeblock.Image)(pixels[784*i:]), fraction, &x)
			for k := range rows {
				a := math.Exp(5 * (innerProduct(x[:716], rows[k][:716]) - 1))
				c := math.Exp(5 * (innerProduct(x[716:], rows[k][716:]) - 1))
				for d := range 10 {
					out[i].grid[j][d] += a * float64(grid[k][d])
					out[i].rotation[j][d] += c * float64(rot[k][d])
				}
			}
		})
	}
	return out, nil
}

func reviewParallel(n int, f func(int)) {
	var wg sync.WaitGroup
	workers := min(12, runtime.GOMAXPROCS(0))
	for w := range workers {
		wg.Go(func() {
			for i := w; i < n; i += workers {
				f(i)
			}
		})
	}
	wg.Wait()
}

func bestExcept(scores [10]float64, skip int) int {
	best, tied := -1, false
	for d, v := range scores {
		if d == skip {
			continue
		}
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return -1
		}
		if best < 0 || v > scores[best] {
			best, tied = d, false
		} else if v == scores[best] {
			tied = true
		}
	}
	if tied {
		return -1
	}
	return best
}

func (e *reviewEvidence) measure(opt map[string]any, base [10]float64, d int) {
	alt := bestExcept(base, d)
	if alt < 0 {
		return
	}
	var grids, rotations int64
	var gap float64
	for j := range 3 {
		if bestExcept(e.grid[j], -1) == alt {
			grids++
		}
		if bestExcept(e.rotation[j], -1) == alt {
			rotations++
		}
		gap += e.rotation[j][alt] - e.rotation[j][d]
	}
	opt["runner"] = int64(alt)
	opt["base-gap"] = (base[d] - base[alt]) / 3
	opt["grid-votes"] = grids
	opt["rotation-votes"] = rotations
	opt["rotation-gap"] = gap / 3
}

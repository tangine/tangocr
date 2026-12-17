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

const (
	spatialSize = 64 * 7 * 7
	layeredSize = spatialSize + 857
)

type extraFit struct {
	mean, sd   [layeredSize]float32
	aux, joint [][10]float32
}
type extraVector struct {
	aux [layeredSize]float32
	hog [900]float32
}
type margins struct {
	aux, joint    [10]float64
	upperContrast float64
}

func readExtra(ref, labels, data []byte) (*extraFit, error) {
	n := len(labels)
	if n == 0 || len(ref) != 784*n || len(data) != 32+layeredSize*8+n*80 {
		return nil, fmt.Errorf("inconsistent extra ridge data")
	}
	h := sha256.New()
	h.Write(ref)
	h.Write(labels)
	h.Write(data[32:])
	if !bytes.Equal(data[:32], h.Sum(nil)) {
		return nil, fmt.Errorf("extra ridge coefficients do not match training data")
	}
	m := &extraFit{aux: make([][10]float32, n), joint: make([][10]float32, n)}
	r := bytes.NewReader(data[32:])
	for _, p := range []any{&m.mean, &m.sd, m.aux, m.joint} {
		if err := binary.Read(r, binary.LittleEndian, p); err != nil {
			return nil, err
		}
	}
	for _, s := range m.sd {
		if !(s > 0) {
			return nil, fmt.Errorf("invalid feature scale")
		}
	}
	return m, nil
}

// Keep consecutive batches of 200, matching the spatial normalization at fit time.
func (m *extraFit) vectors(pixels []byte) []extraVector {
	out := make([]extraVector, len(pixels)/784)
	workers := min(8, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() {
			for start := w * 200; start < len(out); start += workers * 200 {
				imgs := make([]codeblock.Image, min(200, len(out)-start))
				for i := range imgs {
					copy(imgs[i][:], pixels[(start+i)*784:])
				}
				graph := make([][857]float32, len(imgs))
				space := codeblock.SpatialMaps(imgs, graph)
				for i := range space {
					v := &out[start+i]
					for j := range space[i] {
						copy(v.aux[49*j:], space[i][j][:])
					}
					copy(v.aux[spatialSize:], graph[i][:])
					for j, x := range v.aux {
						v.aux[j] = min(4, max(-4, (x-m.mean[j])/m.sd[j]))
					}
					normalizeGroup(v.aux[:spatialSize])
					normalizeGroup(v.aux[spatialSize:])
					for j := range 3 {
						a := codeblock.NormalizedHistogram(&imgs[i], float64(j)/2)
						copy(v.hog[j*300:], a[:])
					}
				}
			}
		})
	}
	wg.Wait()
	return out
}

func normalizeGroup(x []float32) {
	k := float32(1 / max(1e-12, math.Sqrt(innerProduct(x, x))))
	for j := range x {
		x[j] *= k
	}
}

func innerProduct(x, y []float32) float64 {
	var a, b, c, d float64
	j := 0
	for ; j+3 < len(x); j += 4 {
		a += float64(x[j]) * float64(y[j])
		b += float64(x[j+1]) * float64(y[j+1])
		c += float64(x[j+2]) * float64(y[j+2])
		d += float64(x[j+3]) * float64(y[j+3])
	}
	for ; j < len(x); j++ {
		a += float64(x[j]) * float64(y[j])
	}
	return a + b + c + d
}

func gaps(scores [10]float64) (out [10]float64) {
	for i, s := range scores {
		best := math.Inf(-1)
		for j, t := range scores {
			if i != j {
				best = max(best, t)
			}
		}
		out[i] = s - best
	}
	return
}

func (m *extraFit) measure(q *extraVector, train []extraVector) margins {
	var aux, joint [10]float64
	for i := range train {
		t := &train[i]
		space := innerProduct(q.aux[:spatialSize], t.aux[:spatialSize])
		graph := innerProduct(q.aux[spatialSize:], t.aux[spatialSize:])
		h := innerProduct(q.hog[:], t.hog[:]) / 3
		u, v := math.Exp(3*(.80*space+.20*graph-1)), math.Exp(5*(.598*h+.322*space+.08*graph-1))
		for j := range 10 {
			aux[j] += u * float64(m.aux[i][j])
			joint[j] += v * float64(m.joint[i][j])
		}
	}
	// Signed contrast across five upper-center cells of the normalized 7×7 maps.
	x := q.aux[:spatialSize]
	contrast := (float64(x[1229]) + float64(x[2355]) + float64(x[3042]) - float64(x[941]) + float64(x[2551])) / 5
	return margins{aux: gaps(aux), joint: gaps(joint), upperContrast: contrast}
}

func extraMargins(ctx toulmin.Context, b toulmin.Backing, labels []byte, n int) ([]margins, error) {
	ref, err := toulmin.Arg[[]byte](ctx, b, "reference")
	if err != nil {
		return nil, err
	}
	query, err := toulmin.Arg[[]byte](ctx, b, "pixels")
	if err != nil {
		return nil, err
	}
	data, err := toulmin.Arg[[]byte](ctx, b, "extra")
	if err != nil {
		return nil, err
	}
	if len(query) != 784*n {
		return nil, fmt.Errorf("inconsistent query length")
	}
	for _, label := range labels {
		if label >= 10 {
			return nil, fmt.Errorf("invalid digit %d", label)
		}
	}
	model, err := readExtra(ref, labels, data)
	if err != nil {
		return nil, err
	}
	train, test := model.vectors(ref), model.vectors(query)
	out := make([]margins, n)
	workers := min(12, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() {
			for i := w; i < n; i += workers {
				out[i] = model.measure(&test[i], train)
			}
		})
	}
	wg.Wait()
	return out, nil
}

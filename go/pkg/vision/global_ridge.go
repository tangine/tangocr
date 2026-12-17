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

// GlobalRidgeSupport evaluates all reference strokes against precomputed
// coefficients for the normalized histogram kernel exp(6*(dot-1)).
func GlobalRidgeSupport(ctx toulmin.Context, b toulmin.Backing) error {
	ref, err := toulmin.Arg[[]byte](ctx, b, "reference")
	if err != nil {
		return err
	}
	labels, err := toulmin.Arg[[]byte](ctx, b, "labels")
	if err != nil {
		return err
	}
	query, err := toulmin.Arg[[]byte](ctx, b, "pixels")
	if err != nil {
		return err
	}
	percent, err := toulmin.Arg[int64](ctx, b, "deskew")
	if err != nil {
		return err
	}
	data, err := toulmin.Arg[[]byte](ctx, b, "coefficients")
	if err != nil {
		return err
	}
	if len(query) == 0 || len(query)%784 != 0 {
		return fmt.Errorf("invalid 28x28 query images")
	}
	model, err := loadGlobal(ref, labels, percent, data)
	if err != nil {
		return err
	}
	return b.Set(ctx, "support", model.predict(query))
}

type globalModel struct {
	skew    float64
	hist    [][300]float32
	weights [][10]float32
}

// Each row belongs to a particular training image. Reject stale or reordered
// coefficients before scoring. The file holds SHA256(H || labels || W), W.
func loadGlobal(ref, labels []byte, percent int64, data []byte) (*globalModel, error) {
	n := len(labels)
	if n == 0 || len(ref) != n*784 || percent < 0 || percent > 100 || len(data) != sha256.Size+40*n {
		return nil, fmt.Errorf("inconsistent global ridge data")
	}
	m := &globalModel{float64(percent) / 100, make([][300]float32, n), make([][10]float32, n)}
	digest := sha256.New()
	var buf [1200]byte
	for i, label := range labels {
		if label >= 10 {
			return nil, fmt.Errorf("invalid reference digit %d", label)
		}
		m.hist[i] = codeblock.NormalizedHistogram((*codeblock.Image)(ref[i*784:]), m.skew)
		for j, x := range m.hist[i] {
			binary.LittleEndian.PutUint32(buf[4*j:], math.Float32bits(x))
		}
		digest.Write(buf[:])
	}
	digest.Write(labels)
	digest.Write(data[sha256.Size:])
	if !bytes.Equal(digest.Sum(nil), data[:sha256.Size]) {
		return nil, fmt.Errorf("ridge coefficients do not match reference features and labels at %d%% deskew", percent)
	}
	if err := binary.Read(bytes.NewReader(data[sha256.Size:]), binary.LittleEndian, m.weights); err != nil {
		return nil, err
	}
	return m, nil
}

func (m *globalModel) predict(query []byte) support {
	out := make(support, len(query)/784)
	workers := min(len(out), 12, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() {
			for i := w; i < len(out); i += workers {
				h := codeblock.NormalizedHistogram((*codeblock.Image)(query[i*784:]), m.skew)
				out[i] = m.scores(&h)
			}
		})
	}
	wg.Wait()
	return out
}

func (m *globalModel) scores(h *[300]float32) map[byte]float64 {
	var sums [10]float64
	for i := range m.hist {
		r := &m.hist[i]
		var a, b, c, d float64
		for j := 0; j < 300; j += 4 {
			a += float64(r[j]) * float64(h[j])
			b += float64(r[j+1]) * float64(h[j+1])
			c += float64(r[j+2]) * float64(h[j+2])
			d += float64(r[j+3]) * float64(h[j+3])
		}
		weight := math.Exp(6 * (a + b + c + d - 1))
		for j, v := range m.weights[i] {
			sums[j] += weight * float64(v)
		}
	}
	out := make(map[byte]float64, 10)
	for j, v := range sums {
		out[byte(j)] = v
	}
	return out
}

package vision

import (
	"math"
	"testing"

	"github.com/toulminhq/toulmin/go/pkg/toulmin"
)

func TestReconstructionPair(t *testing.T) {
	labels := make([]byte, 16)
	ref := make([]byte, 784*16)
	for j := range labels {
		labels[j] = 4
		if j >= 8 {
			labels[j] = 9
		}
		for k := 5; k < 23; k++ {
			x := k
			if j >= 8 {
				x = 27 - k
			}
			ref[j*784+k*28+x] = 255
		}
	}
	opts := []any{map[string]any{"digit": int64(4), "runner": int64(9)}, map[string]any{"digit": int64(9), "runner": int64(4)}}
	b := toulmin.Backing{
		toulmin.InSpec{Name: "left", Value: int64(4)}, toulmin.InSpec{Name: "right", Value: int64(9)},
		toulmin.InSpec{Name: "reference", Value: ref}, toulmin.InSpec{Name: "pixels", Value: ref[:784]},
	}
	if err := reconstruction(toulmin.NewContext(), b, labels, []any{map[string]any{"options": opts}}); err != nil {
		t.Fatal(err)
	}
	for i, o := range opts {
		opt := o.(map[string]any)
		if opt["fit-alternative"] != opt["runner"] {
			t.Fatal(opt)
		}
		for _, k := range []string{"fit-advantage", "best-advantage", "upper-advantage"} {
			v, ok := opt[k].(float64)
			if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v == 0 || (v > 0) != (i == 1) {
				t.Fatal(k, v)
			}
		}
	}
}

func TestWarpGradient(t *testing.T) {
	var x, y inkPlane
	for i := range x {
		x[i] = float64(i%17) / 20
		y[i] = float64(i%13) / 15
	}
	var p warpParams
	for k := range p {
		p[k] = .15
	}
	_, grad := warpLoss(&x, &y, &p)
	for k := range p {
		const h = 1e-5
		a, b := p, p
		a[k] += h
		b[k] -= h
		hi, _ := warpLoss(&x, &y, &a)
		lo, _ := warpLoss(&x, &y, &b)
		if math.Abs((hi.total-lo.total)/(2*h)-grad[k]) > 1e-7 {
			t.Fatalf("parameter %d", k)
		}
	}
}

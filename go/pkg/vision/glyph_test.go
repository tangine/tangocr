package vision

import (
	"bytes"
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
	"math"
	"testing"
)

func TestGlyphAdjustments(t *testing.T) {
	raw := make([]byte, 784)
	for y := 6; y < 22; y++ {
		raw[y*28+10+y/3] = 255
	}
	original := bytes.Clone(raw)
	apply := func(cfg map[string]float64) []byte {
		t.Helper()
		ctx := toulmin.NewContext()
		if err := NormalizeGlyph(ctx, toulmin.Backing{toulmin.InSpec{Name: "pixels", Value: raw}, toulmin.InSpec{Name: "adjustments", Value: cfg}, toulmin.OutSpec{Name: "normalized", Path: []string{"out"}}}); err != nil {
			t.Fatal(err)
		}
		v, _ := ctx.Get("out")
		return v.([]byte)
	}
	metric := func(x []byte) map[string]float64 {
		t.Helper()
		ctx := toulmin.NewContext()
		if err := MeasureGlyph(ctx, toulmin.Backing{toulmin.InSpec{Name: "pixels", Value: x}, toulmin.OutSpec{Name: "metrics", Path: []string{"m"}}}); err != nil {
			t.Fatal(err)
		}
		v, _ := ctx.Get("m")
		return v.(map[string]float64)
	}
	if !bytes.Equal(apply(nil), original) {
		t.Fatal("identity")
	}
	m := metric(raw)
	if m["span"] != 16 || m["ink"] != 16 {
		t.Fatal(m)
	}
	if math.Abs(metric(apply(map[string]float64{"shear": 1}))["tilt"]) > 1 {
		t.Fatal("shear")
	}
	if metric(apply(map[string]float64{"scale": 1.2}))["span"] <= 16 {
		t.Fatal("scale")
	}
	for _, d := range []float64{-.2, .2} {
		if (metric(apply(map[string]float64{"stroke": d}))["ink"]-16)*d <= 0 {
			t.Fatal("stroke", d)
		}
	}
	if !bytes.Equal(raw, original) {
		t.Fatal("mutated input")
	}
	for _, cfg := range []map[string]float64{{"scale": 0}, {"shear": math.NaN()}, {"stroke": 2}, {"typo": 1}} {
		if NormalizeGlyph(toulmin.NewContext(), toulmin.Backing{toulmin.InSpec{Name: "pixels", Value: raw}, toulmin.InSpec{Name: "adjustments", Value: cfg}, toulmin.OutSpec{Name: "normalized", Path: []string{"out"}}}) == nil {
			t.Fatal(cfg)
		}
	}
}

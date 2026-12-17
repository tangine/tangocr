package codeblock

import (
	"math"
	"testing"
)

func TestMeasureDistortion(t *testing.T) {
	var img Image
	if d := MeasureDistortion(&img); d != (Distortion{}) {
		t.Fatal(d)
	}
	for i := 0; i < 10; i++ {
		img[(i+9)*28+8+i] = 255
	}
	d := MeasureDistortion(&img)
	if d.Width != 10 || d.Height != 10 || d.OffsetX != -1 || d.OffsetY != 0 || math.Abs(d.TiltDegrees-45) > 1e-8 {
		t.Fatal(d)
	}
	for _, v := range NormalizedHistogram(&img, 1) {
		if math.IsNaN(float64(v)) {
			t.Fatal(v)
		}
	}
}

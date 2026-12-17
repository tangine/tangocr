package codeblock

import (
	"math"
	"testing"
)

func TestStrokeHistogram(t *testing.T) {
	var blank, bar, slant Image
	if StrokeHistogram(&blank, 1) != [300]float32{} {
		t.Fatal("blank image has gradient")
	}
	for y := 4; y < 24; y++ {
		for x := 12; x < 16; x++ {
			bar[y*28+x] = 255
			slant[y*28+x+(y-4)/4] = 255
		}
	}
	plain := StrokeHistogram(&bar, 0)
	if plain != StrokeHistogram(&bar, 1) {
		t.Fatal("vertical stroke changed")
	}
	var before, after, norm float64
	tilted, corrected := StrokeHistogram(&slant, 0), StrokeHistogram(&slant, 1)
	for i, v := range plain {
		if v < 0 || math.IsNaN(float64(v)) {
			t.Fatal(i, v)
		}
		norm += float64(v * v)
		before += math.Pow(float64(tilted[i]-v), 2)
		after += math.Pow(float64(corrected[i]-v), 2)
	}
	if math.Abs(norm-1) > 1e-5 || after >= before {
		t.Fatal(norm, before, after)
	}
}

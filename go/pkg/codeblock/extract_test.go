package codeblock

import (
	"math"
	"testing"
)

// Reference values from HANGA test_sub28 on CPU for a bar and a hollow box.
func TestExtract(t *testing.T) {
	images := make([]Image, 2)
	for i := 0; i < 784; i++ {
		y, x := i/28, i%28
		if y >= 4 && y < 24 && x >= 13 && x < 16 {
			images[0][i] = 255
		}
		if y >= 5 && y < 23 && x >= 6 && x < 22 && (y < 8 || y >= 20 || x < 9 || x >= 19) {
			images[1][i] = 255
		}
	}
	idx := []int{1, 70, 133, 194, 260, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 371, 586}
	want := [][]float64{
		{0.3033023, 1.0969471, 0.3436401, -0.029509, -0.0762909, 3.2839627, 3.2185516, 2.7453868, 0.6653188, 0.8761571, 0.7593592, 26.8125, 11.25, 429.6546631, 434.9089966, 0.9879186, 0, 0.7323949},
		{0.1526193, 1.0066103, 0.4438606, 0, 0, 2.9907615, 3.0130637, 2.4496717, 1.2238653, 1.1773609, 1.039498, 16.375, 14.125, 994.4806519, 1379.9995117, 0.7206384, 0.0008011, 0.7784505},
	}
	got := Extract(images)
	if len(got) != 2 {
		t.Fatal(len(got))
	}
	for b := range want {
		for j, i := range idx {
			v, w := float64(got[b][i]), want[b][j]
			if math.IsNaN(v) || math.Abs(v-w) > 1e-5*max(1, math.Abs(w)) {
				t.Errorf("image %d feature %d: got %g, want %g", b, i, v, w)
			}
		}
	}
}

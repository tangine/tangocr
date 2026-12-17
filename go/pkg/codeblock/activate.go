package codeblock

import "math"

// activate implements fixed normalization, ReLU and fake_int8. The peak
// must cover every sample in this channel before any rounding takes place.
func activate(batch [][]float32, mean, std float32) {
	peak := float32(1e-5)
	for _, plane := range batch {
		for i, x := range plane {
			plane[i] = max(0, (x-mean)/(std+1e-5))
			peak = max(peak, plane[i])
		}
	}
	scale := peak / 255
	for _, plane := range batch {
		for i, x := range plane {
			plane[i] = float32(math.RoundToEven(float64(x/scale))) * scale
		}
	}
}

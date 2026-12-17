package codeblock

import "math"

// StrokeHistogram preserves Sobel direction at a finer resolution than the
// s28 quadrants. Pixels vote bilinearly into 5×5 cells and 12 signed bins.
// Square-root normalization reduces the influence of heavy strokes.
func StrokeHistogram(img *Image, fraction float64) (h [300]float32) {
	return histogram(deskew(img, fraction))
}
func histogram(a [784]float32) (h [300]float32) {
	for i := range a {
		gx := -dot(a[:], 28, i, sobel[0][:], 1)
		gy := -dot(a[:], 28, i, sobel[1][:], 1)
		if gx == 0 && gy == 0 {
			continue
		}
		theta := math.Atan2(float64(gy), float64(gx)) * 6 / math.Pi
		bin := math.Floor(theta)
		k, t := (int(bin)+12)%12, float32(theta-bin)
		strength := float32(math.Sqrt(float64(gx*gx + gy*gy)))
		for _, cell := range strokeCells[i] {
			v := strength * cell.weight
			h[cell.start+k] += v * (1 - t)
			h[cell.start+(k+1)%12] += v * t
		}
	}
	var total float64
	for _, v := range h {
		total += float64(v)
	}
	if total > 0 {
		for j, v := range h {
			h[j] = float32(math.Sqrt(float64(v) / total))
		}
	}
	return
}

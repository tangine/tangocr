package codeblock

import "math"

// Rotate the sampling grid before undoing size and shear so that each
// rotated image is interpolated only once, directly from the source.
func reviewHistograms(img *Image, d Distortion, fraction, sx, sy float64, a [784]float32, h [300]float32, dst *[1604]float32) {
	clear(dst[:])
	gridHistogram(a, &coarseCells, 8, dst[:128])
	gridHistogram(a, &fineCells, 12, dst[128:716])
	copy(dst[716:1016], h[:])
	copy(dst[1016:], dst[128:716])
	for _, deg := range []float64{-8, -4, 4, 8} {
		rotated := rotatedSample(img, d, fraction, sx, sy, deg)
		var row [888]float32
		gridHistogram(rotated, &strokeCells, 12, row[:300])
		gridHistogram(rotated, &fineCells, 12, row[300:])
		for j, v := range row {
			dst[716+j] += v
		}
	}
	weightHistogram(dst[:128], .4)
	weightHistogram(dst[128:716], .6)
	weightHistogram(dst[716:1016], .5)
	weightHistogram(dst[1016:], .5)
}

func weightHistogram(h []float32, weight float64) {
	var sq float64
	for _, v := range h {
		sq += float64(v) * float64(v)
	}
	if sq == 0 {
		return
	}
	k := float32(math.Sqrt(weight / sq))
	for i := range h {
		h[i] *= k
	}
}

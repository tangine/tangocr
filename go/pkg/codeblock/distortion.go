package codeblock

import "math"

// Distortion describes visible ink in pixels, not a nominal font size.
// TiltDegrees is the slope of x against y (positive to the right as y increases).
type Distortion struct {
	Width, Height      int
	OffsetX, OffsetY   float64
	SigmaX, SigmaY     float64
	Shear, TiltDegrees float64
}

// MeasureDistortion uses the nonzero bounding box and intensity-weighted moments.
func MeasureDistortion(img *Image) (d Distortion) {
	var m, x, y, xx, yy, xy float64
	left, right, top, bottom := 28, -1, 28, -1
	for i, p := range img {
		if p == 0 {
			continue
		}
		u, v := i%28, i/28
		left, right, top, bottom = min(left, u), max(right, u), min(top, v), max(bottom, v)
		a, b, w := float64(u), float64(v), float64(p)
		m += w
		x += w * a
		y += w * b
		xx += w * a * a
		yy += w * b * b
		xy += w * a * b
	}
	if m == 0 {
		return
	}
	d.Width, d.Height = right-left+1, bottom-top+1
	x /= m
	y /= m
	d.OffsetX, d.OffsetY = x-13.5, y-13.5
	d.SigmaX = math.Sqrt(max(0, xx/m-x*x))
	d.SigmaY = math.Sqrt(max(0, yy/m-y*y))
	if v := yy - m*y*y; v > 1e-6 {
		d.Shear = (xy - m*x*y) / v
	}
	d.TiltDegrees = math.Atan(d.Shear) * 180 / math.Pi
	return
}

// NormalizedHistogram rescales residual spread after partial shear removal.
// Clamp the horizontal spread so that narrow strokes stay narrow.
// An optional destination receives a 716-value multiscale histogram and
// an 888-value rotation-averaged histogram, in that order.
func NormalizedHistogram(img *Image, fraction float64, review ...*[1604]float32) [300]float32 {
	d := MeasureDistortion(img)
	residual := d.SigmaX*d.SigmaX - fraction*(2-fraction)*math.Pow(d.Shear*d.SigmaY, 2)
	sx := math.Sqrt(min(36, max(9, residual))) / 4.2
	sy := d.SigmaY / 5.5
	if sy < 1e-6 {
		sy = 1
	}
	a := resample(img, d, fraction, sx, sy)
	h := histogram(a)
	if len(review) > 0 {
		reviewHistograms(img, d, fraction, sx, sy, a, h, review[0])
	}
	return h
}

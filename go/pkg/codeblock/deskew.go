package codeblock

import "math"

// deskew recenters ink and cancels a fraction of its horizontal shear.
// The image is sampled backwards so interpolation does not leave holes.
func deskew(img *Image, fraction float64) (out [784]float32) {
	return resample(img, MeasureDistortion(img), fraction, 1, 1)
}
func resample(img *Image, d Distortion, fraction, sx, sy float64) (out [784]float32) {
	return rotatedSample(img, d, fraction, sx, sy, 0)
}
func rotatedSample(img *Image, d Distortion, fraction, sx, sy, degrees float64) (out [784]float32) {
	sn, cs := math.Sincos(degrees * math.Pi / 180)
	mx, my, slope := 13.5+d.OffsetX, 13.5+d.OffsetY, d.Shear*fraction
	for i := range out {
		u0, v0 := float64(i%28)-13.5, float64(i/28)-13.5
		dy := (u0*sn + v0*cs) * sy
		x := max(0., min(27., mx+(u0*cs-v0*sn)*sx+slope*dy))
		y := max(0., min(27., my+dy))
		u, v := int(x), int(y)
		dx, dy := x-float64(u), y-float64(v)
		a, b := 28*v, 28*min(v+1, 27)
		r := min(u+1, 27)
		top := (1-dx)*float64(img[a+u]) + dx*float64(img[a+r])
		bottom := (1-dx)*float64(img[b+u]) + dx*float64(img[b+r])
		out[i] = float32((1-dy)*top + dy*bottom)
	}
	return
}

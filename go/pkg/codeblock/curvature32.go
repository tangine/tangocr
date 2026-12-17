package codeblock

import "math"

// Curvature32 retains the exact channel order of HANGA codeblock-s16.
func Curvature32(e *Edges) *Curvature {
	a := new(Curvature)
	var xx, yy, xy [784]float32
	for i := range e[0] {
		for j, c := range []int{0, 1, 10, 11} {
			a[c][i] = e[2*j][i] - e[2*j+1][i]
		}
		x, y := a[0][i], a[1][i]
		xx[i], yy[i], xy[i] = x*x, y*y, x*y
	}
	for i := range e[0] {
		x, y := a[0][i], a[1][i]
		u, v, t := dot(a[0][:], 28, i, sobel[0][:], 1), dot(a[1][:], 28, i, sobel[1][:], 1), dot(a[0][:], 28, i, sobel[1][:], 1)
		a[2][i], a[3][i], a[4][i] = u, v, t
		mag := float32(math.Sqrt(float64(xx[i] + yy[i] + 1e-6)))
		theta := float32(math.Atan2(float64(y), float64(x+1e-6)))
		a[5][i], a[6][i], a[7][i], a[8][i] = mag, theta, u+v, u*v-t*t
		a[12][i] = dot(a[10][:], 28, i, sobel[0][:], 1)
		a[13][i] = dot(a[11][:], 28, i, sobel[0][:], 1)
		for j, c := range []int{2, 3, 12, 13} {
			a[14+j][i] = float32(math.Abs(float64(a[c][i])))
		}
		for j := 0; j < 2; j++ {
			s, c := math.Sincos(float64(theta) * float64(j+1))
			a[18+2*j][i], a[19+2*j][i] = mag*float32(c), mag*float32(s)
		}
		structure(a, e, i, &xx, &yy, &xy)
	}
	a[22], a[23], a[24], a[25] = a[0], a[1], a[10], a[11]
	for c := range a {
		scaleChannel(a[c][:], c == 5 || (c >= 14 && c <= 17) || (c >= 26 && c != 30))
	}
	return a
}

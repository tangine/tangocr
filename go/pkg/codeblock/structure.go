package codeblock

var box = [9]float32{1. / 9, 1. / 9, 1. / 9, 1. / 9, 1. / 9, 1. / 9, 1. / 9, 1. / 9, 1. / 9}

func structure(a *Curvature, e *Edges, i int, xx, yy, xy *[784]float32) {
	var sum, variance float32
	for c := range e {
		sum += e[c][i]
	}
	for c := range e {
		d := e[c][i] - sum/8
		variance += d * d
	}
	a[26][i], a[27][i] = sum, variance/8
	u, v, t := dot(xx[:], 28, i, box[:], 1), dot(yy[:], 28, i, box[:], 1), dot(xy[:], 28, i, box[:], 1)
	a[28][i], a[29][i], a[30][i] = u, v, t
	h := u*v - t*t - 0.04*((u+v)*(u+v))
	a[9][i], a[31][i] = h, max(h, 0)
}

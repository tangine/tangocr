package codeblock

import "math"

func extrema(src []float32, w, i, rx, ry int) (float32, float32) {
	lo, hi := float32(math.MaxFloat32), float32(-math.MaxFloat32)
	x, y := i%w, i/w
	for dy := max(-ry, -y); dy <= min(ry, w-1-y); dy++ {
		for dx := max(-rx, -x); dx <= min(rx, w-1-x); dx++ {
			v := src[i+w*dy+dx]
			lo = min(lo, v)
			hi = max(hi, v)
		}
	}
	return lo, hi
}

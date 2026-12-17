package codeblock

func scaleChannel(x []float32, positive bool) {
	peak := float32(1e-5)
	for _, v := range x {
		peak = max(peak, v, -v)
	}
	for i, v := range x {
		if positive {
			x[i] = v / peak * 255
		} else {
			x[i] = v/peak*127.5 + 127.5
		}
	}
}

package codeblock

// Zero-padded cross-correlation, with the same kernel orientation as conv2d.
func dot(src []float32, w, i int, k []float32, r int) float32 {
	y, x := i/w, i%w
	// Accumulate each product with a single float32 rounding, like CPU conv2d.
	var sum float32
	for dy := max(-r, -y); dy <= min(r, w-1-y); dy++ {
		for dx := max(-r, -x); dx <= min(r, w-1-x); dx++ {
			sum = float32(float64(sum) + float64(src[i+dy*w+dx])*float64(k[(dy+r)*(2*r+1)+dx+r]))
		}
	}
	return sum
}

package codeblock

func pool(dst, src []float32, w int) {
	for i := range dst {
		j := i/w*4*w + 2*(i%w)
		dst[i] = max(src[j], src[j+1], src[j+2*w], src[j+2*w+1])
	}
}

package codeblock

var sobel = [4][9]float32{
	{1, 0, -1, 2, 0, -2, 1, 0, -1},
	{1, 2, 1, 0, 0, 0, -1, -2, -1},
	{2, 1, 0, 1, 0, -1, 0, -1, -2},
	{0, -1, -2, 1, 0, -1, 2, 1, 0},
}

// Edge8 normalizes MNIST bytes and splits each Sobel response by polarity.
// As in HANGA, the channel scales span the batch (original batch size 200).
func Edge8(images []Image) []Edges {
	out := make([]Edges, len(images))
	var peaks [8]float32
	for b := range images {
		var gray [784]float32
		for i, p := range images[b] {
			gray[i] = (float32(p)/255 - 0.1307) / 0.3081
		}
		for k := range sobel {
			for i := range gray {
				v := dot(gray[:], 28, i, sobel[k][:], 1)
				c := k * 2
				if v < 0 {
					c++
					v = -v
				}
				out[b][c][i] = v
				peaks[c] = max(peaks[c], v)
			}
		}
	}
	for b := range out {
		for c, peak := range peaks {
			scale := max(peak, 1e-5) / 255
			for i, v := range out[b][c] {
				out[b][c][i] = min(v/scale, 255)
			}
		}
	}
	return out
}

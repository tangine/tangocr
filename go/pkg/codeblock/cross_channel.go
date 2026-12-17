package codeblock

// CrossChannel combines 32 pooled maps into six differences/sums and ten products.
func CrossChannel(x *Pooled) *Cross {
	out := new(Cross)
	for i := range x[0] {
		h, v, d, e, m, l := x[14][i], x[15][i], x[16][i], x[17][i], x[5][i], x[7][i]
		// s23 uses channels 30 and 31 here despite their older density/variance labels.
		values := [16]float32{x[0][i] + x[1][i], x[0][i] - x[1][i], x[2][i] - x[3][i], h - v, d - e, (h + v) - (d + e), m * l, m * x[9][i], m * x[8][i], l * x[9][i], m * h, m * v, m * m, x[30][i] * x[31][i], x[4][i] * m, m * (d + e)}
		for c, z := range values {
			out[c][i] = z
		}
	}
	return out
}

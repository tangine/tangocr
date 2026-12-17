package codeblock

// Gabor applies one 5×5 filter per original channel and two per cross channel.
func Gabor(x *Pooled, cross *Cross) *Maps {
	out := new(Maps)
	for c := range out {
		k, src := c, x[c%32][:]
		freq := 0
		if c >= 32 {
			k = (c - 32) / 2
			freq = c % 2
			src = cross[k][:]
		}
		for i := range src {
			out[c][i] = dot(src, 14, i, kernels[k%8][freq][:], 2)
		}
	}
	return out
}

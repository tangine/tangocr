package codeblock

// Morphology measures local gradients, concavities and group contrasts.
func Morphology(x *Maps) *Maps {
	a := new(Maps)
	for c := 0; c < 16; c++ {
		for i, v := range x[c] {
			lo, hi := extrema(x[c][:], 14, i, 1, 1)
			a[c][i] = hi - lo
			_, p := extrema(x[c+16][:], 14, i, 1, 1)
			a[c+16][i] = p - x[c+16][i]
			_, q := extrema(x[c][:], 14, i, 1-c/8, c/8)
			a[c+32][i] = q - v
		}
	}
	for g := 0; g < 4; g++ {
		a[48+g] = x[16*g]
		for c := 16 * g; c < 16*g+16; c++ {
			for i, v := range x[c] {
				a[48+g][i] = max(a[48+g][i], v)
				a[52+g][i] += v / 16
			}
		}
		for i, v := range a[48+g] {
			_, hi := extrema(a[48+g][:], 14, i, 1, 1)
			a[56+g][i] = hi - v
		}
	}
	for j, p := range [4][2]int{{48, 49}, {50, 51}, {48, 50}, {49, 51}} {
		for i, v := range a[p[0]] {
			a[60+j][i] = v - a[p[1]][i]
		}
	}
	return a
}

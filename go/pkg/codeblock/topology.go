package codeblock

import "math"

// Topology summarizes spatial maps in s28 order: channel statistics (0:192),
// half-plane differences (192:320), concavity (320:326), local counts
// (326:328), directional energies (328:331) and quadrants (331:587).
func Topology(x *Spatial) (f Features) {
	var conc [49]float32
	var energy [2]float64
	for c, ch := range x {
		var sum [4]float32
		f[64+c] = ch[0]
		for i, v := range ch {
			sum[i%4] += v
			f[64+c] = max(f[64+c], v)
			y, col := i/7, i%7
			if y < 3 {
				f[192+c] += v
			} else if y > 3 {
				f[192+c] -= v
			}
			if col < 3 {
				f[256+c] += v
			} else if col > 3 {
				f[256+c] -= v
			}
			if c >= 16 && c < 32 {
				conc[i] += v / 16
			}
			if c >= 32 && c < 48 {
				energy[(c-32)/8] += float64(v * v)
			}
		}
		// Reduce in four lanes before the strict high-activation threshold.
		mu := ((sum[0] + sum[2]) + (sum[1] + sum[3])) / 49
		f[c] = mu
		f[192+c] /= 28
		f[256+c] /= 28
		var ss float64
		for i, v := range ch {
			d := float64(v) - float64(mu)
			ss += d * d
			if c < 16 {
				_, hi := extrema(ch[:], 7, i, 1, 1)
				if v >= max(0, hi) {
					f[326] += 1. / 16
				}
				if v > f[c]*1.5 {
					f[327] += 1. / 16
				}
			}
		}
		f[128+c] = float32(math.Sqrt(ss / 48))
		// Adaptive 7→2 pooling shares the middle row and column.
		for q := 0; q < 4; q++ {
			start := (q/2)*21 + (q%2)*3
			for j := 0; j < 16; j++ {
				f[331+4*c+q] += ch[start+j/4*7+j%4] / 16
			}
		}
	}
	var mass float32
	for i, v := range conc {
		mass += v
		f[320] += float32(i/7) * v
		f[321] += float32(i%7) * v
		f[322] = max(f[322], v)
		if i < 21 {
			f[323] += v / 21
		} else if i >= 28 {
			f[324] += v / 21
		}
	}
	f[320] /= max(mass, 1e-6)
	f[321] /= max(mass, 1e-6)
	f[325] = f[323] / (f[324] + 1e-6)
	f[328], f[329] = float32(energy[0]), float32(energy[1])
	f[330] = f[328] / (f[329] + 1e-6)
	return
}

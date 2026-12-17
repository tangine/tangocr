package codeblock

import (
	"math"
	"slices"
)

// Two passes of the 5x5 L2 chamfer distance used by the prototype.
func inkRadius(img *Image) (dist [784]float32) {
	for i, v := range img {
		if v >= 100 {
			dist[i] = 40
		}
	}
	for _, sign := range []int{1, -1} {
		for j := range dist {
			i := j
			if sign < 0 {
				i = 783 - j
			}
			if dist[i] == 0 {
				continue
			}
			for _, p := range [][2]int{{-1, 0}, {0, -1}, {-1, -1}, {1, -1}, {-2, -1}, {2, -1}, {-1, -2}, {1, -2}} {
				x, y := i%28+p[0]*sign, i/28+p[1]*sign
				if x < 0 || x >= 28 || y < 0 || y >= 28 {
					continue
				}
				cost := float32(1)
				switch p[0]*p[0] + p[1]*p[1] {
				case 2:
					cost = 1.4
				case 5:
					cost = 2.1969
				}
				dist[i] = min(dist[i], dist[y*28+x]+cost)
			}
		}
	}
	return
}

// Store arclength, 17 equally spaced points, 15 turns and three tail
// measurements, followed by local fields at every second point.
func strokeVector(dst []float32, path []int, f *[784]localField) {
	if path[0] > path[len(path)-1] {
		slices.Reverse(path)
	}
	t := make([]float64, len(path))
	for j, b := range path[1:] {
		a := path[j]
		t[j+1] = t[j] + math.Hypot(float64(b%28-a%28), float64(b/28-a/28))
	}
	length := t[len(t)-1]
	dst[0] = float32(length)
	var x, y [17]float64
	var previous float64
	j := 1
	for i := range 17 {
		target := float64(i) * length / 16
		for j < len(t)-1 && t[j] < target {
			j++
		}
		a, b := path[j-1], path[j]
		r := (target - t[j-1]) / (t[j] - t[j-1])
		x[i] = float64(a%28) + r*float64(b%28-a%28)
		y[i] = float64(a/28) + r*float64(b/28-a/28)
		dst[1+2*i], dst[2+2*i] = float32(x[i]), float32(y[i])
		if i%2 == 0 {
			k := int(math.RoundToEven(x[i])) + 28*int(math.RoundToEven(y[i]))
			copy(dst[53+i/2*34:], f[k][:])
		}
		if i > 0 {
			angle := math.Atan2(y[i]-y[i-1], x[i]-x[i-1])
			if i > 1 {
				dst[33+i] = float32(math.Remainder(angle-previous, 2*math.Pi))
			}
			previous = angle
		}
	}
	dst[50] = float32(x[16] - x[13])
	dst[51] = float32(x[16] - slices.Min(x[:]))
	dst[52] = float32(slices.Max(y[:]) - y[16])
}

func linkedFeatures(img *Image, f *[784]localField) (out [857]float32) {
	g := traceSkeleton(skeleton(img))
	cost, strokes := g.strokes(f)
	out[0], out[1], out[2] = float32(cost), float32(len(strokes)), float32(len(g.nodes))
	for j, degree := range []int{1, 3} {
		var count float32
		stats := out[3+j*68:][:68]
		for _, u := range g.nodes {
			if min(3, len(g.arms[u])) != degree {
				continue
			}
			count++
			for k, v := range f[u] {
				stats[k] += v
				stats[34+k] = max(stats[34+k], v)
			}
		}
		if count > 0 {
			for k := range 34 {
				stats[k] /= count
			}
		}
	}
	for j, path := range strokes[:min(len(strokes), 2)] {
		strokeVector(out[139+j*359:], path, f)
	}
	return
}

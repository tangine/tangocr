package vision

import "math"

// On unit histograms, half the squared distance is 1 - cosine similarity.
// Keep the first k in reference order on exact distance ties.
func strokeWeights(ref [][300]float32, labels []byte, h *[300]float32, k int, decay float64) map[byte]float64 {
	dist, ids := closest(ref, h, k)
	weights := map[byte]float64{}
	var total float64
	for j, d := range dist {
		v := math.Exp(-.5 * decay * float64(d-dist[0]))
		weights[labels[ids[j]]] += v
		total += v
	}
	for id := range weights {
		weights[id] /= total
	}
	return weights
}

func closest(ref [][300]float32, h *[300]float32, k int) ([]float32, []int) {
	dist := make([]float32, k)
	ids := make([]int, k)
	for i := range dist {
		dist[i] = math.MaxFloat32
	}
next:
	for i := range ref {
		var sum float32
		for j := 0; j < 300; j += 4 {
			a, b, c, d := ref[i][j]-h[j], ref[i][j+1]-h[j+1], ref[i][j+2]-h[j+2], ref[i][j+3]-h[j+3]
			sum += a*a + b*b + c*c + d*d
			if sum >= dist[k-1] {
				continue next
			}
		}
		j := k - 1
		for j > 0 && dist[j-1] > sum {
			dist[j], ids[j] = dist[j-1], ids[j-1]
			j--
		}
		dist[j], ids[j] = sum, i
	}
	return dist, ids
}

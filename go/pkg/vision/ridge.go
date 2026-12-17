package vision

import "math"

// ridgeWeights estimates local class scores, not probabilities. Unanimous
// neighbors need no tie-breaking. Otherwise use a wider local reference set.
func ridgeWeights(ref [][300]float32, labels []byte, h *[300]float32, k int, decay float64) map[byte]float64 {
	_, near := closest(ref, h, min(12, k))
	label := labels[near[0]]
	for _, i := range near[1:] {
		if labels[i] != label {
			return localFit(ref, labels, h, k, decay)
		}
	}
	return map[byte]float64{label: 1}
}

// Solve (K + λI) w = k(query) once for all classes using Cholesky.
// Duplicate references share support instead of multiplying it.
func localFit(ref [][300]float32, labels []byte, h *[300]float32, k int, decay float64) map[byte]float64 {
	dist, ids := closest(ref, h, k)
	L := make([]float64, k*k)
	w := make([]float64, k)
	for i, id := range ids {
		row := L[i*k : (i+1)*k]
		w[i] = math.Exp(-.5 * decay * float64(dist[i]))
		for j := 0; j <= i; j++ {
			v := 1.04
			if j < i {
				var d float64
				for m, x := range ref[id][:] {
					delta := float64(x) - float64(ref[ids[j]][m])
					d += delta * delta
				}
				v = math.Exp(-.5 * decay * d)
			}
			for m := 0; m < j; m++ {
				v -= row[m] * L[j*k+m]
			}
			if j == i {
				row[i] = math.Sqrt(v)
				w[i] /= row[i]
				continue
			}
			row[j] = v / L[j*k+j]
			w[i] -= row[j] * w[j]
		}
	}
	scores := map[byte]float64{}
	for i := k - 1; i >= 0; i-- {
		for j := i + 1; j < k; j++ {
			w[i] -= L[j*k+i] * w[j]
		}
		w[i] /= L[i*k+i]
		scores[labels[ids[i]]] += w[i]
	}
	return scores
}

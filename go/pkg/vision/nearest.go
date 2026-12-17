package vision

import (
	"math"
	"strconv"
)

// Ascending squared distance, retaining input order on ties.
func nearest(ref [][256]float32, labels []byte, x *[256]float32, k int) map[string]any {
	dist := make([]float32, k)
	ids := make([]byte, k)
	for i := range dist {
		dist[i] = math.MaxFloat32
	}
next:
	for i := range ref {
		var sum float32
		for j := 0; j < 256; j += 4 {
			a, b, c, d := ref[i][j]-x[j], ref[i][j+1]-x[j+1], ref[i][j+2]-x[j+2], ref[i][j+3]-x[j+3]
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
		dist[j], ids[j] = sum, labels[i]
	}
	var counts [256]int
	for _, v := range ids {
		counts[v]++
	}
	votes := map[string]any{}
	for i, n := range counts {
		if n > 0 {
			votes["n"+strconv.Itoa(i)] = n
		}
	}
	return votes
}

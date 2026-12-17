package codeblock

import (
	"math"
	"slices"
)

type localField [34]float32
type armDescriptor struct {
	angle  float64
	signal localField
}

func (g skeletonGraph) point(arm, step int) int {
	e := g.edges[arm/2]
	if arm%2 != 0 {
		return e[len(e)-1-step]
	}
	return e[step]
}
func (g skeletonGraph) describe(k int, f *[784]localField) (d armDescriptor) {
	n := len(g.edges[k/2]) - 1
	a, b := g.point(k, 0), g.point(k, min(4, n))
	d.angle = math.Atan2(float64(b/28-a/28), float64(b%28-a%28))
	for i := 1; i <= min(n, 5); i++ {
		for j, v := range f[g.point(k, i)] {
			d.signal[j] += v
		}
	}
	var ss float32
	for _, x := range d.signal {
		ss += x * x
	}
	norm := max(1e-6, float32(math.Sqrt(float64(ss))))
	for j := range d.signal {
		d.signal[j] /= norm
	}
	return
}
func linkCost(a, b armDescriptor) float64 {
	var dot float32
	for j, x := range a.signal {
		dot += x * b.signal[j]
	}
	return 1 + math.Cos(a.angle-b.angle) + .75*(1-float64(dot))
}

type armPair struct{ a, b int }

// Costs are additive across junctions, so the cheapest global hypothesis
// uses the cheapest local pairing at each junction. Leave one odd arm free.
func pairArms(arms []int, desc []armDescriptor) (float64, []armPair) {
	if len(arms) < 2 {
		return 0, nil
	}
	// Bound work on pathological clusters of merged junctions.
	if len(arms) > 10 {
		best := 1
		for j := 2; j < len(arms); j++ {
			if linkCost(desc[arms[0]], desc[arms[j]]) < linkCost(desc[arms[0]], desc[arms[best]]) {
				best = j
			}
		}
		rest := slices.Delete(slices.Clone(arms), best, best+1)
		cost, pairs := pairArms(rest[1:], desc)
		return cost + linkCost(desc[arms[0]], desc[arms[best]]), append(pairs, armPair{arms[0], arms[best]})
	}
	best := math.Inf(1)
	var result []armPair
	start := 1 - len(arms)%2
	for j := start; j < len(arms); j++ {
		rest := slices.Delete(slices.Clone(arms), j, j+1)
		cost, pairs := pairArms(rest[start:], desc)
		if start == 1 {
			cost += linkCost(desc[arms[0]], desc[arms[j]])
			pairs = append(pairs, armPair{arms[0], arms[j]})
		}
		if cost < best {
			best, result = cost, pairs
		}
	}
	return best, result
}

func (g skeletonGraph) strokes(f *[784]localField) (float64, [][]int) {
	desc := make([]armDescriptor, 2*len(g.edges))
	next := make([]int, len(desc))
	for k := range desc {
		desc[k] = g.describe(k, f)
		next[k] = -1
	}
	var total float64
	for _, u := range g.nodes {
		cost, pairs := pairArms(g.arms[u], desc)
		total += cost
		for _, p := range pairs {
			next[p.a], next[p.b] = p.b, p.a
		}
	}
	used := make([]bool, len(g.edges))
	var strokes [][]int
	// Begin at open ends, then cover remaining cycles.
	for pass := range 2 {
		for start := range next {
			if used[start/2] || pass == 0 && next[start] >= 0 {
				continue
			}
			path := []int{g.point(start, 0)}
			for k := start; k >= 0 && !used[k/2]; k = next[k^1] {
				used[k/2] = true
				for j := 1; j < len(g.edges[k/2]); j++ {
					path = append(path, g.point(k, j))
				}
			}
			strokes = append(strokes, path)
		}
	}
	slices.SortStableFunc(strokes, func(a, b []int) int { return len(b) - len(a) })
	return total, strokes
}

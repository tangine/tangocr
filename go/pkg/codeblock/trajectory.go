package codeblock

import "math"

// Bound the combinatorial search, not the skeleton extraction. The caller
// receives the full stroke count and the number omitted from the search.
const maxPaths = 4
const maxHypotheses = 4

type directedPath struct {
	id, start, end       int
	inX, inY, outX, outY float64
	taper, turn          float64
}

func tangent(a, b int) (float64, float64) {
	x, y := float64(b%28-a%28), float64(b/28-a/28)
	l := math.Hypot(x, y)
	if l == 0 {
		return 0, 0
	}
	return x / l, y / l
}

// Open strokes use the smaller row-major endpoint as their positive
// orientation, matching strokeVector. Loops retain both traversal directions
// at the highest and lowest pixels; no ink cue determines the seam.
func orientations(path []int, id int, fields *[784]localField) []directedPath {
	n := len(path) - 1
	if n < 1 {
		return nil
	}
	loop := path[0] == path[n]
	starts := []int{0, n}
	if loop {
		hi, lo := 0, 0
		for j, v := range path[:n] {
			if v < path[hi] {
				hi = j
			}
			if v > path[lo] {
				lo = j
			}
		}
		starts = []int{hi, lo}
	}
	var result []directedPath
	for _, start := range starts {
		for _, step := range []int{1, -1} {
			if !loop && (start == 0) != (step == 1) {
				continue
			}
			at := func(i int) int {
				k := start + i*step
				if loop {
					k = (k + n) % n
				}
				return path[k]
			}
			a, b := at(0), at(n)
			d := directedPath{id: id, start: a, end: b}
			if a > b || loop && step < 0 {
				d.id = -id
			}
			reach := min(4, max(1, n/2))
			d.inX, d.inY = tangent(a, at(reach))
			d.outX, d.outY = tangent(at(n-reach), b)
			if !loop {
				for j := range min(n, 3) {
					d.taper += float64(fields[at(j)][33]-fields[at(n-j)][33]) * 3
				}
				d.taper /= float64(min(n, 3))
			}
			// Signed area with the open path closed by its endpoint chord.
			for i := range n {
				x, y := at(i), at(i+1)
				d.turn += float64((x%28-a%28)*(y/28-a/28)-(x/28-a/28)*(y%28-a%28)) * .5
			}
			result = append(result, d)
		}
	}
	return result
}

type trajectory struct {
	strokes                        [maxPaths]directedPath
	count                          int
	travel, heading, taper, origin float64
}

// A weak upper-left start prior and a weak preference for a tapering tip
// break geometric ties. These costs are not calibrated probabilities.
func (h trajectory) cost() float64 {
	return h.travel/28 + .15*h.heading + .1*h.origin - .05*h.taper
}
func (h trajectory) extend(d directedPath) trajectory {
	if h.count == 0 {
		h.origin = (float64(d.start/28) + .5*float64(d.start%28)) / 27
	} else {
		prev := h.strokes[h.count-1]
		x, y := float64(d.start%28-prev.end%28), float64(d.start/28-prev.end/28)
		h.travel += math.Hypot(x, y)
		h.heading += 1 - (prev.outX*d.inX + prev.outY*d.inY)
	}
	h.taper += max(-1., min(1., d.taper))
	h.strokes[h.count] = d
	h.count++
	return h
}

type hypotheses struct {
	best        [maxHypotheses]trajectory
	kept, tried int
}

func (out *hypotheses) insert(h trajectory) {
	out.tried++
	pos := out.kept
	for pos > 0 && h.cost() < out.best[pos-1].cost() {
		pos--
	}
	if pos >= maxHypotheses {
		return
	}
	copy(out.best[pos+1:], out.best[pos:])
	out.best[pos] = h
	out.kept = min(out.kept+1, maxHypotheses)
}

func inferTrajectories(paths [][]int, fields *[784]localField) (out hypotheses) {
	n := min(len(paths), maxPaths)
	if n == 0 {
		return
	}
	var variants [maxPaths][]directedPath
	for i := range n {
		variants[i] = orientations(paths[i], i+1, fields)
	}
	var search func(trajectory, int)
	search = func(h trajectory, used int) {
		if h.count == n {
			out.insert(h)
			return
		}
		for j := range n {
			if used&(1<<j) != 0 {
				continue
			}
			for _, d := range variants[j] {
				search(h.extend(d), used|(1<<j))
			}
		}
	}
	search(trajectory{}, 0)
	return
}

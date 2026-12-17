package vision

import (
	"github.com/toulminhq/tangocr/go/pkg/codeblock"
	"math"
	"sort"
)

func median3(a [3]float64) float64 { sort.Float64s(a[:]); return a[1] }

func regionCosts(ref []exemplar, goal *exemplar) (out [4]float64) {
	var best [12]*exemplar
	var sim [12]float64
	for i := range ref {
		v := innerProduct(ref[i].smooth[:], goal.smooth[:])
		if best[11] != nil && v <= sim[11] {
			continue
		}
		j := 11
		for j > 0 && (best[j-1] == nil || v > sim[j-1]) {
			sim[j], best[j] = sim[j-1], best[j-1]
			j--
		}
		sim[j], best[j] = v, &ref[i]
	}
	var costs [4][12]float64
	for i, v := range best {
		c := deform(&v.ink, &goal.ink)
		costs[0][i] = c.total
		costs[1][i] = c.top
		costs[2][i] = c.middle
		costs[3][i] = c.bottom
	}
	for i, c := range costs {
		sort.Float64s(c[:])
		out[i] = (c[0] + c[1] + c[2]) / 3
	}
	return
}

func compareRegions(raw, labels []byte, imgs []codeblock.Image, rows []any) {
	ratios := make([][4][3]float64, len(rows))
	for k, scale := range []float64{0, .7, 1} {
		var ids [10][]int
		var ref [10][]exemplar
		for j, d := range labels {
			ids[d] = append(ids[d], j)
		}
		reviewParallel(10, func(d int) {
			ref[d] = make([]exemplar, len(ids[d]))
			for i, j := range ids[d] {
				ref[d][i] = scaledExemplar((*codeblock.Image)(raw[784*j:]), j, scale)
			}
		})
		reviewParallel(len(rows), func(i int) {
			s := rows[i].(observation)
			goal := scaledExemplar(&imgs[i], i, scale)
			a := regionCosts(ref[s["prediction"].(int)], &goal)
			b := regionCosts(ref[s["other"].(int64)], &goal)
			for j := range a {
				ratios[i][j][k] = math.Log((a[j] + 1e-10) / (b[j] + 1e-10))
			}
			if k == 1 {
				s["cost"] = min(a[0], b[0])
				measureInk(&goal.ink, s)
			}
		})
	}
	for i, r := range rows {
		for j, key := range []string{"whole", "high", "mid", "low"} {
			r.(observation)[key] = median3(ratios[i][j])
		}
	}
}

func measureInk(img *inkPlane, s observation) {
	var stats [7][3]float64
	bar, width := 0, 0
	for k, l := range []float64{.25, .45, .65} {
		longest := 0
		for y := range 28 {
			run, total := 0, 0
			for x := range 28 {
				if img[y*28+x] > l {
					total++
					run++
				} else {
					run = 0
				}
				if y >= 17 {
					longest = max(longest, run)
				}
			}
			if k == 1 && y < 10 {
				width = max(width, total)
			}
		}
		bar += longest
		ring := holeStats(img, l)
		for j, v := range ring {
			stats[j][k] = v
		}
		stats[5][k], stats[6][k] = endpoint(img, []float64{.3, .5, .65}[k])
	}
	for j, key := range []string{"loops", "area", "cy", "round", "rise", "horizontal", "dy"} {
		s[key] = median3(stats[j])
		if j == 5 {
			s[key] = math.Abs(median3(stats[j]))
		}
	}
	s["bar"] = float64(bar) / 3
	s["width"] = float64(width)
}

// On a threefold grid each enclosed white component has an outer contour.
// Trace its boundary through pixel centers, including diagonal steps.
func holeStats(img *inkPlane, l float64) (out [5]float64) {
	const stride = 86
	var mask, seen [stride * stride]bool
	for y := range 84 {
		for x := range 84 {
			mask[(y+1)*stride+1+x] = img[y/3*28+x/3] <= l
		}
	}
	dir := [8]int{1, 87, 86, 85, -1, -87, -86, -85}
	// Match the padded four-connected exterior fill before tracing
	// eight-connected interior contours. Keep the original ink for rise.
	holes := mask
	exterior := []int{}
	for j, v := range holes {
		if v && (j%stride == 1 || j%stride == 84 || j/stride == 1 || j/stride == 84) {
			exterior = append(exterior, j)
			holes[j] = false
		}
	}
	for j := 0; j < len(exterior); j++ {
		for _, step := range []int{-1, 1, -stride, stride} {
			next := exterior[j] + step
			if holes[next] {
				holes[next] = false
				exterior = append(exterior, next)
			}
		}
	}
	for start, v := range holes {
		if !v || seen[start] {
			continue
		}
		q := []int{start}
		seen[start] = true

		for j := 0; j < len(q); j++ {
			i := q[j]

			for _, d := range dir {
				if holes[i+d] && !seen[i+d] {
					seen[i+d] = true
					q = append(q, i+d)
				}
			}
		}
		if len(q) < 9 {
			continue
		}
		cur, back := start, 4
		area, per := 0., 0.
		right, bottom := 0, 0
		for step := 0; step < 8*len(q); step++ {
			k := (back + 1) % 8
			for !holes[cur+dir[k]] {
				k = (k + 1) % 8
			}
			next := cur + dir[k]
			x, y := cur%stride, cur/stride
			right = max(right, x)
			bottom = max(bottom, y)
			area += float64(x*(next/stride) - y*(next%stride))
			per += math.Hypot(float64(next%stride-x), float64(next/stride-y))
			cur = next
			back = (k + 6 - (k % 2)) % 8
			if cur == start {
				break
			}
		}
		area = math.Abs(area) / 2
		if area <= 12 {
			continue
		}
		out[0]++
		if area/9 <= out[1] {
			continue
		}
		top := start / stride
		above := 84
		for y := 0; y < 84; y++ {
			for x := max(0, right-3); x < min(84, right+11); x++ {
				if !mask[(y+1)*stride+x+1] {
					above = min(above, y)
				}
			}
		}
		out[1] = area / 9
		out[2] = float64(top+bottom+1) / 168
		out[3] = 4 * math.Pi * area / (per * per)
		out[4] = 0
		if above < 84 {
			out[4] = float64(top-above) / 3
		}
	}
	return
}

func endpoint(img *inkPlane, l float64) (float64, float64) {
	const stride = 58
	var sk [stride * stride]bool
	dirs := [8]int{-58, -57, 1, 59, 58, 57, -1, -59}
	for y := range 56 {
		for x := range 56 {
			v, _, _ := img.sample(min(27, max(0, float64(x)/2-.25)), min(27, max(0, float64(y)/2-.25)))
			sk[(y+1)*stride+1+x] = v > l
		}
	}
	counts := func(i int) (n, r int) {
		for j, d := range dirs {
			if sk[i+d] {
				n++
				if !sk[i+dirs[(j+1)%8]] {
					r++
				}
			}
		}
		return
	}
	for {
		changed := false
		for _, k := range []int{0, 4} {
			var drop []int
			for i, v := range sk {
				if !v {
					continue
				}
				n, r := counts(i)
				if n < 2 || n > 6 || r != 1 {
					continue
				}
				p := func(j int) bool { return sk[i+dirs[(j+k)%8]] }
				if !(p(2) && p(4) && (p(0) || p(6))) {
					drop = append(drop, i)
				}
			}
			for _, i := range drop {
				sk[i] = false
				changed = true
			}
		}
		if !changed {
			break
		}
	}
	bottom := 0
	for i, v := range sk {
		if v && i/stride > bottom/stride {
			_, r := counts(i)
			if r == 1 {
				bottom = i
			}
		}
	}
	if bottom == 0 {
		return 0, 0
	}
	var seen [stride * stride]bool
	seen[bottom] = true
	q := []int{bottom}
	for range 10 {
		var next []int
		for _, i := range q {
			for _, d := range dirs {
				if sk[i+d] && !seen[i+d] {
					seen[i+d] = true
					next = append(next, i+d)
				}
			}
		}
		if len(next) == 0 {
			break
		}
		q = next
	}
	x, y := 0, 0
	for _, i := range q {
		x += bottom%stride - i%stride
		y += bottom/stride - i/stride
	}
	return float64(x) / float64(10*len(q)), float64(y) / float64(10*len(q))
}

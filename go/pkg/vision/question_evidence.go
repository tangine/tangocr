package vision

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/toulminhq/tangocr/go/pkg/codeblock"
)

// The no-fit path compares both candidates against the same reference set.
// Positive margins always favor the digit represented by the current view.
func questionEvidence(ref, labels, pixels []byte, indices []int, imgs []codeblock.Image, rows []any, withViews bool) error {
	var counts [10]int
	for _, d := range labels {
		if d > 9 {
			return fmt.Errorf("invalid reference digit")
		}
		counts[d]++
	}
	if slices.Min(counts[:]) < 12 {
		return fmt.Errorf("twelve references per digit required")
	}
	scores := make([]map[string][10]float64, len(rows))
	for i, r := range rows {
		var err error
		scores[i], err = optionScores(r.(observation))
		if err != nil {
			return err
		}
	}
	if withViews {
		compareRegions(ref, labels, imgs, rows)
	}
	x, names := pairDescriptors(ref, pixels, indices)
	for i, row := range rows {
		s := row.(observation)
		strokeGeometry(s, &x[len(labels)+i], slices.Index(names, "omitted"))
		if withViews {
			inkGeometry(s, &imgs[i])
		}
	}
	standardize(x, len(labels))
	distances(x, names, labels, scores, withViews)
	for i, r := range rows {
		s := r.(observation)
		a, b := s["other"].(int64), s["prediction"].(int)
		s["direction"] = a*10 + int64(b)
		diff := func(k string) float64 { return scores[i][k][a] - scores[i][k][b] }
		s["skeleton"] = diff("skeleton")
		s["kernel"] = min(diff("aux"), diff("joint"))
		if withViews {
			attachViews(s, scores[i])
		}
	}
	return nil
}

func optionScores(s observation) (map[string][10]float64, error) {
	opts, _ := s["options"].([]any)
	if len(opts) != 10 {
		return nil, fmt.Errorf("missing digit observations")
	}
	fields := map[string][10]float64{}
	for _, o := range opts {
		opt, _ := o.(observation)
		d, ok := opt["digit"].(int64)
		if !ok || d < 0 || d > 9 {
			return nil, fmt.Errorf("missing digit")
		}
		for _, key := range []string{"raw", "half", "full", "joint-gap", "aux-gap"} {
			v, ok := opt[key].(float64)
			if !ok {
				return nil, fmt.Errorf("missing score %s", key)
			}
			name := strings.TrimSuffix(key, "-gap")
			a := fields[name]
			a[d] = v
			fields[name] = a
		}
	}
	var mean [10]float64
	for i := range mean {
		mean[i] = (fields["raw"][i] + fields["half"][i] + fields["full"][i]) / 3
	}
	fields["mean"] = mean
	return fields, nil
}

func strokeGeometry(s observation, v *descriptor, omitted int) {
	var x, y [17]float64
	for i := range x {
		x[i] = float64(v[3276+2*i])
		y[i] = float64(v[3277+2*i])
	}
	s["count"] = float64(v[3137])
	s["length"] = float64(v[3275])
	s["omitted"] = float64(v[3993+omitted])
	s["closure"] = math.Hypot(x[0]-x[16], y[0]-y[16])
	s["reach"] = x[16] - x[13]
	s["drop"] = slices.Max(y[:]) - y[16]
	s["bend"] = x[16] - slices.Min(x[10:])
	s["span"] = slices.Max(x[:]) - slices.Min(x[:])
	s["start-x"] = x[0]
	s["end-x"] = x[16]
	s["bulge"] = min(slices.Max(x[:8]), slices.Max(x[9:])) - slices.Min(x[6:11])
}

func verticalExtent(ink *inkPlane, x, y, step int) int {
	n := 0
	for v := y + step; v >= 0 && v < 28; v += step {
		next := -1
		for _, dx := range []int{0, -1, 1} {
			k := x + dx
			if k >= 0 && k < 28 && ink[28*v+k] > .45 {
				next = k
				break
			}
		}
		if next < 0 {
			break
		}
		x = next
		n++
	}
	return n
}

func inkGeometry(s observation, img *codeblock.Image) {
	ink := makeExemplar(img, -1).ink
	stable, cross, pass := 0, 0, 0
	for _, l := range []float64{.25, .45, .65} {
		if holeStats(&ink, l)[0] > 0 {
			stable++
		}
	}
	for y := 8; y < 22; y++ {
		start := 0
		for x := 0; x < 28; x++ {
			if ink[y*28+x] < .45 {
				start = x + 1
				continue
			}
			if x-start < 5 {
				continue
			}
			for j := start + 2; j <= x; j++ {
				reach := min(verticalExtent(&ink, j, y, 1), verticalExtent(&ink, j, y, -1))
				cross = max(cross, min(reach, x-j))
				pass = max(pass, reach)
			}
		}
	}
	s["stable"] = float64(stable)
	s["cross"] = float64(cross)
	s["pass"] = float64(pass)
	s["shear"] = math.Abs(codeblock.MeasureDistortion(img).Shear)
	s["flat"] = s["horizontal"]
	s["down"] = s["dy"]
}

// Statistics are fitted on the reference prefix only.
func standardize(x []descriptor, n int) {
	var mu, m2 [4198]float64
	for i := range n {
		for j, v := range x[i] {
			d := float64(v) - mu[j]
			mu[j] += d / float64(i+1)
			m2[j] += d * (float64(v) - mu[j])
		}
	}
	for j, v := range m2 {
		floor := 1e-6
		if j >= 3993 {
			floor = .05
		}
		m2[j] = max(floor, math.Sqrt(v/float64(n-1)))
	}
	reviewParallel(len(x), func(i int) {
		for j, v := range x[i] {
			x[i][j] = float32(min(4, max(-4, (float64(v)-mu[j])/m2[j])))
		}
	})
}

func distances(x []descriptor, names []string, labels []byte, scores []map[string][10]float64, withViews bool) {
	for _, part := range []struct {
		name   string
		lo, hi int
		suffix []string
	}{
		{"space", 0, 3136, nil}, {"skeleton", 3136, 3993, nil}, {"path", 3993, 4198, nil},
		{"motion", 3993, 4198, []string{"inX", "inY", "outX", "outY", "signedArea", "taperPx"}},
		{"order", 3993, 4198, []string{"startX", "startY", "endX", "endY", "airPx", "headingCost"}},
	} {
		if !withViews && part.name != "skeleton" {
			continue
		}
		var cols []int
		for j := part.lo; j < part.hi; j++ {
			if part.suffix == nil {
				cols = append(cols, j)
				continue
			}
			for _, s := range part.suffix {
				if strings.HasSuffix(names[j-3993], s) {
					cols = append(cols, j)
					break
				}
			}
		}
		width := len(cols)
		block := make([]float32, len(x)*width)
		at := func(i int) []float32 { return block[i*width : (i+1)*width] }
		reviewParallel(len(x), func(i int) {
			v := at(i)
			for j, c := range cols {
				v[j] = x[i][c]
			}
			unit(v)
		})
		reviewParallel(len(scores), func(i int) {
			q := at(len(labels) + i)
			var near [10]neighborList
			for j := range near {
				for k := range near[j] {
					near[j][k] = 3
				}
			}
			for j, d := range labels {
				near[d].add(1 - innerProduct(q, at(j)))
			}
			var values [10]float64
			for d := range values {
				values[d] = -math.Log(max(0, near[d].avg(12)) + .0001)
			}
			scores[i][part.name] = values
		})
	}
}

func attachViews(s observation, scores map[string][10]float64) {
	orig := int64(s["prediction"].(int))
	alt := s["other"].(int64)
	var views [2]observation
	for side, d := range []int64{orig, alt} {
		rival := orig + alt - d
		v := observation{"digit": d, "rival": rival, "direction": 10*d + rival}
		for _, key := range []string{"shape", "pen", "claim", "supports"} {
			v[key] = observation{}
		}
		for _, key := range strings.Fields("area cy round rise loops flat down bar width stable cross pass shear count closure reach drop bend length omitted span start-x end-x bulge gap sep cost valid disagree") {
			v[key] = s[key]
		}
		for _, key := range []string{"whole", "high", "mid", "low"} {
			v[key] = float64(2*side-1) * s[key].(float64)
		}
		for key, a := range scores {
			best := math.Inf(-1)
			for j, x := range a {
				if int64(j) != d {
					best = max(best, x)
				}
			}
			v[key] = a[d] - best
			if key == "skeleton" {
				key = "bone"
			}
			v[key+"-diff"] = a[d] - a[rival]
		}
		views[side] = v
	}
	views[0]["other-shape"] = views[1]["shape"]
	views[1]["other-shape"] = views[0]["shape"]
	s["views"] = []any{views[0], views[1]}
	s["routed"] = int64(1)
	s["supports"] = views[1]["supports"]
	s["against"] = views[0]["supports"]
	s["claim"] = views[1]["claim"]
}

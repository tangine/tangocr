package vision

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"

	"github.com/toulminhq/tangocr/go/pkg/codeblock"
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
)

// A hole is counted on a half-pixel grid from holeCells empty cells.
const (
	holeGrid  = 60
	holeCells = 4
)

// MeasureStrokes reports the geometry of the two longest skeleton paths of
// each image: path ends, closed spaces, extents by band, scan-line crossings
// and the course of the main path. It reads only the stored stroke count, node
// count, path lengths, 17 path points, turning angles and the end points of
// the third and fourth paths, and it only measures. Positions are fractions of the box around both paths with the
// origin at the top left. A missing value is -1. An image without a path
// reports only the two counts.
func MeasureStrokes(ctx toulmin.Context, b toulmin.Backing) error {
	raw, err := toulmin.Arg[[]byte](ctx, b, "pixels")
	if err != nil {
		return err
	}
	if len(raw) == 0 || len(raw)%784 != 0 {
		return fmt.Errorf("expected 28x28 grayscale images")
	}
	rows := make([]any, len(raw)/784)
	jobs := make(chan int)
	var wg sync.WaitGroup
	for range min(8, runtime.GOMAXPROCS(0), (len(rows)+199)/200) {
		wg.Go(func() {
			for offset := range jobs {
				// The skeleton linking reads fields scaled per batch of 200 in source order.
				imgs := make([]codeblock.Image, min(200, len(rows)-offset))
				for i := range imgs {
					copy(imgs[i][:], raw[(offset+i)*784:])
				}
				linked := make([][857]float32, len(imgs))
				cols := map[string][]float64{}
				codeblock.MeasureSpatial(imgs, linked, cols)
				for i := range linked {
					rows[offset+i] = strokesOf(&linked[i], shortStrokes(cols, i))
				}
			}
		})
	}
	for i := 0; i < len(rows); i += 200 {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	return b.Set(ctx, "samples", rows)
}

// shortStrokes returns the two end points of the third and fourth longest
// paths of image row, as stored with the first trajectory hypothesis.
func shortStrokes(cols map[string][]float64, row int) [][2]point {
	var out [][2]point
	if cols["h1.present"][row] != 1 {
		return out
	}
	for _, want := range [2]float64{3, 4} {
		for j := 1; j <= 4; j++ {
			p := fmt.Sprintf("h1.s%d.", j)
			if math.Abs(cols[p+"id"][row]) == want {
				out = append(out, [2]point{{cols[p+"startX"][row], cols[p+"startY"][row]}, {cols[p+"endX"][row], cols[p+"endY"][row]}})
			}
		}
	}
	return out
}

// lineCrossings returns where the paths pass a horizontal (axis 1) or vertical
// (axis 0) line, as the other coordinate of each crossing.
func lineCrossings(paths [][]point, axis int, level float64) []float64 {
	var hits []float64
	pick := func(p point, k int) float64 {
		if k == 0 {
			return p.x
		}
		return p.y
	}
	for _, p := range paths {
		for i := range len(p) - 1 {
			a, c := pick(p[i], axis), pick(p[i+1], axis)
			if (a < level) != (c < level) {
				f := (level - a) / (c - a)
				u, v := pick(p[i], 1-axis), pick(p[i+1], 1-axis)
				hits = append(hits, u+(v-u)*f)
			}
		}
	}
	// Passes within 1.5 pixels of each other count once.
	slices.Sort(hits)
	var kept []float64
	for _, v := range hits {
		if len(kept) == 0 || v-kept[len(kept)-1] > 1.5 {
			kept = append(kept, v)
		}
	}
	return kept
}

func span(v []float64) (float64, float64) {
	if len(v) == 0 {
		return -1, -1
	}
	return slices.Min(v), slices.Max(v)
}

// enclosed draws the paths three cells thick on a half-pixel grid and returns
// the groups of empty cells that the outside cannot reach, as cell lists.
func enclosed(paths [][]point) [][][2]int {
	var g [holeGrid][holeGrid]bool
	mark := func(x, y float64) {
		cx, cy := int(math.Floor(2*x+.5))+2, int(math.Floor(2*y+.5))+2
		for dy := -1; dy <= 1; dy++ {
			for dx := -1; dx <= 1; dx++ {
				g[cy+dy][cx+dx] = true
			}
		}
	}
	for _, p := range paths {
		for i := range len(p) - 1 {
			for t := range 4 {
				f := float64(t) / 4
				mark(p[i].x+(p[i+1].x-p[i].x)*f, p[i].y+(p[i+1].y-p[i].y)*f)
			}
		}
		mark(p[len(p)-1].x, p[len(p)-1].y)
	}
	var seen [holeGrid][holeGrid]bool
	var groups [][][2]int
	for sy := range holeGrid {
		for sx := range holeGrid {
			if g[sy][sx] || seen[sy][sx] {
				continue
			}
			cells := [][2]int{{sx, sy}}
			seen[sy][sx] = true
			for k := 0; k < len(cells); k++ {
				c := cells[k]
				for _, d := range [4][2]int{{1, 0}, {-1, 0}, {0, 1}, {0, -1}} {
					x, y := c[0]+d[0], c[1]+d[1]
					if x < 0 || y < 0 || x >= holeGrid || y >= holeGrid || g[y][x] || seen[y][x] {
						continue
					}
					seen[y][x] = true
					cells = append(cells, [2]int{x, y})
				}
			}
			// The first group contains the corner and is the outside.
			if (sx != 0 || sy != 0) && len(cells) >= holeCells {
				groups = append(groups, cells)
			}
		}
	}
	return groups
}

func strokesOf(k *[857]float32, extra [][2]point) map[string]any {
	o := map[string]any{"strokes": float64(k[1]), "nodes": float64(k[2])}
	a, b := densePath(k[139:]), densePath(k[498:])
	if a == nil {
		return o
	}
	paths := [][]point{a}
	if b != nil {
		paths = append(paths, b)
	}
	all := append(slices.Clone(a), b...)
	x0, y0, x1, y1 := math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)
	for _, p := range all {
		x0, y0, x1, y1 = min(x0, p.x), min(y0, p.y), max(x1, p.x), max(y1, p.y)
	}
	w, h := max(x1-x0, 1), max(y1-y0, 1)
	nx := func(x float64) float64 { return (x - x0) / w }
	ny := func(y float64) float64 { return (y - y0) / h }
	l1, l2 := float64(k[139]), float64(k[498])
	o["second-share"] = l2 / (l1 + l2)
	o["width-per-height"] = (x1 - x0) / h
	o["box-width"], o["box-height"] = x1-x0, y1-y0

	// Path ends: the distance to the nearest other skeleton and where it lies. A far end is free.
	var ends []point
	names := [4]string{"main-start", "main-end", "second-start", "second-end"}
	for _, n := range names {
		o[n+"-free"], o[n+"-gap"], o[n+"-near-x"], o[n+"-near-y"] = 0., -1., -1., -1.
	}
	for s, p := range paths {
		for j, e := range [2]int{0, 64} {
			d, near := math.Inf(1), point{}
			for i, q := range p {
				if max(i-e, e-i) >= 16 {
					if r := math.Hypot(p[e].x-q.x, p[e].y-q.y); r < d {
						d, near = r, q
					}
				}
			}
			if len(paths) == 2 {
				for _, q := range paths[1-s] {
					if r := math.Hypot(p[e].x-q.x, p[e].y-q.y); r < d {
						d, near = r, q
					}
				}
			}
			n := names[2*s+j]
			o[n+"-gap"], o[n+"-near-x"], o[n+"-near-y"] = d/h, nx(near.x), ny(near.y)
			if d > freeEnd {
				ends = append(ends, point{nx(p[e].x), ny(p[e].y)})
				o[n+"-free"] = 1.
			}
		}
	}
	// Only the ends of the third and fourth paths are stored. An end far from
	// both long paths and from the other short path counts as free.
	for s, name := range [2]string{"third", "fourth"} {
		for _, part := range [2]string{"upper", "lower"} {
			o[name+"-"+part+"-x"], o[name+"-"+part+"-y"], o[name+"-"+part+"-free"] = -1., -1., 0.
		}
		if s >= len(extra) {
			continue
		}
		pair := extra[s]
		if pair[1].y < pair[0].y || pair[1].y == pair[0].y && pair[1].x < pair[0].x {
			pair[0], pair[1] = pair[1], pair[0]
		}
		others := slices.Clone(all)
		for j, st := range extra {
			if j != s {
				others = append(others, st[0], st[1])
			}
		}
		for i, part := range [2]string{"upper", "lower"} {
			e, d := pair[i], math.Inf(1)
			for _, q := range others {
				d = min(d, math.Hypot(e.x-q.x, e.y-q.y))
			}
			o[name+"-"+part+"-x"], o[name+"-"+part+"-y"] = nx(e.x), ny(e.y)
			if d > freeEnd {
				ends = append(ends, point{nx(e.x), ny(e.y)})
				o[name+"-"+part+"-free"] = 1.
			}
		}
	}
	o["free-ends"] = float64(len(ends))
	for _, band := range [3]string{"upper", "middle", "lower"} {
		count, left, right := 0, -1., -1.
		for _, e := range ends {
			in := e.y <= .35
			switch band {
			case "middle":
				in = e.y > .35 && e.y < .65
			case "lower":
				in = e.y >= .65
			}
			if !in {
				continue
			}
			if count == 0 {
				left, right = e.x, e.x
			}
			count++
			left, right = min(left, e.x), max(right, e.x)
		}
		o[band+"-ends"], o[band+"-end-leftmost"], o[band+"-end-rightmost"] = float64(count), left, right
	}

	// Extent across each third of the height and down each third of the width.
	lows, highs := [3]float64{-.01, 1. / 3, 2. / 3}, [3]float64{1. / 3, 2. / 3, 1.01}
	for i, band := range [3]string{"upper", "middle", "lower"} {
		var xs []float64
		for _, p := range all {
			if y := ny(p.y); y > lows[i] && y <= highs[i] {
				xs = append(xs, nx(p.x))
			}
		}
		left, right := span(xs)
		o[band+"-band-left"], o[band+"-band-right"], o[band+"-band-width"] = left, right, right-left
	}
	for i, band := range [3]string{"left", "center", "right"} {
		var ys []float64
		for _, p := range all {
			if x := nx(p.x); x > lows[i] && x <= highs[i] {
				ys = append(ys, ny(p.y))
			}
		}
		top, bottom := span(ys)
		o[band+"-band-top"], o[band+"-band-bottom"], o[band+"-band-height"] = top, bottom, bottom-top
	}

	// Crossings of three horizontal and three vertical lines.
	for i, name := range [3]string{"row-upper", "row-middle", "row-lower"} {
		hits := lineCrossings(paths, 1, y0+[3]float64{.25, .5, .75}[i]*(y1-y0))
		for j := range hits {
			hits[j] = nx(hits[j])
		}
		o[name+"-crossings"] = float64(len(hits))
		o[name+"-leftmost"], o[name+"-rightmost"] = span(hits)
	}
	for i, name := range [3]string{"column-left", "column-center", "column-right"} {
		hits := lineCrossings(paths, 0, x0+[3]float64{.25, .5, .75}[i]*(x1-x0))
		for j := range hits {
			hits[j] = ny(hits[j])
		}
		o[name+"-crossings"] = float64(len(hits))
		o[name+"-topmost"], o[name+"-bottommost"] = span(hits)
	}

	// Closed spaces, ordered from the top. Area is a share of the box.
	var holes [][7]float64
	for _, cells := range enclosed(paths) {
		sx, sy := 0., 0.
		left, right, top, bottom := math.Inf(1), math.Inf(-1), math.Inf(1), math.Inf(-1)
		for _, c := range cells {
			px, py := float64(c[0]-2)/2, float64(c[1]-2)/2
			sx, sy = sx+px, sy+py
			left, right, top, bottom = min(left, px), max(right, px), min(top, py), max(bottom, py)
		}
		n := float64(len(cells))
		holes = append(holes, [7]float64{ny(sy / n), nx(sx / n), ny(top), ny(bottom), nx(left), nx(right), n / 4 / (w * h)})
	}
	slices.SortFunc(holes, func(p, q [7]float64) int {
		for i := range p {
			if p[i] < q[i] {
				return -1
			}
			if p[i] > q[i] {
				return 1
			}
		}
		return 0
	})
	o["holes"] = float64(len(holes))
	upper := 0
	for _, hole := range holes {
		if hole[0] < .5 {
			upper++
		}
	}
	o["upper-holes"], o["lower-holes"] = float64(upper), float64(len(holes)-upper)
	none := [7]float64{-1, -1, -1, -1, -1, -1, 0}
	topHole, bottomHole, largest := none, none, none
	if len(holes) > 0 {
		topHole, bottomHole, largest = holes[0], holes[len(holes)-1], holes[0]
		for _, hole := range holes[1:] {
			if hole[6] > largest[6] {
				largest = hole
			}
		}
	}
	for i, name := range [3]string{"top-hole", "bottom-hole", "largest-hole"} {
		hole := [3][7]float64{topHole, bottomHole, largest}[i]
		o[name+"-y"], o[name+"-x"], o[name+"-top"], o[name+"-bottom"] = hole[0], hole[1], hole[2], hole[3]
		o[name+"-left"], o[name+"-right"], o[name+"-area"] = hole[4], hole[5], hole[6]
		o[name+"-height"], o[name+"-width"] = hole[3]-hole[2], hole[5]-hole[4]
	}

	// The main path followed from its stored start, which is its upper end.
	for i, name := range [5]string{"start", "quarter", "half", "three-quarter", "end"} {
		o["main-"+name+"-x"], o["main-"+name+"-y"] = nx(a[16*i].x), ny(a[16*i].y)
	}
	for i, name := range [2]string{"start", "end"} {
		p, q := a[56*i], a[56*i+8]
		dx, dy := q.x-p.x, q.y-p.y
		r := max(math.Hypot(dx, dy), 1e-9)
		o["main-"+name+"-heading-x"], o["main-"+name+"-heading-y"] = dx/r, dy/r
	}
	for i, band := range [3]string{"upper", "middle", "lower"} {
		var xs []float64
		for _, p := range a {
			if y := ny(p.y); y > lows[i] && y <= highs[i] {
				xs = append(xs, nx(p.x))
			}
		}
		o["main-"+band+"-left"], o["main-"+band+"-right"] = span(xs)
	}
	o["main-gap-share"] = math.Hypot(a[0].x-a[64].x, a[0].y-a[64].y) / l1
	top, bottom, left, right := 0, 0, 0, 0
	for i, p := range a {
		if p.y < a[top].y {
			top = i
		}
		if p.y > a[bottom].y {
			bottom = i
		}
		if p.x < a[left].x {
			left = i
		}
		if p.x > a[right].x {
			right = i
		}
	}
	o["main-width"], o["main-height"] = (a[right].x-a[left].x)/w, (a[bottom].y-a[top].y)/h
	for i, name := range [4]string{"top", "bottom", "left", "right"} {
		at := [4]int{top, bottom, left, right}[i]
		o["main-"+name+"-at"] = float64(at) / 64
		o["main-"+name+"-x"], o["main-"+name+"-y"] = nx(a[at].x), ny(a[at].y)
	}
	// Turning is clockwise positive on screen.
	var sums [3][3]float64
	for i, t := range k[174:189] {
		part := 1
		if i >= 8 {
			part = 2
		}
		v := float64(t)
		for _, j := range [2]int{0, part} {
			sums[j][0] += v
			sums[j][1] += max(v, 0)
			sums[j][2] += min(v, 0)
		}
	}
	for j, name := range [3]string{"main-turn", "main-first", "main-second"} {
		net := name + "-turn"
		if j == 0 {
			net = name
		}
		o[net], o[name+"-clockwise"], o[name+"-counter"] = sums[j][0], sums[j][1], -sums[j][2]
	}
	o["main-turn-size"] = math.Abs(sums[0][0])
	// The running sum of turning: its lowest and highest point and the swing back after each.
	var run [16]float64
	low, high := 0, 0
	for i, t := range k[174:189] {
		run[i+1] = run[i] + float64(t)
		if run[i+1] < run[low] {
			low = i + 1
		}
		if run[i+1] > run[high] {
			high = i + 1
		}
	}
	o["main-turn-low"], o["main-turn-high"] = -run[low], run[high]
	o["main-turn-low-at"], o["main-turn-high-at"] = float64(low)/15, float64(high)/15
	o["main-rise-after-low"] = slices.Max(run[low:]) - run[low]
	o["main-fall-after-high"] = run[high] - slices.Min(run[high:])

	for _, key := range [11]string{"start-x", "start-y", "end-x", "end-y", "center-x", "center-y", "width", "height", "gap-share", "start-on-main", "end-on-main"} {
		o["second-"+key] = -1.
	}
	if b != nil {
		sx, sy := 0., 0.
		bx0, by0, bx1, by1 := math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)
		for _, p := range b {
			sx, sy = sx+p.x, sy+p.y
			bx0, by0, bx1, by1 = min(bx0, p.x), min(by0, p.y), max(bx1, p.x), max(by1, p.y)
		}
		o["second-start-x"], o["second-start-y"] = nx(b[0].x), ny(b[0].y)
		o["second-end-x"], o["second-end-y"] = nx(b[64].x), ny(b[64].y)
		o["second-center-x"], o["second-center-y"] = nx(sx/65), ny(sy/65)
		o["second-width"], o["second-height"] = (bx1-bx0)/w, (by1-by0)/h
		for i, name := range [2]string{"start", "end"} {
			best, at := math.Inf(1), 0
			for j, q := range a {
				if r := math.Hypot(b[64*i].x-q.x, b[64*i].y-q.y); r < best {
					best, at = r, j
				}
			}
			o["second-"+name+"-on-main"] = float64(at) / 64
		}
		o["second-gap-share"] = math.Hypot(b[0].x-b[64].x, b[0].y-b[64].y) / l2
	}
	return o
}

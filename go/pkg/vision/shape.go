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

// Distances are in original pixels. A loop must enclose at least minLoopArea.
const (
	loopTouch   = 1.5
	crossTouch  = 2.0
	freeEnd     = 2.5
	minLoopArea = 8.0
)

type point struct{ x, y float64 }

// MeasureShape reports what a reader can check on the skeleton drawing of each
// image: free ends, closed loops, band extents and turning of the main path.
// It only measures. Positions are fractions of the skeleton box with the
// origin at the top left; a missing end or loop is reported as -1.
func MeasureShape(ctx toulmin.Context, b toulmin.Backing) error {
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
				codeblock.MeasureSpatial(imgs, linked, nil)
				for i := range linked {
					rows[offset+i] = shapeOf(&linked[i])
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

// densePath returns 65 points along one stored path, or nil when it is absent.
func densePath(k []float32) []point {
	if k[0] <= 0 {
		return nil
	}
	out := make([]point, 0, 65)
	at := func(i int) point { return point{float64(k[1+2*i]), float64(k[2+2*i])} }
	for i := range 16 {
		p, q := at(i), at(i+1)
		for t := range 4 {
			f := float64(t)
			out = append(out, point{p.x + (q.x-p.x)*f/4, p.y + (q.y-p.y)*f/4})
		}
	}
	return append(out, at(16))
}

func polygonArea(p []point) float64 {
	var s float64
	for i, a := range p {
		c := p[(i+1)%len(p)]
		s += a.x*c.y - c.x*a.y
	}
	return math.Abs(s / 2)
}

func gap(a, b point) float64 { return math.Hypot(a.x-b.x, a.y-b.y) }

func reversed(p []point) []point {
	out := slices.Clone(p)
	slices.Reverse(out)
	return out
}

// selfLoops finds stretches of one path that return to themselves, shortest first.
func selfLoops(p []point, add func([]point)) {
	type span struct{ n, i, j int }
	var cand []span
	for i := 0; i < 65-16; i++ {
		for j := i + 16; j < 65; j++ {
			if gap(p[i], p[j]) <= loopTouch {
				cand = append(cand, span{j - i, i, j})
				break
			}
		}
	}
	slices.SortFunc(cand, func(a, b span) int {
		if a.n != b.n {
			return a.n - b.n
		}
		return a.i - b.i
	})
	var taken [][2]int
next:
	for _, c := range cand {
		inner := -1
		for k, t := range taken {
			if t[0] >= c.i && t[1] <= c.j {
				if inner < 0 {
					inner = k
				}
				continue
			}
			if !(t[1] <= c.i+4 || t[0] >= c.j-4) {
				continue next
			}
		}
		if inner >= 0 {
			// The rest of an enclosing stretch is a loop of its own, as in an 8.
			t := taken[inner]
			if (t[0]-c.i)+(c.j-t[1]) < 16 {
				continue
			}
			add(append(slices.Clone(p[c.i:t[0]+1]), p[t[1]:c.j+1]...))
		} else {
			add(p[c.i : c.j+1])
		}
		taken = append(taken, [2]int{c.i, c.j})
	}
}

// crossLoops finds a loop closed by the two paths together.
func crossLoops(a, b []point, add func([]point)) {
	touch := func(end point, other []point) int {
		best, at := math.Inf(1), -1
		for k, q := range other {
			if d := gap(end, q); d < best {
				best, at = d, k
			}
		}
		if best <= crossTouch {
			return at
		}
		return -1
	}
	b0, b1 := touch(b[0], a), touch(b[64], a)
	a0, a1 := touch(a[0], b), touch(a[64], b)
	bridge := func(base, arc []point, first, last int) {
		lo, hi := min(first, last), max(first, last)
		poly := slices.Clone(base[lo : hi+1])
		if first == lo {
			poly = append(poly, reversed(arc)...)
		} else {
			poly = append(poly, arc...)
		}
		add(poly)
	}
	switch {
	case b0 >= 0 && b1 >= 0 && max(b0-b1, b1-b0) >= 8:
		bridge(a, b, b0, b1)
	case a0 >= 0 && a1 >= 0 && max(a0-a1, a1-a0) >= 8:
		bridge(b, a, a0, a1)
	default:
		run := func(p []point, from, to int) []point {
			if to >= from {
				return slices.Clone(p[from : to+1])
			}
			return reversed(p[to : from+1])
		}
		for _, ea := range [2][2]int{{0, a0}, {64, a1}} {
			for _, eb := range [2][2]int{{0, b0}, {64, b1}} {
				if ea[1] < 0 || eb[1] < 0 {
					continue
				}
				pa, pb := run(a, eb[1], ea[0]), run(b, ea[1], eb[0])
				if len(pa) >= 8 && len(pb) >= 8 {
					add(append(pa, pb...))
				}
			}
		}
	}
}

func shapeOf(k *[857]float32) map[string]any {
	o := map[string]any{"paths": float64(k[1])}
	a, b := densePath(k[139:]), densePath(k[498:])
	if a == nil {
		return o
	}
	all := append(slices.Clone(a), b...)
	x0, y0, x1, y1 := math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)
	for _, p := range all {
		x0, y0, x1, y1 = min(x0, p.x), min(y0, p.y), max(x1, p.x), max(y1, p.y)
	}
	w, h := max(x1-x0, 1), max(y1-y0, 1)
	nx := func(p point) float64 { return (p.x - x0) / w }
	ny := func(p point) float64 { return (p.y - y0) / h }
	l1, l2 := float64(k[139]), float64(k[498])
	o["second-share"] = l2 / (l1 + l2)
	o["width-per-height"] = (x1 - x0) / h

	// A path end is free when no other part of the two paths comes near it.
	var ends []point
	for _, pair := range [2][2][]point{{a, b}, {b, a}} {
		p, other := pair[0], pair[1]
		if p == nil {
			continue
		}
		for _, e := range [2]int{0, 64} {
			d := math.Inf(1)
			for i, q := range p {
				if max(i-e, e-i) >= 16 {
					d = min(d, gap(p[e], q))
				}
			}
			for _, q := range other {
				d = min(d, gap(p[e], q))
			}
			if d > freeEnd {
				ends = append(ends, point{nx(p[e]), ny(p[e])})
			}
		}
	}
	o["free-ends"] = float64(len(ends))
	for _, band := range []string{"upper", "middle", "lower"} {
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

	// Horizontal extent of the skeleton in each third of the box height.
	for i, band := range []string{"upper", "middle", "lower"} {
		lo, hi := []float64{-.01, 1. / 3, 2. / 3}[i], []float64{1. / 3, 2. / 3, 1.01}[i]
		left, right := -1., -1.
		for _, p := range all {
			if y := ny(p); y > lo && y <= hi {
				if left < 0 {
					left, right = nx(p), nx(p)
				}
				left, right = min(left, nx(p)), max(right, nx(p))
			}
		}
		o[band+"-band-left"], o[band+"-band-right"], o[band+"-band-width"] = left, right, right-left
	}

	type loop struct{ cy, top, bottom, area float64 }
	var loops []loop
	add := func(poly []point) {
		if len(poly) < 3 || polygonArea(poly) < minLoopArea {
			return
		}
		l := loop{top: math.Inf(1), bottom: math.Inf(-1), area: polygonArea(poly) / (w * h)}
		for _, p := range poly {
			y := ny(p)
			l.cy += y / float64(len(poly))
			l.top, l.bottom = min(l.top, y), max(l.bottom, y)
		}
		loops = append(loops, l)
	}
	selfLoops(a, add)
	if b != nil {
		selfLoops(b, add)
		crossLoops(a, b, add)
	}
	slices.SortStableFunc(loops, func(p, q loop) int {
		switch {
		case p.cy < q.cy:
			return -1
		case p.cy > q.cy:
			return 1
		}
		return 0
	})
	o["loops"] = float64(len(loops))
	o["top-loop-center-y"], o["bottom-loop-center-y"] = -1., -1.
	o["largest-loop-area"], o["largest-loop-height"] = 0., 0.
	if len(loops) > 0 {
		o["top-loop-center-y"], o["bottom-loop-center-y"] = loops[0].cy, loops[len(loops)-1].cy
		big := loops[0]
		for _, l := range loops[1:] {
			if l.area > big.area {
				big = l
			}
		}
		o["largest-loop-area"], o["largest-loop-height"] = big.area, big.bottom-big.top
	}

	// The main path as stored: 17 points and 15 turning angles, clockwise positive on screen.
	first, last := point{float64(k[140]), float64(k[141])}, point{float64(k[172]), float64(k[173])}
	o["main-gap-share"] = gap(first, last) / l1
	mx0, my0, mx1, my1 := math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)
	for i := range 17 {
		p := point{float64(k[140+2*i]), float64(k[141+2*i])}
		mx0, my0, mx1, my1 = min(mx0, p.x), min(my0, p.y), max(mx1, p.x), max(my1, p.y)
	}
	o["main-width"], o["main-height"] = (mx1-mx0)/w, (my1-my0)/h
	var clockwise, counter float64
	for _, t := range k[174:189] {
		clockwise += max(float64(t), 0)
		counter -= min(float64(t), 0)
	}
	o["main-turn-clockwise"], o["main-turn-counter"] = clockwise, counter
	return o
}

package codeblock

import "fmt"

// A missing hypothesis has present=0. A missing stroke has id=0.
// Position is measured in original pixels. Y increases downwards.
type trajectoryColumns map[string][]float64

func (out trajectoryColumns) write(row, n int, paths [][]int, f *[784]localField) {
	set := func(name string, v float64) {
		if row == 0 {
			out[name] = make([]float64, n)
		}
		out[name][row] = v
	}
	h := inferTrajectories(paths, f)
	set("strokes", float64(len(paths)))
	set("omitted", float64(max(0, len(paths)-maxPaths)))
	set("tried", float64(h.tried))
	set("kept", float64(h.kept))
	gap := 0.
	if h.kept > 1 {
		gap = h.best[1].cost() - h.best[0].cost()
	}
	set("costGap", gap)
	for i, t := range h.best {
		prefix := fmt.Sprintf("h%d.", i+1)
		present := 0.
		if i < h.kept {
			present = 1
		}
		set(prefix+"present", present)
		set(prefix+"cost", t.cost())
		set(prefix+"airPx", t.travel)
		set(prefix+"headingCost", t.heading)
		set(prefix+"originCost", t.origin)
		set(prefix+"taper", t.taper)
		for j, d := range t.strokes {
			p := fmt.Sprintf("%ss%d.", prefix, j+1)
			set(p+"id", float64(d.id))
			set(p+"startX", float64(d.start%28))
			set(p+"startY", float64(d.start/28))
			set(p+"endX", float64(d.end%28))
			set(p+"endY", float64(d.end/28))
			set(p+"inX", d.inX)
			set(p+"inY", d.inY)
			set(p+"outX", d.outX)
			set(p+"outY", d.outY)
			set(p+"taperPx", d.taper)
			set(p+"signedArea", d.turn)
		}
	}
}

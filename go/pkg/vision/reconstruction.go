package vision

import (
	"fmt"
	"math"
	"sort"

	"github.com/toulminhq/tangocr/go/pkg/codeblock"
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
)

type exemplar struct {
	index  int
	ink    inkPlane
	smooth [784]float32
}

func makeExemplar(img *codeblock.Image, index int) (e exemplar) {
	return scaledExemplar(img, index, .7)
}
func scaledExemplar(img *codeblock.Image, index int, scale float64) (e exemplar) {
	e.index = index
	d := codeblock.MeasureDistortion(img)
	if d.SigmaY == 0 {
		return
	}
	var src inkPlane
	for i, x := range img {
		src[i] = float64(x) / 255
	}
	shear := scale * d.Shear
	sx := math.Sqrt(max(0, d.SigmaX*d.SigmaX-shear*(2*d.Shear-shear)*d.SigmaY*d.SigmaY))
	sx = min(6, max(3, sx)) / 4.2
	for i := range e.ink {
		y := (float64(i/28) - 13.5) * d.SigmaY / 5.5
		x := (float64(i%28)-13.5)*sx + shear*y
		e.ink[i], _, _ = src.sample(13.5+d.OffsetX+x, 13.5+d.OffsetY+y)
	}
	z := blur(&e.ink)
	var sq float64
	for _, v := range z {
		sq += v * v
	}
	if sq > 0 {
		for i, v := range z {
			e.smooth[i] = float32(v / math.Sqrt(sq))
		}
	}
	return
}

type explanation struct{ mean, best, upper float64 }

// Shortlist by cosine similarity. Rank whole-image and upper-half fits independently.
func explainInk(ref []exemplar, goal *exemplar) (explanation, bool) {
	var closest [8]*exemplar
	var sims [8]float64
	for i := range ref {
		e := &ref[i]
		if e.index == goal.index {
			continue
		}
		sim := innerProduct(e.smooth[:], goal.smooth[:])
		if sim <= sims[7] {
			continue
		}
		j := 7
		for j > 0 && sim > sims[j-1] {
			sims[j], closest[j] = sims[j-1], closest[j-1]
			j--
		}
		sims[j], closest[j] = sim, e
	}
	if closest[7] == nil {
		return explanation{}, false
	}
	var costs, tops [8]float64
	for i, e := range closest {
		c := deform(&e.ink, &goal.ink)
		costs[i], tops[i] = c.total, c.top
	}
	sort.Float64s(costs[:])
	sort.Float64s(tops[:])
	return explanation{(costs[0] + costs[1] + costs[2]) / 3, costs[0], (tops[0] + tops[1] + tops[2]) / 3}, true
}

func (a explanation) compare(b explanation, opt map[string]any) {
	ratio := func(x, y float64) float64 { return math.Log(max(x, 1e-12) / max(y, 1e-12)) }
	opt["fit-advantage"] = ratio(a.mean, b.mean)
	opt["best-advantage"] = ratio(a.best, b.best)
	opt["upper-advantage"] = ratio(a.upper, b.upper)
}

func reconstruction(ctx toulmin.Context, b toulmin.Backing, labels []byte, rows []any) error {
	left, err := toulmin.Arg[int64](ctx, b, "left")
	if err != nil {
		return err
	}
	right, err := toulmin.Arg[int64](ctx, b, "right")
	if err != nil {
		return err
	}
	if left == right || left < 0 || left > 9 || right < 0 || right > 9 {
		return fmt.Errorf("invalid reconstruction pair")
	}
	ref, err := toulmin.Arg[[]byte](ctx, b, "reference")
	if err != nil {
		return err
	}
	pixels, err := toulmin.Arg[[]byte](ctx, b, "pixels")
	if err != nil {
		return err
	}
	if len(ref) != 784*len(labels) || len(pixels) != 784*len(rows) {
		return fmt.Errorf("inconsistent reconstruction images")
	}
	var templates [2][]exemplar
	for k, d := range []int64{left, right} {
		for j, label := range labels {
			if int64(label) == d {
				templates[k] = append(templates[k], makeExemplar((*codeblock.Image)(ref[784*j:]), j))
			}
		}
	}
	reviewParallel(len(rows), func(i int) {
		opts := rows[i].(map[string]any)["options"].([]any)
		var pair [2]map[string]any
		for _, v := range opts {
			opt := v.(map[string]any)
			switch opt["digit"] {
			case left:
				pair[0] = opt
			case right:
				pair[1] = opt
			}
		}
		// Only a unique rival can be reconsidered. Avoid fitting unused pairs.
		if pair[0]["runner"] != right && pair[1]["runner"] != left {
			return
		}
		goal := makeExemplar((*codeblock.Image)(pixels[784*i:]), -1)
		a, ok := explainInk(templates[0], &goal)
		if !ok {
			return
		}
		c, ok := explainInk(templates[1], &goal)
		if !ok {
			return
		}
		if pair[0]["runner"] == right {
			a.compare(c, pair[0])
			pair[0]["fit-alternative"] = right
		}
		if pair[1]["runner"] == left {
			c.compare(a, pair[1])
			pair[1]["fit-alternative"] = left
		}
	})
	return nil
}

package vision

import (
	"fmt"
	"github.com/toulminhq/tangocr/go/pkg/codeblock"
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
	"math"
)

// MeasureGlyph measures one 28x28 grayscale glyph. Width is estimated by
// twice the ink mass divided by total horizontal and vertical variation.
func MeasureGlyph(ctx toulmin.Context, b toulmin.Backing) error {
	raw, err := toulmin.Arg[[]byte](ctx, b, "pixels")
	if err != nil {
		return err
	}
	if len(raw) != 784 {
		return fmt.Errorf("expected one 28x28 image")
	}
	var border, lo, hi int
	lo = 255
	for i, v := range raw {
		if i < 28 || i >= 756 || i%28 == 0 || i%28 == 27 {
			border += int(v)
		}
		lo = min(lo, int(v))
		hi = max(hi, int(v))
	}
	img := codeblock.Image(raw)
	if border > 108*127 {
		for i, v := range img {
			img[i] = 255 - v
		}
	}
	d := codeblock.MeasureDistortion(&img)
	var mass, perimeter float64
	var edge, isolated, gaps int
	for i, v := range img {
		mass += float64(v)
		x, y := i%28, i/28
		if x == 0 {
			perimeter += float64(v)
		} else {
			perimeter += math.Abs(float64(v) - float64(img[i-1]))
		}
		if y == 0 {
			perimeter += float64(v)
		} else {
			perimeter += math.Abs(float64(v) - float64(img[i-28]))
		}
		if x == 27 {
			perimeter += float64(v)
		}
		if y == 27 {
			perimeter += float64(v)
		}
		if x*y == 0 || x == 27 || y == 27 {
			if v >= 100 {
				edge++
			}
			continue
		}
		a, z := neighbors(&img, i)
		if v >= 100 && z < 30 {
			isolated++
		}
		if v < 30 && a >= 180 {
			gaps++
		}
	}
	span := float64(max(d.Width, d.Height))
	m := map[string]float64{"borderMean": float64(border) / 108, "contrast": float64(hi - lo), "ink": mass / 255, "span": span, "tilt": d.TiltDegrees, "offset": math.Hypot(d.OffsetX, d.OffsetY), "width": 2 * mass / max(perimeter, 1), "edge": float64(edge), "isolated": float64(isolated), "gaps": float64(gaps)}
	return b.Set(ctx, "metrics", m)
}

func neighbors(img *codeblock.Image, i int) (byte, byte) {
	var bridge, peak byte
	for _, s := range [...]int{1, 27, 28, 29} {
		a, b := img[i-s], img[i+s]
		bridge = max(bridge, min(a, b))
		peak = max(peak, a, b)
	}
	return bridge, peak
}

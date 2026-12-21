package vision

import (
	"fmt"
	"github.com/toulminhq/tangocr/go/pkg/codeblock"
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
	"math"
)

// NormalizeGlyph applies caller-selected corrections to a copy. Missing keys
// are identity. Shear and center are fractions, scale is a magnification,
// rotation is in degrees, stroke is a signed fractional morphology step.
func NormalizeGlyph(ctx toulmin.Context, b toulmin.Backing) error {
	raw, err := toulmin.Arg[[]byte](ctx, b, "pixels")
	if err != nil {
		return err
	}
	cfg, err := toulmin.Arg[map[string]float64](ctx, b, "adjustments")
	if err != nil {
		return err
	}
	if len(raw) != 784 {
		return fmt.Errorf("expected one 28x28 image")
	}
	for k, x := range cfg {
		lo, hi := 0., 1.
		switch k {
		case "rotation":
			lo, hi = -180, 180
		case "scale":
			lo, hi = 1.0/28, 28
		case "stroke":
			lo = -1
		case "invert", "contrast", "center", "shear", "denoise", "bridge":
		default:
			return fmt.Errorf("unknown glyph adjustment %q", k)
		}
		if !(x >= lo && x <= hi) {
			return fmt.Errorf("invalid glyph adjustment %q", k)
		}
	}
	img := codeblock.Image(raw)
	scale, ok := cfg["scale"]
	if !ok {
		scale = 1
	}
	var lo, hi byte = 255, 0
	for i, v := range img {
		img[i] = mixGlyph(v, 255-v, cfg["invert"])
		lo = min(lo, img[i])
		hi = max(hi, img[i])
	}
	if hi > lo && cfg["contrast"] > 0 {
		for i, v := range img {
			img[i] = mixGlyph(v, byte(int(v-lo)*255/int(hi-lo)), cfg["contrast"])
		}
	}
	if cfg["denoise"] > 0 || cfg["bridge"] > 0 {
		src := img
		for i, v := range src {
			if i < 28 || i >= 756 || i%28 == 0 || i%28 == 27 {
				continue
			}
			a, z := neighbors(&src, i)
			if z < 30 {
				img[i] = mixGlyph(v, 0, cfg["denoise"])
			} else {
				img[i] = mixGlyph(v, max(v, a), cfg["bridge"])
			}
		}
	}
	if scale != 1 || cfg["center"] != 0 || cfg["shear"] != 0 || cfg["rotation"] != 0 {
		d := codeblock.MeasureDistortion(&img)
		src := img
		sn, cs := math.Sincos(cfg["rotation"] * math.Pi / 180)
		for i := range img {
			x, y := (float64(i%28)-13.5)/scale, (float64(i/28)-13.5)/scale
			dy := y*cs - x*sn
			v := 13.5 + dy + d.OffsetY*cfg["center"]
			u := 13.5 + x*cs + y*sn + d.OffsetX*cfg["center"] + d.Shear*cfg["shear"]*(v-13.5-d.OffsetY)
			img[i] = sampleGlyph(&src, u, v)
		}
	}
	if s := cfg["stroke"]; s != 0 {
		src := img
		for i, v := range src {
			if i < 28 || i >= 756 || i%28 == 0 || i%28 == 27 {
				continue
			}
			target := v
			for _, j := range [...]int{i - 1, i + 1, i - 28, i + 28} {
				if s > 0 {
					target = max(target, src[j])
				} else {
					target = min(target, src[j])
				}
			}
			img[i] = mixGlyph(v, target, math.Abs(s))
		}
	}
	return b.Set(ctx, "normalized", img[:])
}
func mixGlyph(a, b byte, t float64) byte { return byte(math.Round(float64(a)*(1-t) + float64(b)*t)) }
func sampleGlyph(img *codeblock.Image, x, y float64) byte {
	if x <= -1 || x >= 28 || y <= -1 || y >= 28 {
		return 0
	}
	l, t := int(math.Floor(x)), int(math.Floor(y))
	var v float64
	for j := t; j <= t+1; j++ {
		for i := l; i <= l+1; i++ {
			if i >= 0 && i < 28 && j >= 0 && j < 28 {
				v += float64(img[28*j+i]) * (1 - math.Abs(x-float64(i))) * (1 - math.Abs(y-float64(j)))
			}
		}
	}
	return byte(math.Round(min(255., v)))
}

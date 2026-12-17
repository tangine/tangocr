package vision

import (
	"fmt"
	"github.com/toulminhq/tangocr/go/pkg/codeblock"
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
)

// MeasureDistortion returns one value per image for each geometric measurement.
func MeasureDistortion(ctx toulmin.Context, b toulmin.Backing) error {
	raw, err := toulmin.Arg[[]byte](ctx, b, "pixels")
	if err != nil {
		return err
	}
	if len(raw) == 0 || len(raw)%784 != 0 {
		return fmt.Errorf("expected 28x28 grayscale images")
	}
	n := len(raw) / 784
	cols := map[string][]float64{}
	for _, name := range []string{"inkWidthPx", "inkHeightPx", "offsetXPx", "offsetYPx", "sigmaXPx", "sigmaYPx", "shear", "tiltDegrees"} {
		cols[name] = make([]float64, n)
	}
	for i := 0; i < n; i++ {
		d := codeblock.MeasureDistortion((*codeblock.Image)(raw[i*784:]))
		cols["inkWidthPx"][i], cols["inkHeightPx"][i] = float64(d.Width), float64(d.Height)
		cols["offsetXPx"][i], cols["offsetYPx"][i] = d.OffsetX, d.OffsetY
		cols["sigmaXPx"][i], cols["sigmaYPx"][i] = d.SigmaX, d.SigmaY
		cols["shear"][i], cols["tiltDegrees"][i] = d.Shear, d.TiltDegrees
	}
	return b.Set(ctx, "distortion", cols)
}

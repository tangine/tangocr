package vision

import (
	"math"

	"github.com/toulminhq/toulmin/go/pkg/toulmin"
)

// graded places value between low and high as a share from 0 to 1. With the
// optional minus it places the difference value - minus instead.
// A missing or non-numeric input, or low not below high, reports false.
func graded(ctx toulmin.Context, b toulmin.Backing) (float64, bool) {
	var in [4]float64
	for i, name := range [4]string{"value", "low", "high", "minus"} {
		v, found := b.Get(ctx, name)
		switch n := v.(type) {
		case float64:
			in[i] = n
		case int64:
			in[i] = float64(n)
		default:
			if i < 3 || found {
				return 0, false
			}
		}
	}
	x := in[0] - in[3]
	if math.IsNaN(x) || !(in[1] < in[2]) {
		return 0, false
	}
	return max(0, min(1, (x-in[1])/(in[2]-in[1]))), true
}

// Rises holds fully when value reaches high and not at all at or below low.
// Between the two the verdict grows linearly from -1 to +1.
func Rises(ctx toulmin.Context, b toulmin.Backing) (float64, any) {
	share, ok := graded(ctx, b)
	if !ok {
		return -1, nil
	}
	return 2*share - 1, nil
}

// Falls holds fully at or below low and not at all when value reaches high.
// Between the two the verdict falls linearly from +1 to -1.
func Falls(ctx toulmin.Context, b toulmin.Backing) (float64, any) {
	share, ok := graded(ctx, b)
	if !ok {
		return -1, nil
	}
	return 1 - 2*share, nil
}

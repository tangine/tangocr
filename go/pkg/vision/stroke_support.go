package vision

import (
	"fmt"
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
)

// StrokeSupport measures label frequencies weighted by stroke similarity.
// No test label is accepted. The workflow supplies the observation settings.
func StrokeSupport(ctx toulmin.Context, b toulmin.Backing) error {
	return readSupport(ctx, b, false)
}

// RidgeSupport compares size-normalized strokes using local kernel regression.
func RidgeSupport(ctx toulmin.Context, b toulmin.Backing) error {
	return readSupport(ctx, b, true)
}
func readSupport(ctx toulmin.Context, b toulmin.Backing, ridge bool) error {
	train, err := toulmin.Arg[[]byte](ctx, b, "reference")
	if err != nil {
		return err
	}
	labels, err := toulmin.Arg[[]byte](ctx, b, "labels")
	if err != nil {
		return err
	}
	query, err := toulmin.Arg[[]byte](ctx, b, "pixels")
	if err != nil {
		return err
	}
	k, err := toulmin.Arg[int64](ctx, b, "count")
	if err != nil {
		return err
	}
	percent, err := toulmin.Arg[int64](ctx, b, "deskew")
	if err != nil {
		return err
	}
	decay, err := toulmin.Arg[int64](ctx, b, "decay")
	if err != nil {
		return err
	}
	if ridge && k > 512 {
		return fmt.Errorf("local ridge count exceeds 512")
	}
	if len(train) != len(labels)*784 || len(query) == 0 || len(query)%784 != 0 || k < 1 || k > int64(len(labels)) || percent < 0 || percent > 100 || decay < 0 {
		return fmt.Errorf("invalid 28x28 images, reference labels or stroke parameters")
	}
	return b.Set(ctx, "support", observe(train, labels, query, int(k), float64(percent)/100, float64(decay), ridge))
}

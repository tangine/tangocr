package vision

import (
	"fmt"

	"github.com/toulminhq/toulmin/go/pkg/toulmin"
)

// JoinViews aligns three independent measurements by image and label.
// Missing neighbors have weight zero. Include every observed training
// label in the comparisons, even when all three weights are zero.
func JoinViews(ctx toulmin.Context, b toulmin.Backing) error {
	raw, err := toulmin.Arg[support](ctx, b, "raw")
	if err != nil {
		return err
	}
	half, err := toulmin.Arg[support](ctx, b, "half")
	if err != nil {
		return err
	}
	full, err := toulmin.Arg[support](ctx, b, "full")
	if err != nil {
		return err
	}
	labels, err := toulmin.Arg[[]byte](ctx, b, "labels")
	if err != nil {
		return err
	}
	if len(raw) != len(half) || len(raw) != len(full) || len(labels) == 0 {
		return fmt.Errorf("inconsistent stroke observations")
	}
	var extra []margins
	if b.Find("in:extra") != nil {
		extra, err = extraMargins(ctx, b, labels, len(raw))
		if err != nil {
			return err
		}
	}
	var present [256]bool
	for _, d := range labels {
		present[d] = true
	}
	rows := make([]any, len(raw))
	for i := range raw {
		var options []any
		for d, ok := range present {
			if !ok {
				continue
			}
			option := map[string]any{"digit": int64(d), "raw": raw[i][byte(d)], "half": half[i][byte(d)], "full": full[i][byte(d)]}
			if extra != nil {
				option["joint-gap"] = extra[i].joint[d]
				option["aux-gap"] = extra[i].aux[d]
			}
			options = append(options, option)
		}
		rows[i] = map[string]any{"options": options}
	}
	return b.Set(ctx, "samples", rows)
}

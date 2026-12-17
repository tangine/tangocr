package vision

import (
	"fmt"

	"github.com/toulminhq/toulmin/go/pkg/toulmin"
)

// Alternatives exposes the full set for comparisons and its nonzero subset
// for iteration. A label with zero support cannot beat any other label.
func Alternatives(ctx toulmin.Context, b toulmin.Backing) error {
	rows, err := toulmin.Arg[[]any](ctx, b, "options")
	if err != nil {
		return err
	}
	var candidates []any
	for _, row := range rows {
		v, ok := row.(map[string]any)
		if !ok {
			return fmt.Errorf("invalid observation")
		}
		if v["raw"] != 0.0 || v["half"] != 0.0 || v["full"] != 0.0 {
			candidates = append(candidates, row)
		}
	}
	if err := b.Set(ctx, "candidates", candidates); err != nil {
		return err
	}
	return b.Set(ctx, "rivals", rows)
}

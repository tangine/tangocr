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
	var review []reviewEvidence
	if b.Find("in:review") != nil {
		review, err = reviewScores(ctx, b, labels, len(raw))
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
		var base [10]float64
		if review != nil {
			for d := range base {
				k := byte(d)
				base[d] = raw[i][k] + half[i][k] + full[i][k]
			}
		}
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
			if review != nil {
				review[i].measure(option, base, d)
			}
			options = append(options, option)
		}
		rows[i] = map[string]any{"options": options}
		if extra != nil {
			row := rows[i].(map[string]any)
			row["upper-contrast"] = extra[i].upperContrast
			for d, v := range extra[i].aux {
				row[fmt.Sprintf("aux-gap-%d", d)] = v
			}
		}
		if review != nil {
			row := rows[i].(map[string]any)
			row["grid-votes"] = int64(0)
			row["rotation-votes"] = int64(0)
			row["rotation-gap"] = 0.0
		}
	}
	if b.Find("in:left") != nil || b.Find("in:right") != nil {
		if err := reconstruction(ctx, b, labels, rows); err != nil {
			return err
		}
	}
	return b.Set(ctx, "samples", rows)
}

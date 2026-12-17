package vision

import (
	"fmt"
	"github.com/toulminhq/tangocr/go/pkg/codeblock"
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
	"math"
	"sort"
)

type observation = map[string]any

// PairRanks records the two leading labels and the separation from third place.
func PairRanks(ctx toulmin.Context, b toulmin.Backing) error {
	rows, e := toulmin.Arg[[]any](ctx, b, "samples")
	if e != nil {
		return e
	}
	for _, r := range rows {
		s, ok := r.(observation)
		if !ok {
			return fmt.Errorf("missing observation")
		}
		opts, _ := s["options"].([]any)
		if len(opts) != 10 {
			return fmt.Errorf("expected ten hypotheses")
		}
		var score [10]float64
		var seen [10]bool
		joint, best := -1, math.Inf(-1)
		digits := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
		for _, v := range opts {
			o, _ := v.(observation)
			d, ok := o["digit"].(int64)
			if !ok || d < 0 || d > 9 || seen[d] {
				return fmt.Errorf("invalid candidate")
			}
			seen[d] = true
			for _, k := range []string{"raw", "half", "full", "joint-gap"} {
				val, ok := o[k].(float64)
				if !ok || math.IsNaN(val) || math.IsInf(val, 0) {
					return fmt.Errorf("invalid %s", k)
				}
				if k != "joint-gap" {
					score[d] += val / 3
				} else if val > best {
					joint, best = int(d), val
				}
			}
		}
		sort.SliceStable(digits, func(i, j int) bool { return score[digits[i]] > score[digits[j]] })
		x, y, z := digits[0], digits[1], digits[2]
		q, ok := s["prediction"].(int)
		if !ok {
			q = -1
		}
		other := x
		if q == x {
			other = y
		}
		delete(s, "selected")
		s["other"] = int64(other)
		s["pair"] = int64(min(x, y)*10 + max(x, y))
		s["gap"] = score[x] - score[y]
		s["sep"] = score[y] - score[z]
		s["valid"] = int64(0)
		if q == x || q == y {
			s["valid"] = int64(1)
		}
		s["disagree"] = int64(0)
		if joint != q {
			s["disagree"] = int64(1)
		}
	}
	return nil
}

// SelectPair marks a TANGO-selected sample for batched measurement.
func SelectPair(ctx toulmin.Context, b toulmin.Backing) error {
	s, e := toulmin.Arg[observation](ctx, b, "sample")
	if e != nil {
		return e
	}
	s["selected"] = true
	return nil
}

// PairEvidence computes measurements only for a valid pair of hypotheses.
func PairEvidence(ctx toulmin.Context, b toulmin.Backing) error {
	rows, e := toulmin.Arg[[]any](ctx, b, "samples")
	if e != nil {
		return e
	}
	ref, e := toulmin.Arg[[]byte](ctx, b, "reference")
	if e != nil {
		return e
	}
	labels, e := toulmin.Arg[[]byte](ctx, b, "labels")
	if e != nil {
		return e
	}
	pixels, e := toulmin.Arg[[]byte](ctx, b, "pixels")
	if e != nil {
		return e
	}
	var coeff []byte
	useFit := b.Find("in:coefficients") != nil
	if useFit {
		coeff, e = toulmin.Arg[[]byte](ctx, b, "coefficients")
		if e != nil {
			return e
		}
	}
	if len(ref) != len(labels)*784 || len(labels) == 0 || len(pixels) != 784*len(rows) {
		return fmt.Errorf("inconsistent pair inputs")
	}
	chosen := []any{}
	var imgs []codeblock.Image
	var indices []int
	for i, r := range rows {
		s, ok := r.(observation)
		if !ok {
			return fmt.Errorf("missing row")
		}
		if s["selected"] == true && s["valid"] == int64(1) {
			a, hasA := s["prediction"].(int)
			b, hasB := s["other"].(int64)
			if !hasA || !hasB || a < 0 || a > 9 || b < 0 || b > 9 || int64(a) == b || s["pair"] != min(int64(a), b)*10+max(int64(a), b) {
				return fmt.Errorf("invalid pair at row %d", i)
			}
			chosen = append(chosen, s)
			indices = append(indices, i)
			imgs = append(imgs, codeblock.Image(pixels[i*784:]))
		}
	}
	withViews := b.Find("out:views") != nil
	if useFit && withViews {
		return fmt.Errorf("pair views require unweighted descriptors")
	}
	if len(chosen) > 0 {
		if useFit {
			if e := compareDescriptors(ref, labels, coeff, pixels, indices, chosen); e != nil {
				return e
			}
			compareRegions(ref, labels, imgs, chosen)
		} else if err := questionEvidence(ref, labels, pixels, indices, imgs, chosen, withViews); err != nil {
			return err
		}
	}
	if withViews {
		views := make([]any, 0, 2*len(chosen))
		for _, s := range chosen {
			views = append(views, s.(observation)["views"].([]any)...)
		}
		if e := b.Set(ctx, "views", views); e != nil {
			return e
		}
	}
	return b.Set(ctx, "selected", chosen)
}

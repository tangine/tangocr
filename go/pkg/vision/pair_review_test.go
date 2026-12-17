package vision

import (
	"github.com/toulminhq/toulmin/go/pkg/toulmin"
	"testing"
)

func TestPairRanks(t *testing.T) {
	var options []any
	for d := range 10 {
		v := float64(d)
		options = append(options, observation{"digit": int64(d), "raw": v, "half": v, "full": v, "joint-gap": -v})
	}
	sample := observation{"options": options, "prediction": 8, "selected": true}
	b := toulmin.Backing{toulmin.InSpec{Name: "samples", Value: []any{sample}}}
	rank := func() {
		t.Helper()
		if err := PairRanks(toulmin.NewContext(), b); err != nil {
			t.Fatal(err)
		}
	}
	rank()
	if sample["other"] != int64(9) || sample["pair"] != int64(89) || sample["valid"] != int64(1) || sample["disagree"] != int64(1) || sample["gap"] != 1. || sample["sep"] != 1. || sample["selected"] != nil {
		t.Fatal(sample)
	}
	sample["prediction"] = 9
	rank()
	if sample["other"] != int64(8) {
		t.Fatal(sample)
	}
	sample["prediction"] = 0
	rank()
	if sample["valid"] != int64(0) || sample["disagree"] != int64(0) {
		t.Fatal(sample)
	}
	for _, option := range options {
		option.(observation)["joint-gap"] = -1e120
	}
	rank()
	if sample["disagree"] != int64(0) {
		t.Fatal("negative scores")
	}
	sample["selected"] = true
	options[1] = options[0]
	if PairRanks(toulmin.NewContext(), b) == nil {
		t.Fatal("duplicate label")
	}
	if sample["selected"] != true {
		t.Fatal("invalid measurement changed selection")
	}
}
func TestPairShape(t *testing.T) {
	var x inkPlane
	for i := 6; i <= 20; i++ {
		x[i*28+6] = 1
		x[i*28+20] = 1
		x[6*28+i] = 1
		x[20*28+i] = 1
	}
	a := holeStats(&x, .5)
	if a[0] != 1 || a[1] != 38.*38/9 || a[3] < .78 || a[3] > .79 {
		t.Fatal(a)
	}
	x[6*28+10] = 0
	if holeStats(&x, .5)[0] != 0 {
		t.Fatal("open stroke formed a loop")
	}
	var line inkPlane
	for j := 4; j <= 23; j++ {
		line[j*28+14] = 1
	}
	dx, dy := endpoint(&line, .5)
	if dx != 0 || dy != 1 {
		t.Fatal(dx, dy)
	}
}
func TestPairInvalidFit(t *testing.T) {
	if compareDescriptors(nil, nil, []byte("PAIR4198"), nil, nil, nil) == nil {
		t.Fatal("incomplete fit accepted")
	}
}

func TestQuestionEvidence(t *testing.T) {
	labels := make([]byte, 120)
	ref := make([]byte, len(labels)*784)
	for i := range labels {
		labels[i] = byte(i % 10)
		for y := 4; y < 24; y++ {
			ref[i*784+28*y+7+int(labels[i])] = 255
		}
	}
	for _, views := range []bool{true, false} {
		var opts []any
		for d := range 10 {
			v := float64(d)
			opts = append(opts, observation{"digit": int64(d), "raw": v, "half": v, "full": v, "aux-gap": -v, "joint-gap": v})
		}
		s := observation{"prediction": 8, "options": opts}
		ctx := toulmin.NewContext()
		b := toulmin.Backing{
			toulmin.InSpec{Name: "samples", Value: []any{s}},
			toulmin.InSpec{Name: "reference", Value: ref},
			toulmin.InSpec{Name: "pixels", Value: ref[:784]},
			toulmin.InSpec{Name: "labels", Value: labels},
			toulmin.OutSpec{Name: "selected", Path: []string{"chosen"}},
		}
		if views {
			b = append(b, toulmin.OutSpec{Name: "views", Path: []string{"flat"}})
		}
		if err := PairRanks(ctx, b); err != nil {
			t.Fatal(err)
		}
		mark := func(v any) {
			t.Helper()
			if err := SelectPair(ctx, toulmin.Backing{toulmin.InSpec{Name: "sample", Value: v}}); err != nil {
				t.Fatal(err)
			}
		}
		mark(s)
		if err := PairEvidence(ctx, b); err != nil {
			t.Fatal(err)
		}
		chosen, _ := ctx.Get("chosen")
		if len(chosen.([]any)) != 1 || s["direction"] != int64(98) || s["kernel"] != -1. || s["end-x"] == nil || s["skeleton"] == nil {
			t.Fatal("missing pair evidence")
		}
		flat, ok := ctx.Get("flat")
		if ok != views {
			t.Fatal("wrong view mode")
		}
		if !views {
			continue
		}
		vv := flat.([]any)
		if len(vv) != 2 {
			t.Fatal(len(vv))
		}
		a, c := vv[0].(observation), vv[1].(observation)
		if a["mean"] != -1. || c["mean"] != 1. || a["joint-diff"] != -1. || c["bone-diff"] != s["skeleton"] || a["whole"] != -c["whole"].(float64) {
			t.Fatal("wrong direction")
		}
		mark(a["shape"])
		mark(a["supports"])
		mark(c["claim"])
		for _, m := range []any{c["other-shape"], s["against"], s["claim"]} {
			if m.(observation)["selected"] != true {
				t.Fatal("lost shared marker")
			}
		}
		if len(s["supports"].(observation)) != 0 {
			t.Fatal("leaked support")
		}
	}
}

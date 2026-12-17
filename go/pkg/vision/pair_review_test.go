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
	options[1] = options[0]
	if PairRanks(toulmin.NewContext(), b) == nil {
		t.Fatal("duplicate label")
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

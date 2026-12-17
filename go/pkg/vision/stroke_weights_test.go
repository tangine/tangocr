package vision

import (
	"math"
	"testing"
)

func TestStrokeWeights(t *testing.T) {
	var q [300]float32
	refs := make([][300]float32, 4)
	refs[1][299] = 1
	refs[2][299] = 2
	refs[3][299] = -1
	a := strokeWeights(refs, []byte{1, 2, 3, 4}, &q, 2, 2)
	if len(a) != 2 || math.Abs(a[1]-1/(1+math.Exp(-1))) > 1e-9 || a[2] == 0 {
		t.Fatal(a)
	}
	b := strokeWeights(refs, []byte{1, 1, 2, 3}, &q, 2, 100)
	if b[1] != 1 {
		t.Fatal(b)
	}
}

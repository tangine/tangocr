package vision

import (
	"math"
	"testing"
)

func TestRidgeSupportDuplicates(t *testing.T) {
	var a, b [300]float32
	a[0], b[1] = 1, 1
	ref := [][300]float32{a, a, b}
	scores := ridgeWeights(ref, []byte{1, 1, 2}, &a, 3, 6)
	// Two identical neighbors share the total contribution 2/(2+lambda)
	// up to the small cross term for the orthogonal third sample.
	if math.Abs(scores[1]-2/2.04) > 1e-5 || !(scores[2] > 0 && scores[2] < .001) {
		t.Fatal(scores)
	}
	if s := ridgeWeights(ref, []byte{2, 2, 2}, &a, 3, 6); s[2] != 1 {
		t.Fatal(s)
	}
}

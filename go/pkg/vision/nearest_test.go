package vision

import "testing"

func TestNearest(t *testing.T) {
	var x [256]float32
	ref := make([][256]float32, 5)
	for i, v := range []float32{5, 2, 1, -2, 3} {
		ref[i][255] = v
	}
	votes := nearest(ref, []byte{0, 1, 2, 3, 4}, &x, 2)
	if len(votes) != 2 || votes["n1"] != 1 || votes["n2"] != 1 {
		t.Fatal(votes)
	}
}

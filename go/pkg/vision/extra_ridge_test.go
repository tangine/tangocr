package vision

import (
	"crypto/sha256"
	"encoding/binary"
	"math"
	"testing"
)

func TestGapsAgainstBestOtherDigit(t *testing.T) {
	x := [10]float64{-.5, -.25, -1, -1, -1, -1, -1, -1, -1, -1}
	if g := gaps(x); g[0] != -.25 || g[1] != .25 || g[2] != -.75 {
		t.Fatal(g)
	}
	x[0] = x[1]
	if g := gaps(x); g[0] != 0 || g[1] != 0 {
		t.Fatal(g)
	}
}

func TestExtraFitIdentity(t *testing.T) {
	ref := make([]byte, 784)
	labels := []byte{1}
	data := make([]byte, 32+layeredSize*8+80)
	for i := range layeredSize {
		binary.LittleEndian.PutUint32(data[32+(layeredSize+i)*4:], math.Float32bits(1))
	}
	h := sha256.New()
	h.Write(ref)
	h.Write(labels)
	h.Write(data[32:])
	copy(data, h.Sum(nil))
	if _, err := readExtra(ref, labels, data); err != nil {
		t.Fatal(err)
	}
	for _, b := range [][]byte{ref, labels, data[32:]} {
		b[0] ^= 1
		if _, err := readExtra(ref, labels, data); err == nil {
			t.Fatal("accepted modified data")
		}
		b[0] ^= 1
	}
}

func TestExtraKernelScores(t *testing.T) {
	m := extraFit{aux: make([][10]float32, 1), joint: make([][10]float32, 1)}
	m.aux[0][1] = 1
	m.joint[0][2] = 1
	q := extraVector{}
	q.aux[0] = 1
	q.aux[spatialSize] = 1
	g := m.measure(&q, []extraVector{q})
	if g.aux[1] != 1 || math.Abs(g.joint[2]-math.Exp(-2.99)) > 1e-10 {
		t.Fatal(g)
	}
}

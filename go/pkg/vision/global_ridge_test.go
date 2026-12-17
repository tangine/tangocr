package vision

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"math"
	"testing"
)

func TestGlobalRidgeUsesEveryReference(t *testing.T) {
	m := globalModel{hist: make([][300]float32, 2), weights: make([][10]float32, 2)}
	m.hist[0][0], m.hist[1][1] = 1, 1
	m.weights[0][3], m.weights[1][3], m.weights[1][9] = 1, -2, 4
	result := m.scores(&m.hist[0])
	if math.Abs(result[3]-(1-2*math.Exp(-6))) > 1e-12 || math.Abs(result[9]-4*math.Exp(-6)) > 1e-12 {
		t.Fatal(result)
	}
}

func TestGlobalRidgeChecksTrainingIdentity(t *testing.T) {
	labels := []byte{3, 9}
	ref := make([]byte, 2*784)
	var weights bytes.Buffer
	if err := binary.Write(&weights, binary.LittleEndian, make([][10]float32, 2)); err != nil {
		t.Fatal(err)
	}
	dig := sha256.New()
	dig.Write(make([]byte, 2*300*4))
	dig.Write(labels)
	dig.Write(weights.Bytes())
	data := append(dig.Sum(nil), weights.Bytes()...)
	if _, err := loadGlobal(ref, labels, 0, data); err != nil {
		t.Fatal(err)
	}
	if _, err := loadGlobal(ref, []byte{9, 3}, 0, data); err == nil {
		t.Fatal("accepted reordered labels")
	}
	if _, err := loadGlobal(ref, labels, 0, data[:40]); err == nil {
		t.Fatal("accepted partial coefficients")
	}
	data[33] ^= 1
	if _, err := loadGlobal(ref, labels, 0, data); err == nil {
		t.Fatal("accepted changed coefficients")
	}
}

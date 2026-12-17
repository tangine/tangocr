package codeblock

import "testing"

func TestTopology(t *testing.T) {
	var x Spatial
	x[0][3*7+3] = 16
	f := Topology(&x)
	if f[192] != 0 || f[256] != 0 || f[331] != 1 || f[332] != 1 || f[333] != 1 || f[334] != 1 {
		t.Fatal("center must belong to all four quadrants")
	}
	if f[320] != 0 || f[321] != 0 || f[325] != 0 || f[330] != 0 {
		t.Fatal("empty channels should produce finite zero ratios")
	}
	if len(Extract(nil)) != 0 {
		t.Fatal("empty batch")
	}
}

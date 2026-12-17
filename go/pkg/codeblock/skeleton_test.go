package codeblock

import (
	"math"
	"testing"
)

func TestCrossingAndCorner(t *testing.T) {
	var img Image
	for i := 5; i <= 21; i++ {
		img[28*i+13] = 255
		img[28*13+i] = 255
	}
	g := traceSkeleton(skeleton(&img))
	if len(g.edges) != 4 || len(g.arms[13*28+13]) != 4 {
		t.Fatalf("crossing: %v", g.arms)
	}
	_, paths := g.strokes(new([784]localField))
	if len(paths) != 2 {
		t.Fatal(paths)
	}
	for _, path := range paths {
		a, b := path[0], path[len(path)-1]
		if len(path) != 17 || (a/28 != b/28 && a%28 != b%28) {
			t.Fatal(path)
		}
	}
	var corner Image
	for i := 5; i <= 21; i++ {
		corner[28*i+5] = 255
		corner[28*21+i] = 255
	}
	g = traceSkeleton(skeleton(&corner))
	if len(g.edges) != 1 {
		t.Fatal(g.edges)
	}
	var v [359]float32
	strokeVector(v[:], g.edges[0], new([784]localField))
	if v[50] <= 0 || v[51] != 16 {
		t.Fatal(v[:53])
	}
}

func TestLinkedDoesNotAlterSpatial(t *testing.T) {
	images := make([]Image, 3)
	for i := 5; i <= 21; i++ {
		for _, j := range []int{5, 21} {
			images[1][28*i+j] = 255
			images[1][28*j+i] = 255
		}
	}
	for i := range images[2] {
		images[2][i] = byte(i * 113)
	}
	out := make([][857]float32, len(images))
	maps := SpatialMaps(images, out)
	plain := SpatialMaps(images)
	for i, h := range maps {
		if h != plain[i] {
			t.Fatal("changed spatial values", i)
		}
		for _, x := range out[i] {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				t.Fatal(i, x)
			}
		}
	}
	if out[0] != [857]float32{} || out[1][1] != 1 || out[1][139] != 64 {
		t.Fatal(out[1][1], out[1][139])
	}
}

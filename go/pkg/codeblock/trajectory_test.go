package codeblock

import (
	"math"
	"reflect"
	"testing"
)

func TestTrajectoryPreservesBothDirections(t *testing.T) {
	var fields [784]localField
	path := []int{57, 58, 59, 60, 61, 62, 63}
	paths := [][]int{path}
	h := inferTrajectories(paths, &fields)
	if h.tried != 2 || h.kept != 2 || h.best[0].strokes[0].start != 57 || h.best[1].strokes[0].start != 63 {
		t.Fatal(h)
	}
	for _, p := range path[4:] {
		fields[p][33] = 1
	}
	h = inferTrajectories(paths, &fields)
	if h.best[0].strokes[0].start != 63 || h.best[0].strokes[0].inX != -1 {
		t.Fatal(h)
	}
	if path[0] != 57 {
		t.Fatal("modified source path")
	}
}

func TestTrajectoryPenLiftsAndOrder(t *testing.T) {
	var fields [784]localField
	h := inferTrajectories([][]int{{42, 43, 44, 45}, {30, 31, 32, 33}}, &fields)
	best := h.best[0]
	if h.tried != 8 || h.kept != 4 || best.strokes[0].id != 2 || best.strokes[1].id != 1 || best.travel != 9 {
		t.Fatal(h)
	}
	for i := 1; i < h.kept; i++ {
		if h.best[i-1].cost() > h.best[i].cost() {
			t.Fatal("unsorted candidates")
		}
	}
}

func TestTrajectoryLoopAndSearchLimit(t *testing.T) {
	var fields [784]localField
	loop := []int{29, 30, 58, 57, 29}
	h := inferTrajectories([][]int{loop}, &fields)
	if h.tried != 4 || h.best[0].cost() != h.best[1].cost() || h.best[0].strokes[0].turn*h.best[1].strokes[0].turn >= 0 {
		t.Fatal(h)
	}
	cols := trajectoryColumns{}
	cols.write(0, 1, [][]int{{1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}}, &fields)
	if cols["omitted"][0] != 1 || cols["tried"][0] != 384 {
		t.Fatal("expected all 24 orders and 16 direction sets")
	}
}

func TestTrajectoryFeaturesAreOptional(t *testing.T) {
	images := make([]Image, 3)
	for i := 4; i <= 23; i++ {
		images[1][28*i+13] = 255
		images[2][28*i+13] = 255
		images[2][28*13+i] = 255
	}
	cols := trajectoryColumns{}
	before := Extract(images)
	after := Extract(images, cols)
	if !reflect.DeepEqual(before, after) {
		t.Fatal("changed original features")
	}
	if len(cols) != 205 || cols["kept"][0] != 0 || cols["kept"][1] != 2 || cols["strokes"][2] != 2 {
		t.Fatal(len(cols), cols["kept"], cols["strokes"])
	}
	for name, col := range cols {
		if len(col) != len(images) {
			t.Fatal(name)
		}
		for _, v := range col {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatal(name, v)
			}
		}
	}
}

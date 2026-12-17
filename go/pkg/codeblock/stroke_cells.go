package codeblock

import "math"

type cellWeight struct {
	start  int
	weight float32
}

var strokeCells = cellWeights(5, 12)
var coarseCells = cellWeights(4, 8)
var fineCells = cellWeights(7, 12)

// Cell centers on the 28×28 grid are at 3.5, 8.5, 13.5, 18.5, 23.5.
func cellWeights(side, bins int) (cells [784][]cellWeight) {
	step := 25.0 / float64(side)
	center := float64(side-1) / 2
	for i := range cells {
		for c := 0; c < side*side; c++ {
			dx := math.Abs(float64(i%28) - 13.5 - step*(float64(c%side)-center))
			dy := math.Abs(float64(i/28) - 13.5 - step*(float64(c/side)-center))
			if dx < step && dy < step {
				cells[i] = append(cells[i], cellWeight{bins * c, float32((1 - dx/step) * (1 - dy/step))})
			}
		}
	}
	return
}

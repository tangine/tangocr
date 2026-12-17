package codeblock

import "math"

type cellWeight struct {
	start  int
	weight float32
}

var strokeCells = cellWeights()

// Cell centers on the 28×28 grid are at 3.5, 8.5, 13.5, 18.5, 23.5.
func cellWeights() (cells [784][]cellWeight) {
	for i := range cells {
		for c := 0; c < 25; c++ {
			dx := math.Abs(float64(i%28) - 3.5 - 5*float64(c%5))
			dy := math.Abs(float64(i/28) - 3.5 - 5*float64(c/5))
			if dx < 5 && dy < 5 {
				cells[i] = append(cells[i], cellWeight{12 * c, float32((1 - dx/5) * (1 - dy/5))})
			}
		}
	}
	return
}

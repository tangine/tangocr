package codeblock

// Image is one 28×28 MNIST image in row-major order, white strokes on black.
type Image [784]byte

// Each feature map uses [channel][row*width+column].
type Edges [8][784]float32
type Curvature [32][784]float32
type Pooled [32][196]float32
type Cross [16][196]float32
type Maps [64][196]float32
type Spatial [64][49]float32
type Features [587]float32

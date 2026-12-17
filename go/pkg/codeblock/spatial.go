package codeblock

import "math"

// SpatialMaps returns the 64×7×7 s28 maps before topology summarization.
// Optionally supply one destination with a linked skeleton descriptor per image.
func SpatialMaps(images []Image, graph ...[][857]float32) []Spatial {
	if len(graph) == 0 {
		return spatialStages(images, nil, nil)
	}
	if len(graph) != 1 || len(graph[0]) != len(images) {
		panic("SpatialMaps: expected one skeleton vector per image")
	}
	return spatialStages(images, graph[0], nil)
}

func spatialStages(images []Image, linked [][857]float32, trajectory trajectoryColumns) []Spatial {
	edges := Edge8(images)
	n := len(images)
	var fields [][784]localField
	if linked != nil || trajectory != nil {
		fields = make([][784]localField, n)
	}
	curves := make([]*Curvature, n)
	pooled := make([]Pooled, n)
	planes := make([][]float32, n)
	for b := range edges {
		curves[b] = Curvature32(&edges[b])
		if linked != nil || trajectory != nil {
			radii := inkRadius(&images[b])
			for i := range 784 {
				f := &fields[b][i]
				for j := range 4 {
					f[j] = float32(math.Abs(float64(edges[b][2*j][i]-edges[b][2*j+1][i]))) / 255
				}
				for j, c := range []int{14, 15, 16, 17, 31} {
					f[4+j] = curves[b][c][i] / 255
				}
				f[33] = radii[i] / 3
			}
		}
	}
	for c := range mean2 {
		for b := range curves {
			planes[b] = curves[b][c][:]
		}
		activate(planes, mean2[c], std2[c])
		for b := range curves {
			pool(pooled[b][c][:], planes[b], 14)
		}
	}
	maps := make([]*Maps, n)
	for b := range pooled {
		maps[b] = Gabor(&pooled[b], CrossChannel(&pooled[b]))
	}
	normalizeMaps(maps, mean3, std3)
	for b := range maps {
		if linked != nil || trajectory != nil {
			m := maps[b]
			for j := range 8 {
				for i := range 196 {
					v := (m[j][i] + m[j+8][i] + m[j+16][i] + m[j+24][i]) / 4
					spread(&fields[b], i, 9+j, v)
				}
			}
		}
		maps[b] = Morphology(maps[b])
	}
	normalizeMaps(maps, mean4, std4)
	result := make([]Spatial, n)
	for b := range maps {
		if linked != nil || trajectory != nil {
			for j := range 16 {
				for i, v := range maps[b][48+j] {
					spread(&fields[b], i, 17+j, v)
				}
			}
			g := traceSkeleton(skeleton(&images[b]))
			cost, paths := g.strokes(&fields[b])
			if trajectory != nil {
				trajectory.write(b, n, paths, &fields[b])
			}
			if linked != nil {
				linked[b] = linkedFeatures(g, cost, paths, &fields[b])
			}
		}
		for c := range maps[b] {
			pool(result[b][c][:], maps[b][c][:], 7)
		}
	}
	return result
}

// Align each 14x14 feature cell to its original 2x2 pixel footprint.
func spread(f *[784]localField, i, c int, v float32) {
	k := i/14*56 + i%14*2
	z := float32(math.Log1p(float64(v)))
	f[k][c], f[k+1][c], f[k+28][c], f[k+29][c] = z, z, z, z
}

// MeasureSpatial shares the edge and skeleton pass across all three descriptors.
func MeasureSpatial(images []Image, linked [][857]float32, trajectory map[string][]float64) []Spatial {
	if len(images) != len(linked) {
		panic("expected one skeleton per image")
	}
	return spatialStages(images, linked, trajectory)
}

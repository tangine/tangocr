package codeblock

// SpatialMaps returns the 64×7×7 s28 maps before topology summarization.
func SpatialMaps(images []Image) []Spatial {
	edges := Edge8(images)
	n := len(images)
	curves := make([]*Curvature, n)
	pooled := make([]Pooled, n)
	planes := make([][]float32, n)
	for b := range edges {
		curves[b] = Curvature32(&edges[b])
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
		maps[b] = Morphology(maps[b])
	}
	normalizeMaps(maps, mean4, std4)
	result := make([]Spatial, n)
	for b := range maps {
		for c := range maps[b] {
			pool(result[b][c][:], maps[b][c][:], 7)
		}
	}
	return result
}

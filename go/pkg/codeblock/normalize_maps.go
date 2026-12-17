package codeblock

func normalizeMaps(maps []*Maps, mean, std [64]float32) {
	planes := make([][]float32, len(maps))
	for c := range mean {
		for b := range maps {
			planes[b] = maps[b][c][:]
		}
		activate(planes, mean[c], std[c])
	}
}

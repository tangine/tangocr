package codeblock

// Extract returns one unclassified 587-component vector per input image.
// For original s28 scaling pass consecutive batches of 200 in dataset order.
// The optional output map receives per-image trajectory hypotheses.
// It may be omitted for the original 587 features without skeleton work.
func Extract(images []Image, trajectory ...map[string][]float64) []Features {
	if len(trajectory) > 1 {
		panic("Extract: expected at most one trajectory output")
	}
	var cols trajectoryColumns
	if len(trajectory) > 0 {
		cols = trajectory[0]
	}
	maps := spatialStages(images, nil, cols)
	out := make([]Features, len(images))
	for b := range maps {
		out[b] = Topology(&maps[b])
	}
	return out
}

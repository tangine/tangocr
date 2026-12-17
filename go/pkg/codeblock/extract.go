package codeblock

// Extract returns one unclassified 587-component vector per input image.
// For original s28 scaling pass consecutive batches of 200 in dataset order.
func Extract(images []Image) []Features {
	maps := SpatialMaps(images)
	out := make([]Features, len(images))
	for b := range maps {
		out[b] = Topology(&maps[b])
	}
	return out
}

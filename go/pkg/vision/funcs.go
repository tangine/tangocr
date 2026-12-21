package vision

import "github.com/toulminhq/toulmin/go/pkg/toulmin"

var Funcs = toulmin.Registry{
	"MeasureGlyph": {Fn: MeasureGlyph, Usage: `
in:
  pixels: any
out:
  metrics: any
`},
	"NormalizeGlyph": {Fn: NormalizeGlyph, Usage: `
in:
  pixels: any
  adjustments: any
out:
  normalized: any
`},
	"PairEvidence": {Fn: PairEvidence, Usage: `
in:
  samples: any
  reference: any
  labels: any
  pixels: any
  coefficients: any
out:
  selected: any
  views: any
`},
	"SelectPair": {Fn: SelectPair, Usage: `
in:
  sample: any
`},
	"PairRanks": {Fn: PairRanks, Usage: `
in:
  samples: any
`},
	"GlobalRidgeSupport": {Fn: GlobalRidgeSupport, Usage: `
in:
  reference: any
  labels: any
  pixels: any
  deskew: int64
  coefficients: any
out:
  support: any
`},
	"MeasureDistortion": {Fn: MeasureDistortion, Usage: `
in:
  pixels: any
out:
  distortion: any
`},
	"RidgeSupport": {Fn: RidgeSupport, Usage: `
in:
  reference: any
  labels: any
  pixels: any
  count: int64
  deskew: int64
  decay: int64
out:
  support: any
`},
	"StrokeSupport": {Fn: StrokeSupport, Usage: `
in:
  reference: any
  labels: any
  pixels: any
  count: int64
  deskew: int64
  decay: int64
out:
  support: any
`},
	"JoinViews": {Fn: JoinViews, Usage: `
in:
  raw: any
  half: any
  full: any
  extra: any
  review: any
  left: int64
  right: int64
  reference: any
  pixels: any
  labels: any
out:
  samples: any
`},
	"Alternatives": {Fn: Alternatives, Usage: `
in:
  options: any
out:
  candidates: any
  rivals: any
`},
	"Extract": {Fn: Extract, Usage: `
in:
  pixels: any
out:
  features: any
  trajectory: any
`},
	"MeasureShape": {Fn: MeasureShape, Usage: `
in:
  pixels: any
out:
  samples: any
`},
	"MeasureStrokes": {Fn: MeasureStrokes, Usage: `
in:
  pixels: any
out:
  samples: any
`},
	"Rises": {Fn: Rises, Usage: `
in:
  value: any
  minus: any
  low: any
  high: any
`},
	"Falls": {Fn: Falls, Usage: `
in:
  value: any
  minus: any
  low: any
  high: any
`},
	"Neighbors": {Fn: Neighbors, Usage: `
in:
  reference: any
  labels: any
  features: any
  count: int64
out:
  samples: any
`},
}

package vision

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"github.com/toulminhq/tangocr/go/pkg/codeblock"
	"maps"
	"math"
	"slices"
	"strings"
)

type descriptor [4198]float32
type pairModel struct {
	weights      descriptor
	sharp, broad []float32
}
type neighborList [15]float64

func (v *neighborList) add(d float64) {
	if d >= v[14] {
		return
	}
	i := 14
	for i > 0 && v[i-1] > d {
		v[i] = v[i-1]
		i--
	}
	v[i] = d
}

func (v neighborList) avg(n int) float64 {
	a := 0.
	for _, d := range v[:n] {
		a += d
	}
	return a / float64(n)
}

func unit(a []float32) {
	s := float32(1 / max(1e-12, math.Sqrt(innerProduct(a, a))))
	for i := range a {
		a[i] *= s
	}
}

func compareDescriptors(ref, labels, coeff, pixels []byte, indices []int, rows []any) error {
	nref := len(labels)
	if len(coeff) < 44 || string(coeff[:8]) != "PAIR4198" || int(binary.LittleEndian.Uint32(coeff[8:12])) != nref {
		return fmt.Errorf("unknown pair fit")
	}
	payload := coeff[:len(coeff)-sha256.Size]
	h := sha256.New()
	h.Write(ref)
	h.Write(labels)
	h.Write(payload)
	if !bytes.Equal(coeff[len(payload):], h.Sum(nil)) {
		return fmt.Errorf("pair coefficients do not match training data")
	}
	rd := bytes.NewReader(payload[12:])
	read := func(v any) error { return binary.Read(rd, binary.LittleEndian, v) }
	var mean, sd descriptor
	if read(&mean) != nil || read(&sd) != nil {
		return fmt.Errorf("short pair fit")
	}
	var groups [10][]int
	for i, d := range labels {
		if d > 9 {
			return fmt.Errorf("invalid label")
		}
		groups[d] = append(groups[d], i)
	}
	models := map[int64]*pairModel{}
	for a := range 10 {
		if len(groups[a]) < 15 {
			return fmt.Errorf("insufficient references")
		}
		for b := a + 1; b < 10; b++ {
			n := len(groups[a]) + len(groups[b])
			m := &pairModel{sharp: make([]float32, n), broad: make([]float32, n)}
			if read(&m.weights) != nil || read(m.sharp) != nil || read(m.broad) != nil {
				return fmt.Errorf("short pair coefficients")
			}
			models[int64(10*a+b)] = m
		}
	}
	if rd.Len() != 0 {
		return fmt.Errorf("unexpected trailing pair weights")
	}
	x, names := pairDescriptors(ref, pixels, indices)
	measurePaths(x, names, groups, rows)
	reviewParallel(len(x), func(i int) {
		for j, v := range x[i] {
			x[i][j] = min(4, max(-4, (v-mean[j])/max(sd[j], .00001)))
		}
	})
	reviewParallel(len(rows), func(i int) {
		s := rows[i].(observation)
		p := s["pair"].(int64)
		m := models[p]
		sgn := 1.
		if s["other"].(int64) == p/10 {
			sgn = -1
		}
		var nearest [2][3]neighborList
		for j := range nearest {
			for k := range nearest[j] {
				for h := range nearest[j][k] {
					nearest[j][k][h] = 3
				}
			}
		}
		var query, tmp descriptor
		weight := func(dst, src *descriptor) {
			for j, w := range m.weights {
				dst[j] = src[j] * w
			}
			unit(dst[:3136])
			unit(dst[3136:3993])
			unit(dst[3993:])
		}
		weight(&query, &x[nref+i])
		idx := 0
		sharp, broad := 0., 0.
		for side, d := range []int64{p / 10, p % 10} {
			for _, j := range groups[d] {
				weight(&tmp, &x[j])
				dist := [3]float64{1 - innerProduct(query[:3136], tmp[:3136]), 1 - innerProduct(query[3136:3993], tmp[3136:3993]), 1 - innerProduct(query[3993:], tmp[3993:])}
				for k, v := range dist {
					nearest[side][k].add(v)
				}
				z := math.Exp(-.8*dist[0] - .15*dist[1] - .05*dist[2])
				sharp += float64(m.sharp[idx]) * z * z * z
				broad += float64(m.broad[idx]) * z
				idx++
			}
		}
		for k, key := range []string{"pixel", "bone", "pen"} {
			s[key] = sgn * (nearest[0][k].avg(15) - nearest[1][k].avg(15))
		}
		s["combined"] = sgn * sharp
		s["broad"] = sgn * broad
	})
	return nil
}

func measurePaths(x []descriptor, names []string, groups [10][]int, rows []any) {
	nref := len(x) - len(rows)
	var all, motion []int
	var sets [4][]int
	for i, k := range names {
		all = append(all, i)
		for _, suffix := range []string{"inX", "inY", "outX", "outY", "taperPx", "signedArea"} {
			if strings.HasSuffix(k, suffix) {
				motion = append(motion, i)
			}
		}
		if strings.HasPrefix(k, "h1.s") && !strings.HasSuffix(k, "id") {
			for h := range sets {
				sets[h] = append(sets[h], slices.Index(names, fmt.Sprintf("h%d.%s", h+1, k[3:])))
			}
		}
	}
	for mode, blocks := range [][][]int{{all}, {motion}, sets[:]} {
		width := len(blocks[0])
		count := len(blocks)
		sum := make([]float64, width)
		sq := make([]float64, width)
		n := 0.
		for _, g := range groups {
			for _, i := range g {
				for _, block := range blocks {
					n++
					for j, k := range block {
						a := float64(x[i][3993+k])
						sum[j] += a
						sq[j] += a * a
					}
				}
			}
		}
		for j := range sum {
			sum[j] /= n
			sq[j] = max(.05*float64(min(count, 2)), math.Sqrt(max(0, sq[j]/n-sum[j]*sum[j])))
		}
		z := make([]float32, len(x)*width*count)
		part := func(i, h int) []float32 { p := (i*count + h) * width; return z[p : p+width] }
		for h, block := range blocks {
			present := slices.Index(names, fmt.Sprintf("h%d.present", h+1))
			for i := range x {
				if count > 1 && x[i][3993+present] == 0 {
					continue
				}
				a := part(i, h)
				for j, k := range block {
					a[j] = float32(min(4, max(-4, (float64(x[i][3993+k])-sum[j])/sq[j])))
				}
				unit(a)
			}
		}
		reviewParallel(len(rows), func(i int) {
			s := rows[i].(observation)
			margin, votes, total := 0., 0., 0.
			for h := range blocks {
				q := part(nref+i, h)
				if count > 1 && innerProduct(q, q) == 0 {
					continue
				}
				var costs [2]float64
				for side, d := range []int{s["prediction"].(int), int(s["other"].(int64))} {
					var near neighborList
					for k := range near {
						near[k] = 3
					}
					for _, j := range groups[d] {
						for r := range blocks {
							v := part(j, r)
							if count > 1 && innerProduct(v, v) == 0 {
								continue
							}
							near.add(max(0, 1-innerProduct(q, v)))
						}
					}
					costs[side] = near.avg(12)
				}
				a := math.Log((costs[0] + .0001) / (costs[1] + .0001))
				margin += a
				total++
				if a > 0 {
					votes++
				}
			}
			s[[]string{"paths", "motion", "margin"}[mode]] = margin / max(1, total)
			if mode == 2 {
				s["votes"] = votes / max(1, total)
				s["omitted"] = float64(x[nref+i][3993+slices.Index(names, "omitted")])
			}
		})
	}
}

func pairDescriptors(ref, pixels []byte, indices []int) ([]descriptor, []string) {
	nref := len(ref) / 784
	// Channel quantization uses the peak over a contiguous batch of 200.
	// Keep each selected image in its original batch, even when it is the
	// only sample in that batch routed to the second argument.
	x := make([]descriptor, nref+len(indices))
	names := make([]string, 205)
	const batchSize = 200
	type batchKey struct {
		test  bool
		start int
	}
	batches := []batchKey{}
	for i := 0; i < nref; i += batchSize {
		batches = append(batches, batchKey{false, i})
	}
	destinations := map[int]int{}
	for j, i := range indices {
		destinations[i] = nref + j
		start := i / batchSize * batchSize
		if j == 0 || indices[j-1] < start {
			batches = append(batches, batchKey{true, start})
		}
	}
	reviewParallel(len(batches), func(k int) {
		key := batches[k]
		src := ref
		if key.test {
			src = pixels
		}
		start := key.start
		n := min(batchSize, len(src)/784-start)
		batch := make([]codeblock.Image, n)
		for j := range batch {
			batch[j] = codeblock.Image(src[(start+j)*784:])
		}
		graph := make([][857]float32, n)
		cols := map[string][]float64{}
		space := codeblock.MeasureSpatial(batch, graph, cols)
		keys := slices.Sorted(maps.Keys(cols))
		if k == 0 {
			copy(names, keys)
		}
		for j := range batch {
			idx := start + j
			if key.test {
				dst, ok := destinations[idx]
				if !ok {
					continue
				}
				idx = dst
			}
			v := &x[idx]
			for h := range space[j] {
				copy(v[49*h:], space[j][h][:])
			}
			copy(v[3136:], graph[j][:])
			for h, key := range keys {
				v[3993+h] = float32(cols[key][j])
			}
		}
	})
	return x, names
}

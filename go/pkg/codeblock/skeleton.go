package codeblock

import "math/bits"

// Zhang-Suen deletion masks, clockwise from north. Treat all pixels outside the image as background.
var thinMask = func() (table [2][256]bool) {
	for m := range 256 {
		b := byte(m)
		if n := bits.OnesCount8(b); n < 2 || n > 6 || bits.OnesCount8(b&^bits.RotateLeft8(b, 1)) != 1 {
			continue
		}
		n, e, s, w := m&1 != 0, m&4 != 0, m&16 != 0, m&64 != 0
		table[0][m] = !(e && s && (n || w))
		table[1][m] = !(n && w && (e || s))
	}
	return
}()

func skeleton(img *Image) (sk [784]byte) {
	var live []int
	for i, x := range img {
		if x >= 100 {
			sk[i] = 1
			live = append(live, i)
		}
	}
	for {
		count := len(live)
		for pass := range 2 {
			next := live[:0]
			var drop []int
			for _, i := range live {
				var m byte
				for k, d := range [...]int{-28, -27, 1, 29, 28, 27, -1, -29} {
					j := i + d
					if j >= 0 && j < 784 && i%28-j%28 <= 1 && j%28-i%28 <= 1 {
						m |= sk[j] << k
					}
				}
				if thinMask[pass][m] {
					drop = append(drop, i)
				} else {
					next = append(next, i)
				}
			}
			for _, i := range drop {
				sk[i] = 0
			}
			live = next
		}
		if len(live) == count {
			return
		}
	}
}

type skeletonGraph struct {
	edges [][]int
	nodes []int
	arms  map[int][]int
}

// Trace maximal chains, visiting junctions before isolated cycles.
// Each edge has two oriented arms numbered 2*i and 2*i+1.
func traceSkeleton(sk [784]byte) skeletonGraph {
	var adj [784][]int
	for i, m := range sk {
		if m == 0 {
			continue
		}
		for _, d := range []int{1, 28, 29, 27} {
			j := i + d
			if j >= 784 || sk[j] == 0 || i%28-j%28 > 1 || j%28-i%28 > 1 {
				continue
			}
			if d >= 27 && d != 28 && (sk[i+28] != 0 || sk[j-28] != 0) {
				continue
			}
			adj[i] = append(adj[i], j)
			adj[j] = append(adj[j], i)
		}
	}
	var edges [][]int
	seen := map[[2]int]bool{}
	var rep [784]int
	for i := range rep {
		rep[i] = i
	}
	for pass := range 2 {
		for x := range 28 {
			for y := range 28 {
				start := x + 28*y
				if (len(adj[start]) == 2) != (pass == 1) {
					continue
				}
				for _, v := range adj[start] {
					if seen[[2]int{start, v}] {
						continue
					}
					path := []int{start}
					a, b := start, v
					for {
						seen[[2]int{a, b}] = true
						seen[[2]int{b, a}] = true
						path = append(path, b)
						if b == start || len(adj[b]) != 2 {
							break
						}
						c := adj[b][0]
						if c == a {
							c = adj[b][1]
						}
						a, b = b, c
					}
					edges = append(edges, path)
					if len(path) <= 3 && len(adj[start]) > 2 && len(adj[b]) > 2 {
						r := rep[b]
						for i := range rep {
							if rep[i] == r {
								rep[i] = rep[start]
							}
						}
					}
				}
			}
		}
	}
	g := skeletonGraph{arms: make(map[int][]int)}
	for _, path := range edges {
		last := len(path) - 1
		l, r := rep[path[0]], rep[path[last]]
		if l == r && last <= 2 {
			continue
		}
		path[0], path[last] = l, r
		for side, u := range []int{l, r} {
			if len(g.arms[u]) == 0 {
				g.nodes = append(g.nodes, u)
			}
			g.arms[u] = append(g.arms[u], 2*len(g.edges)+side)
		}
		g.edges = append(g.edges, path)
	}
	return g
}

package vision

import "math"

type inkPlane [784]float64
type warpParams [51]float64 // two 5×5 displacement grids and one thickness adjustment

// Bicubic interpolation with aligned corners and replicated boundary points.
var warpBasis = func() (w [784][16]struct {
	index  int
	weight float64
}) {
	kernel := func(x float64) float64 {
		x = math.Abs(x)
		if x <= 1 {
			return (1.25*x-2.25)*x*x + 1
		}
		return ((-.75*x+3.75)*x-6)*x + 3
	}
	for i := range w {
		x, y := float64(i%28)*4/27, float64(i/28)*4/27
		for j := range 16 {
			a, b := int(x)+j%4-1, int(y)+j/4-1
			w[i][j].index = min(4, max(0, a)) + 5*min(4, max(0, b))
			w[i][j].weight = kernel(x-float64(a)) * kernel(y-float64(b))
		}
	}
	return
}()

func (p *inkPlane) at(x, y int) float64 {
	if uint(x) >= 28 || uint(y) >= 28 {
		return 0
	}
	return p[y*28+x]
}

// Bilinear intensity and both spatial derivatives with zero padding.
func (p *inkPlane) sample(x, y float64) (float64, float64, float64) {
	a, b := int(math.Floor(x)), int(math.Floor(y))
	u, v := x-float64(a), y-float64(b)
	l, r, s, t := p.at(a, b), p.at(a+1, b), p.at(a, b+1), p.at(a+1, b+1)
	top, bottom := l+u*(r-l), s+u*(t-s)
	return top + v*(bottom-top), (1-v)*(r-l) + v*(t-s), bottom - top
}

func blur(p *inkPlane) (out inkPlane) {
	var row inkPlane
	for i, v := range p {
		if i%28 > 0 {
			v += p[i-1]
		}
		if i%28 < 27 {
			v += p[i+1]
		}
		row[i] = v
	}
	for i, v := range row {
		if i >= 28 {
			v += row[i-28]
		}
		if i < 756 {
			v += row[i+28]
		}
		out[i] = v / 9
	}
	return
}

// Penalize displacement, changes between adjacent knots and stroke thickening.
func penalty(p, g *warpParams) float64 {
	cost := .02 * p[50] * p[50]
	g[50] = .04 * p[50]
	for i, v := range p[:50] {
		cost += .002 * v * v / 50
		g[i] += .004 * v / 50
		for _, step := range [2]int{1, 5} {
			if step == 1 && i%5 == 0 || step == 5 && i%25 < 5 {
				continue
			}
			d := v - p[i-step]
			cost += .003 * d * d / 40
			g[i] += .006 * d / 40
			g[i-step] -= .006 * d / 40
		}
	}
	return cost
}

type fitCost struct{ total, top, middle, bottom float64 }

func warpLoss(src, goal *inkPlane, p *warpParams) (fitCost, warpParams) {
	var residual, dx, dy, dt inkPlane
	var g warpParams
	cost := fitCost{total: penalty(p, &g)}
	for i, target := range goal {
		x, y := float64(i%28), float64(i/28)
		for _, b := range &warpBasis[i] {
			x += b.weight * p[b.index]
			y += b.weight * p[25+b.index]
		}
		v, u, w := src.sample(x, y)
		ink := v + p[50]*4*v*(1-v)
		residual[i] = min(1, max(0, ink)) - target
		if ink >= 0 && ink <= 1 {
			k := 1 + p[50]*4*(1-2*v)
			dx[i], dy[i], dt[i] = u*k, w*k, 4*v*(1-v)
		}
	}
	sm := blur(&residual)
	back := blur(&sm)
	for i, r := range residual {
		if i >= 16*28 {
			cost.bottom += r * r / 336
		}
		if i >= 9*28 && i < 19*28 {
			cost.middle += r * r / 280
		}
		cost.total += (sm[i]*sm[i] + .4*r*r) / 784
		if i < 392 {
			cost.top += r * r / 392
		}
		d := 2 * (back[i] + .4*r) / 784
		if d == 0 {
			continue
		}
		g[50] += d * dt[i]
		for _, b := range &warpBasis[i] {
			g[b.index] += d * dx[i] * b.weight
			g[25+b.index] += d * dy[i] * b.weight
		}
	}
	return cost, g
}

// Adam fits just the deformation of this exemplar. No model weights are updated.
func deform(src, goal *inkPlane) fitCost {
	var p, m, v warpParams
	for step := 1; step <= 35; step++ {
		_, grad := warpLoss(src, goal, &p)
		rate := 1. / (1 - math.Pow(.9, float64(step)))
		if step > 22 {
			rate *= .35
		}
		bias := math.Sqrt(1 - math.Pow(.999, float64(step)))
		for k, g := range grad {
			m[k] = .9*m[k] + .1*g
			v[k] = .999*v[k] + .001*g*g
			lr := .22
			if k == 50 {
				lr = .06
			}
			p[k] -= lr * rate * m[k] / (math.Sqrt(v[k])/bias + 1e-8)
		}
	}
	cost, _ := warpLoss(src, goal, &p)
	return cost
}

"""Exact ray traversal on the physical obstacle grid, without robot inflation."""
import math


class WallGrid:
    def __init__(self, obstacles, cell=.4):
        self.cell = cell
        self.bins = {}
        self.rects = []
        for idx, (x, y, hx, hy) in enumerate(obstacles):
            rect = (x-hx, x+hx, y-hy, y+hy)
            self.rects.append(rect)
            for i in range(math.floor(rect[0]/cell), math.floor(rect[1]/cell)+1):
                for j in range(math.floor(rect[2]/cell), math.floor(rect[3]/cell)+1):
                    self.bins.setdefault((i, j), []).append(idx)

    def crossings(self, start, end):
        if not self.rects:
            return 0
        x, y = start
        dx, dy = end[0]-x, end[1]-y
        if not dx and not dy:
            return 0
        # Split at every crossed grid plane. Midpoints enumerate exactly the
        # nonzero-length cells. Clip against real wall faces inside each cell.
        cuts = [0., 1.]
        for a, d in ((x, dx), (y, dy)):
            if d:
                lo, hi = sorted((a, a+d))
                for k in range(math.floor(lo/self.cell)+1, math.ceil(hi/self.cell)):
                    cuts.append((k*self.cell-a)/d)
        cuts.sort()
        candidates = set()
        for lo, hi in zip(cuts, cuts[1:]):
            if hi > lo:
                t = .5*(hi+lo)
                candidates.update(self.bins.get((math.floor((x+t*dx)/self.cell),
                                                 math.floor((y+t*dy)/self.cell)), ()))
        intervals = []
        for i in candidates:
            xmin, xmax, ymin, ymax = self.rects[i]
            lo, hi = 0., 1.
            for a, d, lower, upper in ((x, dx, xmin, xmax), (y, dy, ymin, ymax)):
                if d == 0:
                    if not lower < a < upper:
                        hi = lo
                        break
                else:
                    left, right = sorted(((lower-a)/d, (upper-a)/d))
                    lo, hi = max(lo, left), min(hi, right)
            if hi > lo:
                intervals.append((lo, hi))
        last = -math.inf
        walls = 0
        for lo, hi in sorted(intervals):
            walls += lo > last + 1e-12
            last = max(last, hi)
        return walls

    def drop_probability(self, start, end, p_wall):
        return 1. - (1. - p_wall)**self.crossings(start, end)

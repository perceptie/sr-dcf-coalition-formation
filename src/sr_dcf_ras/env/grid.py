"""Finite obstacle maps and deterministic grid routes; independent of MOSAIC.

Coordinates are metres. Eight-neighbour edges cannot cut blocked corners.
Distances are lengths of returned executable waypoint paths, not Euclidean ETA.
"""
import heapq
import math
import random

SIZE = 16.0
GRID = 0.4
RADIUS = 0.18
INFLATION = 0.28
LAYOUTS = {
    'open': [],
    'rooms': [(5.6, 4.8, 0.35, 3.2), (5.6, 13.6, 0.35, 1.2),
              (10.4, 2.4, 0.35, 1.2), (10.4, 10.4, 0.35, 3.2)],
    'aisles': [(4.8, 6.4, 0.4, 4.4), (8.0, 10.0, 0.4, 4.0),
               (11.2, 5.6, 0.4, 3.6)],
}


class GridWorld:
    def __init__(self, layout):
        self.layout = layout
        self.obstacles = LAYOUTS[layout]
        self.cells = {(i, j) for i in range(1, 40) for j in range(1, 40)
                      if self.clear((i * GRID, j * GRID))}
        self._routes = {}

    def clear(self, xy):
        x, y = xy
        if min(x, y, SIZE-x, SIZE-y) <= INFLATION:
            return False
        return not any(abs(x-cx) <= hx+INFLATION and abs(y-cy) <= hy+INFLATION
                       for cx, cy, hx, hy in self.obstacles)

    def cell(self, xy):
        c = (round(xy[0]/GRID), round(xy[1]/GRID))
        return c if c in self.cells else min(self.cells, key=lambda z: math.dist(xy, self.xy(z)))

    @staticmethod
    def xy(c):
        return (c[0]*GRID, c[1]*GRID)

    def route(self, start, goal):
        a, b = self.cell(start), self.cell(goal)
        key = (a, b)
        if key in self._routes:
            return self._routes[key]
        queue = [(0.0, a)]
        cost = {a: 0.0}
        prev = {}
        while queue:
            _, u = heapq.heappop(queue)
            if u == b:
                path = [u]
                while u != a:
                    u = prev[u]
                    path.append(u)
                ans = [self.xy(c) for c in reversed(path)]
                self._routes[key] = ans
                return ans
            for di, dj in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                v = (u[0]+di, u[1]+dj)
                if v not in self.cells:
                    continue
                if di and dj and ((u[0]+di,u[1]) not in self.cells or (u[0],u[1]+dj) not in self.cells):
                    continue
                alt = cost[u] + GRID*math.hypot(di,dj)
                if alt < cost.get(v, float('inf'))-1e-12:
                    cost[v] = alt
                    prev[v] = u
                    heapq.heappush(queue, (alt+math.dist(self.xy(v),self.xy(b)), v))
        raise ValueError('Disconnected endpoints')

    def distance(self, start, goal):
        p = self.route(start,goal)
        return sum(math.dist(a,b) for a,b in zip(p,p[1:]))

    def sample(self, seed, n, spacing=0.9):
        rng = random.Random(seed)
        cells = sorted(self.cells)
        rng.shuffle(cells)
        chosen = []
        for c in cells:
            xy = self.xy(c)
            if all(math.dist(xy,p) >= spacing for p in chosen):
                chosen.append(xy)
                if len(chosen) == n:
                    return chosen
        raise ValueError('Insufficient separated cells')



"""Task precedence in arbitrary ID order, including strict failure propagation."""
from graphlib import CycleError, TopologicalSorter

import numpy as np


def parents_for(topology, count):
    templates = {
        "flat": [()], "chain": [(), (0,), (1,)], "join": [(), (), (0, 1)],
        "chain4": [(), (0,), (1,), (2,)], "chain5": [(), (0,), (1,), (2,), (3,)],
        # Four stages: source, parallel branches, join, terminal.
        "diamond": [(), (0,), (0,), (1, 2), (3,)],
    }
    template = templates[topology]
    if count % len(template):
        raise ValueError(f"{count} tasks cannot form complete {topology} workflows")
    return [tuple(i - i % len(template) + j for j in template[i % len(template)])
            for i in range(count)]


class Workflow:
    def __init__(self, parents):
        self.parents = [tuple(p) for p in parents]
        size = len(self.parents)
        for i, group in enumerate(self.parents):
            if len(group) != len(set(group)) or any(
                type(p) not in (int, np.int32, np.int64) or not 0 <= p < size for p in group
            ):
                raise ValueError(f"invalid parents for task {i}")
        try:
            order = list(TopologicalSorter(dict(enumerate(self.parents))).static_order())
        except CycleError as error:
            raise ValueError("cyclic task graph") from error
        self.children = [i for i in order if self.parents[i]]
        depth = np.zeros(size)
        descendants = [set() for _ in range(size)]
        for i in reversed(order):
            for p in self.parents[i]:
                depth[p] = max(depth[p], depth[i] + 1)
                descendants[p].update(descendants[i], (i,))
        self.features = np.column_stack((depth / (depth + 2.0),
            [len(group) / max(1, size) for group in descendants])).astype(np.float32)

    def refresh(self, env):
        for child in self.children:
            deps = list(self.parents[child])
            if env.done[child] or env.aborted[child]:
                continue
            if np.any(env.aborted[deps] | ((env.deadline[deps] <= env.t) & ~env.done[deps])):
                env.aborted[child] = True
            elif np.isinf(env.release[child]) and env.done[deps].all():
                env.release[child] = max(env.t, env.earliest[child])

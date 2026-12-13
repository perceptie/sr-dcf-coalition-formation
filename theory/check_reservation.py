"""Unit-time state search for the reservation extension in the supplement.

Every member may wait or take a step along its path at each tick, including
during an attempt. States carry the remaining trips, deadline, number of
unused attempts, time to expiry, and common allowance for bound travel
and waiting. Completion means that assembly, not service, has occurred.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
from fractions import Fraction
from math import inf


@lru_cache(None)
def choices(x):
    return [(y, sum(x)-sum(y)) for y in product(*[range(max(0, z-1), z+1) for z in x])]


def search(window, threshold):
    @lru_cache(None)
    def cost(x, left, attempts, lease, allowance):
        if lease == 0:  # free at this tick
            if attempts == 0:
                return inf
            # Binding consumes no time. A first award at the final tick counts.
            opts = [cost(x, left, attempts-1, window, allowance)
                    if threshold is None or max(x) <= threshold else inf]
            if left > 0:
                opts.extend(moved+cost(y, left-1, attempts, 0, allowance)
                            for y, moved in choices(x))
            return min(opts)
        if max(x) == 0:
            return 0
        if not left or not allowance:
            return inf
        # A joint arrival on the final tick of a window succeeds immediately.
        return min(0 if max(y) == 0 else cost(y, left-1, attempts, lease-1, allowance-1)
                   for y, _ in choices(x))
    return cost


@lru_cache(None)
def required(trips, budget):
    """Exact inverse for discrete data, with a rational reservation time."""
    times=sorted(trips, reverse=True)
    return max([Fraction(0)]+[Fraction(sum(times[:j])-budget,j) for j in range(1,len(times)+1)])


def check():
    counts = Counter()
    inverse=0
    for w in (1, 2, 3):
        for w0 in (None, *range(w+1)):
            solver = search(w, w0)
            for n in (1, 2, 3):
                for trips in product(range(5), repeat=n):
                    t = max(trips)
                    for h in sorted({max(0, t-1), t, t+2}):
                        for k in (1, 2, 3):
                            for cap in range(k*w+2):
                                used = min(k*w, cap)
                                if w0 is not None:
                                    used = min(used, w0)
                                predicted = sum(max(0, x-used) for x in trips) if t <= h else inf
                                found = solver(trips, h, k, 0, cap)
                                assert found == predicted, (w, w0, trips, h, k, cap, found, predicted)
                                if t<=h:
                                    for budget in range(sum(trips)+1):
                                        need=required(trips,budget)
                                        assert (found<=budget)==(used>=need)
                                        assert sum(max(0,z-need) for z in trips)<=budget
                                        inverse+=1
                                counts['unrestricted' if w0 is None else 'screened'] += 1
            solver.cache_clear()
    print("Reservation frontier, integral instances:", sum(counts.values()), dict(counts))
    print("Inverse reservation comparisons:",inverse)


if __name__ == "__main__":
    check()

"""Independent finite check of the isolated-task motion bound.

The proof applies in continuous time. This small integral model searches
reachable positions under each phase, including arbitrary waits, repeated
failures, staging between attempts and arrivals exactly at expiry.
"""
from itertools import product
from collections import Counter


def successors(position, target, span):
    return product(*(range(x,min(y,x+span)+1) for x,y in zip(position,target)))


def exact(target, window, budget, horizon):
    # states are (time, attempt count, positions) at a free decision epoch.
    frontier=[{} for _ in range(horizon+1)]
    frontier[0][0,(0,)*len(target)]=0
    best=float("inf")
    for t,states in enumerate(frontier):
        for (used,pos),cost in states.items():
            if cost>=best or used>=budget:
                continue
            # Attempt now. Bound motion is free, so maximum progress dominates
            # all slower choices for the fixed roster and release model.
            trip=max(y-x for x,y in zip(pos,target))
            if trip<=window and t+trip<=horizon:
                best=min(best,cost)
                continue
            if t+window<=horizon and used+1<budget:
                at=tuple(min(x+window,y) for x,y in zip(pos,target))
                row=frontier[t+window]
                row[used+1,at]=min(cost,row.get((used+1,at),float("inf")))
            if t<horizon:
                for at in successors(pos,target,1):
                    row=frontier[t+1]
                    step=sum(at)-sum(pos)
                    row[used,at]=min(cost+step,row.get((used,at),float("inf")))
    return best


def check():
    stats=Counter()
    for n in (1,2,3):
        for target in product(range(6),repeat=n):
            for w,k in product((1,2,3),(1,2,3)):
                for h in sorted({max(0,max(target)-1),max(target),max(target)+2}):
                    expected=sum(max(0,t-k*w) for t in target) if h>=max(target) else float("inf")
                    found=exact(target,w,k,h)
                    assert found==expected,(target,w,k,h,found,expected)
                    stats["infeasible" if found==float("inf") else "positive" if found>0 else "zero"]+=1
    print("Motion bound, integral instances:",sum(stats.values()),dict(stats))


if __name__=="__main__":
    check()

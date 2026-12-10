"""Cluster bootstrap and exact paired randomization tests. NumPy plus the standard library."""
from functools import lru_cache
import itertools
import math
import numpy as np


@lru_cache(32)
def draws(n):
    rng=np.random.default_rng([20261210,n,515])
    sampled=rng.integers(n,size=(10000,n))
    result=np.zeros((10000,n))
    np.add.at(result,(np.repeat(np.arange(10000),n),sampled.ravel()),1)
    return result


def interval(block):
    block=np.asarray(block,dtype=float)
    if not len(block):
        return (None,None,None)
    boots=draws(len(block))@block/len(block)
    left,right=np.quantile(boots,[.025,.975])
    return float(np.mean(block)),float(left),float(right)


@lru_cache(10000)
def signed_rank_counts(ranks):
    table=[1]
    for r in ranks:
        nxt=table+[0]*r
        for i,w in enumerate(table):
            nxt[i+r]+=w
        table=nxt
    return tuple(table)


def rank_p(d):
    # Wilcoxon with zeros removed and ties assigned doubled midranks.
    x=sorted((round(abs(v),12),v>0) for v in d if abs(v)>1e-12)
    if not x:
        return 1.
    ranks=[]
    k=plus=0
    for _,it in itertools.groupby(x,key=lambda a:a[0]):
        group=list(it)
        r=2*k+1+len(group)
        plus+=r*sum(pos for _,pos in group)
        ranks.extend([r]*len(group))
        k+=len(group)
    threshold=min(plus,sum(ranks)-plus)
    counts=signed_rank_counts(tuple(ranks))
    return min(1.,2*sum(counts[:threshold+1])/(1<<len(x)))


def sign_sums(values):
    sums=np.array([0.])
    for val in values:
        sums=np.concatenate((sums-val,sums+val))
    return sums


def flip_p(d):
    # Exact two-sided signed-sum tail using meet in the middle (at most 30 blocks).
    x=np.asarray([v for v in d if abs(v)>1e-12])
    if not len(x):
        return 1.
    assert len(x)<=30
    bound=abs(x.sum())
    eps=max(1.,np.abs(x).sum())*4e-14
    if bound<=eps:
        return 1.
    left=sign_sums(x[:len(x)//2])
    right=np.sort(sign_sums(x[len(x)//2:]))
    low=np.searchsorted(right,-bound-left+eps,side="right").sum()
    high=(len(right)-np.searchsorted(right,bound-left-eps,side="left")).sum()
    return min(1.,float(low+high)/(1<<len(x)))


def holm(rows,source,target):
    ordered=sorted((r for r in rows if r[source] is not None),key=lambda r:r[source])
    prev=0.
    for i,r in enumerate(ordered):
        prev=max(prev,min(1.,(len(ordered)-i)*r[source]))
        r[target]=prev


def selfcheck():
    for sample in ([0,0],[1,-1,2],[1,1,0,-2],[1,.4,-1.2,3,-5,.25,0],[1]*10):
        vals=[v for v in sample if v]
        signs=list(itertools.product((-1,1),repeat=len(vals)))
        direct=sum(abs(np.dot(vals,s))>=abs(sum(vals))-1e-10 for s in signs)/len(signs)
        assert abs(flip_p(sample)-direct)<1e-12
        if vals:
            ab=np.abs(vals)
            rank=np.array([1+(ab<v).sum()+.5*((ab==v).sum()-1) for v in ab])
            obs=abs(rank@np.sign(vals))
            exact=sum(abs(rank@s)>=obs-1e-12 for s in signs)/len(signs)
            assert abs(rank_p(sample)-exact)<1e-12


"""Distribution-free, matched scenario analysis using NumPy and the standard library."""
import csv
import hashlib
import itertools
import math
from collections import defaultdict
from functools import lru_cache
import numpy as np

NBOOT=10000
CORR_BOOT=2000


def table(path,rows):
    rows=list(rows)
    names=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def midranks(x):
    unique,inverse,count=np.unique(x,return_inverse=True,return_counts=True)
    rank=np.cumsum(count)-.5*(count-1)
    return rank[inverse]


def wilcoxon(d):
    # Conditional exact two-sided sign permutation, retaining tied absolute midranks.
    d=np.round(np.asarray(d),12)
    d=d[np.isfinite(d)]
    pairs=len(d)
    d=d[d!=0]
    if not len(d):
        return pairs,0,0.,1. if pairs else None
    ranks=np.rint(2*midranks(np.abs(d))).astype(int)
    total=int(ranks.sum())
    positive=int(ranks[d>0].sum())
    cutoff=min(positive,total-positive)
    ways=[1]+[0]*cutoff
    for rank in ranks:
        for j in range(cutoff,rank-1,-1):
            ways[j]+=ways[j-rank]
    return pairs,len(d),cutoff/2,min(1.,2*sum(ways)/(2**len(d)))


def holm(rows,fields):
    by=defaultdict(list)
    for r in rows:
        by[tuple(r[k] for k in fields)].append(r)
    for group in by.values():
        defined=sorted((r for r in group if r["p_exact"] is not None),key=lambda r:r["p_exact"])
        prev=0.
        for i,r in enumerate(defined):
            prev=max(prev,min(1.,(len(defined)-i)*r["p_exact"]))
            r.update(p_holm=prev,holm_m=len(defined))
        for r in group:
            r.setdefault("p_holm",None)
            r.setdefault("holm_m",len(defined))


def stable_seed(name):
    return int.from_bytes(hashlib.sha256(str(name).encode()).digest()[:8],"little")


@lru_cache(maxsize=32)
def weights(keys, stratified=True, count=NBOOT):
    # Fixed map strata, missions sampled as clusters. A deployment stream is a
    # single cluster when evaluating persistence; maps themselves may be resampled.
    strata=defaultdict(list)
    for j,k in enumerate(keys):
        strata[k[0] if stratified else "pooled"].append(j)
    w=np.zeros((count,len(keys)))
    rng=np.random.default_rng(stable_seed(("bootstrap-20261210",keys,stratified,count)))
    for ids in strata.values():
        w[:,ids]=rng.multinomial(len(ids),[1/len(ids)]*len(ids),count)
    return w


def divide(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)


def scalar(x):
    return float(x) if np.isfinite(x) else None


def interval(x):
    x=x[np.isfinite(x)]
    return ([float(z) for z in np.quantile(x,[.025,.975])] if len(x) else [None,None])


def paired(left,right,keys,rate,stream=False):
    # Entries are [numerator, denominator] per matched mission after seed pooling.
    x=np.asarray([left[k] for k in keys],float)
    y=np.asarray([right[k] for k in keys],float)
    w=weights(tuple(keys),not stream)
    def stat(v):
        return divide(v[:,0].sum(),v[:,1].sum()),divide(w@v[:,0],w@v[:,1])
    pt_a,boot_a=stat(x)
    pt_b,boot_b=stat(y)
    d=divide(x[:,0],x[:,1])-divide(y[:,0],y[:,1])
    n,nz,statistic,p=wilcoxon(d)
    lo,hi=interval(boot_a-boot_b)
    return dict(n_clusters=len(keys),n_valid_wilcoxon=n,n_nonzero=nz,estimate_ref=scalar(pt_a),
                estimate_arm=scalar(pt_b),delta=scalar(pt_a-pt_b),ci_low=lo,ci_high=hi,
                W_signed_rank=statistic,p_exact=p,valid_boot=int(np.isfinite(boot_a-boot_b).sum()))


def correlation(values,clusters,name):
    # Exact weighted midranks of each cluster-bootstrap replicate, including ties.
    v=np.asarray(values,float)
    if len(v)<3:
        return dict(n=len(v),clusters=len(set(clusters)),rho=None,ci_low=None,ci_high=None,valid_boot=0)
    ids=sorted(set(clusters))
    idx=np.array([ids.index(c) for c in clusters])
    def prep(col):
        _,inverse=np.unique(col,return_inverse=True)
        return inverse
    ix,iy=prep(v[:,0]),prep(v[:,1])
    def coeff(mass):
        def ranks(inv):
            n=np.bincount(inv,weights=mass)
            return (np.cumsum(n)-.5*n)[inv]
        rx,ry=ranks(ix),ranks(iy)
        if mass.sum()<=1:
            return np.nan
        rx-=mass.sum()/2
        ry-=mass.sum()/2
        den=math.sqrt((mass@(rx*rx))*(mass@(ry*ry)))
        return (mass@(rx*ry))/den if den else np.nan
    observed=coeff(np.ones(len(v)))
    w=weights(tuple(ids),True,CORR_BOOT)
    bs=np.array([coeff(row[idx]) for row in w])
    lo,hi=interval(bs)
    return dict(n=len(v),clusters=len(ids),rho=scalar(observed),ci_low=lo,ci_high=hi,
                valid_boot=int(np.isfinite(bs).sum()))


# Percent units apply to risk and partial-adoption rates.
METRICS={
    "C":("C",None), "TO":("TO",None), "Dist":("Dist",None),
    "risk_pct":("TO","contracts"), "resolved_risk_pct":("TO","resolved"),
    "assembly":("assembly",None), "interruptions":("interruptions",None),
    "envelope_pct":("envelope","contracts"),
    "strict_envelope_pct":("strict_envelope","contracts"),
    "zombie_site_s":("zombie_site_s",None),"groups":("groups",None),
    "partial_pct":("partial","decided"), "resolved_partial_pct":("partial","resolved_commits"),
    "double_bookings":("double_bookings",None),"split_brains":("split_brains",None),
    "partial_roots":("partial_roots",None),"locked_descendants":("locked_descendants",None),
    "failed_parent_locked_descendants":("failed_parent_locked_descendants",None),
    "attempts":("attempts",None),"contracts":("contracts",None),
    "warm_risk_pct":("warm_timeouts","warm_contracts"),
    "warm_resolved_risk_pct":("warm_timeouts","warm_resolved"),
}


def stratify(row):
    tier=row["tier"]
    if tier=="6a":
        return f"W={row['W']}"
    if tier=="7a":
        return f"loss={row['loss']:.1f}"
    if tier=="7b":
        return row["topology"]
    if tier in ("sweep","risk"):
        return f"W={row['W']}"
    return "all"


def label(r):
    if r["tier"]=="sweep":
        return f"d={r['delta']:.1f}"
    if r["tier"]=="risk":
        return f"{r['calibration']} {r['mode']} {r['target']:.2f}"
    return r["arm"]


def pairs_for(tier,arms):
    if tier=="risk":
        pairs=[]
        for a in arms:
            cal,mode,tar=a.split()
            if tar=="0.10":
                pairs.append((a,f"{cal} {mode} 0.05","target"))
            if cal=="tight":
                pairs.append((a,f"legacy {mode} {tar}","ACI"))
            if mode=="persist":
                pairs.append((a,f"{cal} reset {tar}","deployment"))
        return pairs
    ref="d=0.5" if tier=="sweep" else ("FullStack" if tier.startswith("7") else "sr_dcf")
    return [(ref,a,"reference") for a in arms if a!=ref]


def summaries(rows, include_all_pairs=True):
    summary=[]
    per_seed=[]
    paired_rows=[]
    by=defaultdict(list)
    for r in rows:
        by[r["tier"],stratify(r)].append(r)
        if r["tier"] in ("6a","6b","7c"):
            if r["tier"]=="6a":
                by[r["tier"],"all windows"].append(r)
            if r["tier"] in ("6b","7c"):
                by[r["tier"],"map="+r["layout"]].append(r)
    for (tier,regime),group in sorted(by.items()):
        arms=sorted(set(label(r) for r in group))
        metrics=[m for m,(node,den) in METRICS.items() if any(r.get(node) is not None for r in group)]
        data=defaultdict(list)
        seeddata=defaultdict(list)
        for r in group:
            arm=label(r)
            data[arm].append(r)
            seeddata[arm,r["actor_seed"]].append(r)
        def summarize(sub):
            res=dict(runs=len(sub),scenarios=len(set((r["layout"],r["seed"],r["W"]) for r in sub)))
            for m in metrics:
                node,den=METRICS[m]
                obs=[r for r in sub if r.get(node) is not None]
                a=sum(r[node] for r in obs)
                b=sum(r[den] for r in obs) if den else len(obs)
                res[m]=a*(100 if den else 1)/b if b else None
            for key in ("C","TO","contracts","resolved","assembly","interruptions","truncated","envelope",
                        "censored_envelope","strict_envelope","strict_observed_envelope","strict_censored_envelope",
                        "warm_contracts","warm_timeouts","warm_resolved","partial","full","pending_commit",
                        "partial_roots","attempts","double_bookings","split_brains","zombie_site_s","groups",
                        "locked_descendants","duplicate_service","voted_on_aborted","repeated_task_timeouts",
                        "predecessor_violations","post_completion_bindings","other_epoch_completion_at_timeout"):
                res[key+"_total"]=sum(r.get(key) or 0 for r in sub) if any(key in r for r in sub) else None
            for key in ("zombie_missing_quorum","regrants_with_old_bound_team","binding_predictions_over_window"):
                res[key+"_total"]=sum(r[key] for r in sub) if key in sub[0] else None
            if "milp_solves" in sub[0]:
                res.update(milp_solves_total=sum(r["milp_solves"] for r in sub),
                           milp_deadlines_total=sum(r["milp_deadlines"] for r in sub),
                           milp_peak_ms=max(r["milp_max_ms"] for r in sub))
            return res
        for arm,sub in data.items():
            summary.append(dict(tier=tier,regime=regime,arm=arm,**summarize(sub)))
        for (arm,seed),sub in seeddata.items():
            per_seed.append(dict(tier=tier,regime=regime,arm=arm,actor_seed=seed,**summarize(sub)))
        planned=pairs_for(tier,arms)
        orientations={frozenset((a,b)):(a,b) for a,b,_ in planned}
        all_pairs=([(*orientations.get(frozenset((a,b)),(a,b)),"all_pairs") for a,b in itertools.combinations(arms,2)]
                   if include_all_pairs else [])
        estimates={}
        for ref,arm,family in planned+all_pairs:
            stream=tier=="risk" and ("persist" in arm or "persist" in ref)
            for m in metrics:
                token=(ref,arm,m)
                if token in estimates:
                    paired_rows.append(dict(estimates[token],family=family))
                    continue
                node,den=METRICS[m]
                def per_cluster(sub):
                    clusters=defaultdict(list)
                    for r in sub:
                        if r.get(node) is not None:
                            k=(r["layout"],0 if stream else r["seed"])
                            clusters[k].append((r[node]*(100 if den else 1),r[den] if den else 1))
                    return {k:np.mean(v,axis=0) for k,v in clusters.items()}
                left,right=per_cluster(data[ref]),per_cluster(data[arm])
                assert set(left)==set(right)
                keys=sorted(left)
                if keys:
                    estimates[token]=dict(tier=tier,regime=regime,family=family,reference=ref,comparator=arm,
                        metric=m,cluster="layout_stream" if stream else "layout_mission",
                        **paired(left,right,keys,den,stream))
                    paired_rows.append(estimates[token])
    holm(paired_rows,["tier","regime","family","metric"])
    return summary,per_seed,paired_rows


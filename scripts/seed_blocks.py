"""Cross-layout dependence audit and inference for the rigid-body and coupled contrasts.

A block keeps every layout sharing a random seed, along with the policies,
checkpoints and windows concerned. The released paired_statistics.csv retains
the original layout-stratified analysis. This file produces the estimates used
in the paper, with the original intervals and adjusted probabilities alongside.
"""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from records import frame, pb, B, ROOT, OUTPUT, missions

sys.path.insert(0,str(ROOT/"src"))
from sr_dcf_ras.eval.t67_stats import METRICS, divide, interval, wilcoxon, holm, correlation

INDEX=["tier","regime","family","reference","comparator","metric"]
OUT=OUTPUT/"analysis"

@lru_cache(None)
def draws(n):
    """Same resampling convention as the kinematic matched contrasts."""
    sample=np.random.default_rng([20261210,n,515]).integers(n,size=(10000,n))
    return np.stack([(sample==i).sum(1) for i in range(n)],axis=1)

def blocks(values):
    """Return seed means in ascending seed order and their bootstrap means."""
    sizes=values.groupby(level="seed").size()
    assert len(sizes)>1 and sizes.nunique()==1
    x=values.groupby(level="seed",sort=True).mean().to_numpy()
    return x,draws(len(x))@x/len(x)

def subset(tier,regime):
    t=missions[missions.tier==tier]
    if regime in ("all","all windows"):
        pass
    elif regime.startswith("map="):
        t=t[t.layout==regime[4:]]
    elif regime.startswith("W="):
        t=t[t.W==int(regime[2:])]
    elif regime.startswith("loss="):
        t=t[t.loss==float(regime[5:])]
    else:
        assert regime in ("chain","join")
        t=t[t.topology==regime]
    # Check that each seed supplies the full design, before pooling fitted policies.
    fields=["seed","layout","W","arm"]
    assert t.groupby(fields+["actor_seed"]).size().eq(1).all()
    assert t.groupby(["seed","layout","W"]).scenario_sha256.nunique().eq(1).all()
    assert t.groupby(fields).size().groupby(level="arm").nunique().eq(1).all()
    assert t.groupby(["seed","arm"]).size().groupby(level="arm").nunique().eq(1).all()
    assert t.groupby(["seed","arm"]).layout.nunique().eq(t.layout.nunique()).all()
    return t.groupby(fields,sort=True).mean(numeric_only=True).groupby(["arm","seed"],sort=True).mean()

def inference(table):
    results=[]
    for (tier,regime),rows in table.groupby(["tier","regime"],sort=True):
        data=subset(tier,regime)
        n=data.index.get_level_values("seed").nunique()
        assert n=={"6a":10,"6b":20,"7a":15,"7b":20,"7c":20}[tier]
        w=draws(n)
        @lru_cache(None)
        def sample(arm,metric):
            node,den=METRICS[metric]
            d=data.loc[arm]
            assert len(d)==n
            num=d[node].to_numpy()*(100. if den else 1.)
            denom=d[den].to_numpy() if den else np.ones(n)
            assert np.isfinite(num).all() and np.isfinite(denom).all()
            return float(divide(num.sum(),denom.sum())),divide(w@num,w@denom),divide(num,denom)
        for r in rows.to_dict("records"):
            ref,a,x=sample(r["reference"],r["metric"])
            comp,b,y=sample(r["comparator"],r["metric"])
            np.testing.assert_allclose([ref,comp,ref-comp],[r["estimate_ref"],r["estimate_arm"],r["delta"]],
                                       atol=1.e-10,rtol=0,equal_nan=True)
            lo,hi=interval(a-b)
            valid,nz,statistic,p=wilcoxon(x-y)
            row={k:r[k] for k in INDEX}
            row.update(n_clusters=n,n_valid_wilcoxon=valid,n_nonzero=nz,estimate_ref=ref,estimate_arm=comp,
                       delta=ref-comp,ci_low=lo,ci_high=hi,W_signed_rank=statistic,p_exact=p,
                       valid_boot=int(np.isfinite(a-b).sum()),stratified_lo=r["ci_low"],
                       stratified_hi=r["ci_high"],stratified_holm=r["p_holm"])
            results.append(row)
        sample.cache_clear()
    holm(results,["tier","regime","family","metric"])
    out=pd.DataFrame(results)
    assert len(out)==len(table) and not out.duplicated(INDEX).any()
    return out

def clearance():
    """The weighted-rank routine samples the set of distinct seed IDs once per draw."""
    original=frame(B/"spearman.csv")
    records=frame(B/"slowdown_contracts.csv")
    results=[]
    for z in original.to_dict("records"):
        t=records if z["W"]=="pooled" else records[(records.W==int(z["W"])) & (records.delta==float(z["delta"]))]
        assert len(t)==z["n"] and t.groupby("seed").layout.nunique().eq(2).all()
        key=z["covariate"]
        values=t[[key,"epsilon"]].to_numpy()
        # A single stratum, with all observations carrying a seed kept together.
        item=correlation(values,[("both",int(k)) for k in t.seed],key)
        assert item["clusters"]==10 and abs(item["rho"]-z["rho"])<1.e-12
        results.append(dict(W=z["W"],delta=z["delta"],covariate=key,**item,
                            stratified_lo=z["ci_low"],stratified_hi=z["ci_high"]))
    return pd.DataFrame(results)

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    original=pb.reset_index()
    selected=original[original.tier.isin(["6a","6b","7a","7b","7c"])]
    out=inference(selected)
    path=OUT/"seed_comparisons.csv"
    out.to_csv(path,index=False,float_format="%.15g")
    sub=out[((out.tier.isin(["7a","7b"])) | ((out.tier=="7c") & (out.regime=="all"))) &
            out.metric.isin(["C","risk_pct"])]
    assert len(sub)==78 and sub.valid_boot.eq(10000).all()
    changed=sub[(sub.p_holm<.05)!=(sub.stratified_holm<.05)]
    print("Crossings at 5% in Table S11")
    print(changed[["tier","regime","comparator","metric","p_holm","stratified_holm"]].to_string(index=False))
    print("Seed-block comparisons",len(out))
    print(sub[(sub.tier=="7c") & sub.comparator.isin(["Static05","Static15","Eager"])].to_string(index=False))
    corr=clearance()
    corr.to_csv(OUT/"seed_correlations.csv",index=False,float_format="%.15g")
    print(corr.head(2).to_string(index=False))

if __name__=="__main__":
    main()

"""First-wave route accessibility before any action in the 6a records.

No policy is run. Enumerate all skill- and size-feasible teams using
the frozen inputs and the same grid travel-time routine as the simulator.
Link task outcomes to that pre-decision covariate.
"""
import argparse
import itertools
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from records import B, ROOT, OUTPUT, missions

sys.path.insert(0,str(ROOT/"src"))
from sr_dcf_ras.env.mrta_env import Config, Env
from sr_dcf_ras.eval.t15_design import digest

ARMS=["sr_dcf","no_staging"]
KEY=["layout","seed","actor_seed","W","arm"]


def initial(data):
    e=Env(Config(layout=data["layout"]),data["seed"],data)
    e.prepare()
    assert list(np.flatnonzero(e.open))==[0,1,2,3]
    values={}
    for u in np.flatnonzero(e.open):
        times=[]
        eligible=[]
        for k in range(e.q[u],e.K[u]+1):
            for s in itertools.combinations(range(e.n),k):
                if (e.cap[list(s)].sum(0)>=e.req[u]).all():
                    times.append(e.eta[list(s),u].max())
                    if all(np.any((e.cap[i]>0)&(e.req[u]>0)) for i in s):
                        eligible.append(times[-1])
        assert times and min(times)>=0
        assert eligible and min(times)<=min(eligible)
        values[int(u)]=min(times),min(eligible)
    return values


def collect(raw):
    design=json.load(gzip.open(B/"scenarios.json.gz"))
    tab=missions[(missions.tier=="6a") & missions.arm.isin(ARMS)].set_index(KEY)
    assert tab.index.is_unique and len(tab)==240
    assert tab.groupby(["layout","seed"]).scenario_sha256.nunique().eq(1).all()
    assert tab.groupby(["arm","actor_seed"]).actor_sha256.nunique().eq(1).all()
    baselines={}
    seen=set()
    for arm in ARMS:
        for p in sorted(raw.glob("*_"+arm+"_*.json.gz")):
            x=json.load(gzip.open(p))
            c=x["cell"]
            key=tuple(c[k] for k in KEY)
            assert key not in seen and c["arm"]==arm and c["tier"]=="6a" and c["delta"]==.5
            seen.add(key)
            r=tab.loc[key]
            h=x["scenario_sha256"]
            assert r.scenario_sha256==h and r.actor_sha256==x["actor_sha256"]
            if h not in baselines:
                data=design[h]["data"]
                assert digest(data)==h==design[h]["sha256"]
                baselines[h]=initial(data)
            history=x["contracts"]
            assert len(history)==r.contracts and sum(z["reason"]=="completed" for z in history)==r.C
            assert len({z["task"] for z in history if z["reason"]=="completed"})==r.C
            for u in range(12):
                eta,qualified=baselines[h].get(u,(None,None))
                jobs=[z for z in history if z["task"]==u]
                passed=int(eta<=c["W"]-.5+1e-9) if eta is not None else -1
                qualified_pass=int(qualified<=c["W"]-.5+1e-9) if qualified is not None else -1
                jobs.sort(key=lambda z:z["start"])
                yield (*key,u,eta,passed,qualified,qualified_pass,int(bool(jobs)),int(any(z["reason"]=="completed" for z in jobs)),
                       int(bool(jobs) and jobs[0]["reason"]=="completed"))
    assert len(baselines)==20 and seen==set(tab.index)


def run(raw):
    obs=pd.DataFrame(collect(raw),columns=KEY+["task","bottleneck","feasible","bidders","bidder_pass","awarded","completed","first"])
    initial=obs[obs.feasible>=0]
    assert obs.shape[0]==2880 and len(initial)==960
    assert initial.groupby(["layout","seed","task"]).bottleneck.nunique().eq(1).all()
    tab=obs.pivot(index=["layout","seed","actor_seed","task"],columns=["arm","W"],values=["awarded","completed","first"])
    assert len(tab)==720 and not tab.isna().any().any()
    unseen=tab[tab["awarded","no_staging",8]==0]
    print("Previously unawarded, completion under staging at 8 s x masked at 16 s")
    print(pd.crosstab(unseen["completed","sr_dcf",8],unseen["completed","no_staging",16]).to_numpy().tolist())
    print("First-contract completions under staging at 8 s",unseen["first","sr_dcf",8].sum())
    print(obs.groupby(["W","arm"])[["completed","awarded"]].sum())
    print(obs.groupby(["W","feasible","arm"]).agg(total=("task","size"),awards=("awarded","sum"),done=("completed","sum")))
    print("Bidder eligibility sensitivity")
    print(initial.groupby(["W","bidder_pass","arm"]).agg(total=("task","size"),awards=("awarded","sum"),done=("completed","sum"),first=("first","sum")))
    print("Distinct initial jobs",initial.drop_duplicates(["layout","seed","task","W"]).groupby(["W","feasible"]).size())
    out=OUTPUT/"analysis"
    out.mkdir(exist_ok=True,parents=True)
    obs.sort_values(KEY+["task"]).to_csv(out/"access.csv",index=False,float_format="%.10f")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=B/"raw/6a")
    run(parser.parse_args().raw)

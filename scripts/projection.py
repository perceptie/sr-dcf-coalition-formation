"""Reconcile the clipped feedback identity over complete persistent streams."""
import argparse
from collections import defaultdict, deque
import json
import gzip
import math
from pathlib import Path
import numpy as np
import pandas as pd
from records import B,OUTPUT,missions

K=["layout","actor_seed","W","target","calibration"]
FIELDS=K+["seed"]


def run(raw):
    tab=missions[(missions.tier=="risk")&(missions["mode"]=="persist")].set_index(FIELDS)
    assert tab.index.is_unique and len(tab)==480
    by=defaultdict(dict)
    for fn in raw.glob("*_persist.json.gz"):
        x=json.load(gzip.open(fn))
        c=x["cell"]
        key=tuple(c[k] for k in K)
        assert c["mode"]=="persist" and c["seed"] not in by[key]
        by[key][c["seed"]]=x
    assert len(by)==48
    rows=[]
    for key,group in sorted(by.items()):
        layout,model,W,target,setting=key
        gamma,upper={"tight":(.05,.30),"legacy":(.02,.50)}[setting]
        assert sorted(group)==list(range(211,221))
        samples=deque([0,.05,.10,.20],maxlen=32)
        alpha=target
        n=0
        for seed,x in sorted(group.items()):
            m=tab.loc[key+(seed,)]
            assert m.scenario_sha256==x["scenario_sha256"] and m.actor_sha256==x["actor_sha256"]
            assert len(x["contracts"])==m.contracts
            check=lambda s: (s["updates"]==n and abs(s["alpha"]-alpha)<1e-11 and
                             np.allclose(s["samples"],list(samples),atol=1e-11,rtol=0))
            assert check(x["start_state"])
            old=alpha
            lower=high=hits_l=hits_u=fail=res=0
            for c in x["contracts"]:  # settlement order
                evt=c["risk_event"]
                assert evt["reason"]==c["reason"] and abs(evt["alpha_before"]-alpha)<1e-11
                if "score" in evt:
                    miss=int(c["reason"].endswith("timeout"))
                    assert miss or c["reason"]=="completed"
                    raw_level=alpha+gamma*(target-miss)
                    lower+=max(.005-raw_level,0.)
                    high+=max(raw_level-upper,0.)
                    hits_l+=int(raw_level<.005-1e-12)
                    hits_u+=int(raw_level>upper+1e-12)
                    alpha=min(upper,max(.005,raw_level))
                    samples.append(evt["score"])
                    n+=1
                    res+=1
                    fail+=miss
                else:
                    assert c["reason"]=="mission_horizon"
                assert abs(evt["alpha_after"]-alpha)<1e-11
            assert check(x["end_state"]) and fail==m.TO and res==m.resolved
            endpoint=(old-alpha)/gamma
            correction=(lower-high)/gamma
            assert abs(fail-target*res-endpoint-correction)<1e-9
            rows.append((*key,seed,int(m.contracts),res,fail,old,alpha,hits_l,hits_u,endpoint,correction))
    out=OUTPUT/"analysis"
    out.mkdir(exist_ok=True,parents=True)
    log=pd.DataFrame(rows,columns=FIELDS+["contracts","settled","timeouts","start","end","lower_hits","upper_hits","endpoint","projection"])
    log.to_csv(out/"projection.csv",index=False,float_format="%.12g")
    tab=log.groupby(["target","W","calibration"])[["contracts","settled","timeouts","lower_hits","upper_hits","endpoint","projection"]].sum()
    for name in ("timeouts","endpoint","projection"):
        tab[name+"_pp"]=100*tab[name]/tab.settled
    print(tab.round(4).to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=B/"raw/risk")
    run(parser.parse_args().raw)

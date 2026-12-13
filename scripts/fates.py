"""Tier 7c. Reconcile every task, including tasks without any contract.

This is a paired descriptive analysis. Each arm induces its own contracts.
Comparisons condition on the three fitted actors, with resampling at the
test-seed level across both layouts. Robot time counts only actual bindings.
"""
from collections import defaultdict
import gzip
from seed_blocks import blocks
import json
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from records import OUTPUT, B, missions, seed_statistics

ARMS = ["FullStack","Static05","Static15"]
KEY = ["layout","seed","actor_seed"]
ENDING = ["first","recovered","unfinished","unbound"]
TIMEOUTS = {"assembly_timeout","presence_interruption_timeout","fence_timeout"}


def occupancy(event,proposal,offsets):
    assert event["join_ms"]==proposal["received_ms"]
    seconds=[]
    for robot,ms in event["join_ms"].items():
        end=event["end"]
        if proposal["f_robot_ms"] is not None:
            end=min(end,(proposal["f_robot_ms"]-offsets[int(robot)])/1000)
        assert ms/1000<=end+1.e-9
        seconds.append(end-ms/1000)
    return sum(seconds)


def read_events(path):
    rec=missions[(missions.tier=="7c") & missions.arm.isin(ARMS)].set_index(KEY+["arm"])
    assert rec.index.is_unique
    assert len(rec)==360 and rec.groupby(KEY).scenario_sha256.nunique().eq(1).all()
    assert rec.groupby(KEY).actor_sha256.nunique().eq(1).all()
    matched=set()
    for arm in ARMS:
        for fn in sorted(path.glob("*_"+arm+"_*.json.gz")):
            with gzip.open(fn,"rt") as fd:
                d=json.load(fd)
            c=d["cell"]
            assert c["arm"]==arm and c["tier"]=="7c" and c["W"]==8 and c["loss"]==.2
            key=tuple(c[k] for k in KEY)+(arm,)
            assert key in rec.index and key not in matched
            matched.add(key)
            row=rec.loc[key]
            assert d["scenario_sha256"]==row.scenario_sha256 and d["actor_sha256"]==row.actor_sha256
            assert len(d["task_done"])==12 and sum(d["task_done"])==row.C
            assert len(d["contracts"])==row.contracts and sum(d["task_timeouts"])==row.TO
            history=defaultdict(list)
            props={(p["coordinator"],p["epoch"]):p for p in d["proposals"]}
            assert len(props)==len(d["proposals"])
            for event in sorted(d["contracts"],key=lambda x:x["start"]):
                assert 0<=event["task"]<12 and event["end"]>=event["start"]
                history[event["task"]].append(event)
            for u,done in enumerate(d["task_done"]):
                events=history[u]
                reasons=[e["reason"] for e in events]
                assert all(e["end"]<=f["start"]+1e-8 for e,f in zip(events,events[1:]))
                assert all(r in TIMEOUTS for r in reasons[:-1])
                assert sum(r in TIMEOUTS for r in reasons)==d["task_timeouts"][u]
                assert not reasons or reasons[-1] in TIMEOUTS|{"completed","mission_horizon"}
                assert done==(reasons[-1:]==["completed"])
                result=("first" if len(events)==1 else "recovered") if done else ("unfinished" if events else "unbound")
                bound=[occupancy(e,props[e["coordinator"],e["epoch"]],d["robot_offsets_ms"]) for e in events]
                hit=sum(t for t,r in zip(bound,reasons) if r in TIMEOUTS)
                end=events[-1]["end"] if done else np.nan
                yield (*key,u,result,len(events),d["task_timeouts"][u],int(done),sum(bound),hit,end)
    assert matched==set(rec.index), ("missing executions",len(set(rec.index)-matched))


def run(path):
    pb=seed_statistics()
    metrics=["contracts","timeouts","C","bound_s","timeout_s"]
    rows=pd.DataFrame(read_events(path),columns=KEY+["arm","task","fate"]+metrics+["end_s"])
    assert rows.shape[0]==360*12
    idx=KEY+["arm"]
    sums=pd.crosstab([rows[k] for k in idx],rows.fate).reindex(columns=ENDING,fill_value=0)
    assert sums.sum(axis=1).eq(12).all()
    sums=sums.join(rows.groupby(idx)[metrics].sum())
    travel=missions[(missions.tier=="7c") & missions.arm.isin(ARMS)].set_index(idx).Dist
    sums=sums.join(travel)
    assert not sums.isna().any().any()
    assert (sums["first"]+sums.recovered).eq(sums.C).all()
    assert sums.groupby(level=["layout","seed","arm"]).size().eq(3).all()
    print(sums.groupby("arm").sum())
    print("Timeouts by terminal fate")
    print(rows.groupby(["arm","fate"]).timeouts.sum().unstack())
    print("Counts of matched final outcomes")
    per_task=rows.pivot(index=KEY+["task"],columns="arm",values="C")
    assert not per_task.isna().any().any()
    # The two layouts share each seed. Keep both in every resample.
    paired=sums.groupby(["layout","seed","arm"]).mean()
    results=[]
    for other in ARMS[1:]:
        diff=paired.xs(ARMS[0],level="arm")-paired.xs(other,level="arm")
        x,boot=blocks(diff)
        assert x.shape[0]==20
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for name,est,l,h in zip(diff.columns,diff.mean(),lo,hi):
            if name in ("C","timeouts","Dist","contracts"):
                old=pb.loc["7c","all","reference","FullStack",other,"TO" if name=="timeouts" else name]
                np.testing.assert_allclose([est,l,h],[old.delta,old.ci_low,old.ci_high],atol=1e-10,rtol=0)
            results.append([other,name,est,l,h])
        print(other,pd.crosstab(per_task.FullStack,per_task[other]).to_numpy().tolist())
    out=OUTPUT/"analysis"
    out.mkdir(parents=True,exist_ok=True)
    sums.to_csv(out/"fates.csv",float_format="%.10f")
    print("Mean cost per mission",sums.groupby("arm")[["bound_s","timeout_s","Dist","C"]].mean())
    per_actor=sums.groupby(["actor_seed","arm"]).mean()
    print("Completion differences by checkpoint",(per_actor.xs(ARMS[0],level="arm")-per_actor.xs(ARMS[1],level="arm")).C)
    dates=rows.pivot(index=KEY+["task"],columns="arm",values="end_s")[ARMS]
    dates.to_csv(out/"completion_times.csv",float_format="%.10f")
    paired_tasks=rows.pivot(index=KEY+["task"],columns="arm",values="fate")[ARMS]
    assert len(paired_tasks)==1440 and not paired_tasks.isna().any().any()
    paired_tasks.to_csv(out/"paired_tasks.csv")
    change=(dates.FullStack-dates.Static05).dropna()
    flipped=(paired_tasks.FullStack=="first") & (paired_tasks.Static05=="recovered")
    print("Earlier, later and simultaneous on joint successes",[(change<-1.e-8).sum(),(change>1.e-8).sum(),(abs(change)<=1.e-8).sum()])
    print("Recovered to first but later",((change>1.e-8) & flipped).sum())
    ci=pd.DataFrame(results,columns=["comparator","outcome","estimate","lo","hi"])
    print(ci.round(4).to_string(index=False))
    ci.to_csv(out/"fate_intervals.csv",index=False,float_format="%.10f")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=B/"raw/7c")
    run(parser.parse_args().raw)

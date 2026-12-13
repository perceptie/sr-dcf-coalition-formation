"""Audit deadline sampling and concurrent claims in the three coupled tests.

The recorded joint_start for a success begins the continuous service spell
that completed the task. max(arrivals) is the last of the individual first
arrivals. Their agreement lets us recognize delayed observations without
inferring a continuous crossing time from the discrete logs.
"""
from collections import Counter, defaultdict
import gzip
from itertools import combinations
import json
from math import ceil
from zipfile import ZipFile
import pandas as pd
from records import B, OUTPUT, missions

EPS=1.e-8
GROUP=["tier","arm"]
KEY=["tier","layout","seed","arm","actor_seed","loss","topology"]
TIMEOUTS={"assembly_timeout","presence_interruption_timeout","fence_timeout"}

def measurements(data):
    cell=data["cell"]
    n=Counter()
    late=[]
    tasks=defaultdict(list)
    hz=60 if cell["tier"]=="7c" else 4
    for contract in data["contracts"]:
        tasks[contract["task"]].append(contract)
        if contract["reason"]!="completed":
            continue
        cutoff=contract["start"]+cell["W"]
        t=contract["joint_start"]
        arrivals=max(contract["arrivals"].values())
        assert t>=arrivals-EPS
        n["completions"]+=1
        if t>cutoff+EPS:
            # Joint service can persist after the cutoff. This tests the
            # beginning of the uninterrupted spell, not completion time.
            assert abs(t-ceil(cutoff*hz-EPS)/hz)<EPS
            n["late_joint"]+=1
            n["late_first"]+=int(arrivals>cutoff+EPS)
            late.append(t-cutoff)
    for u,contracts in tasks.items():
        winners=[c for c in contracts if c["reason"]=="completed"]
        assert bool(winners)==bool(data["task_done"][u])
        n["duplicates"]+=max(0,len(winners)-1)
        overlap=any(max(a["start"],b["start"])<min(a["end"],b["end"])-EPS
                    for a,b in combinations(contracts,2))
        n["concurrent_jobs"]+=int(overlap)
        n["completed_and_aborted"]+=int(data["task_done"][u] and data["task_aborted"][u])
    m=data["metrics"]
    assert n["duplicates"]==m["duplicate_service"]
    assert n["completions"]-n["duplicates"]==m["C"]==sum(data["task_done"])
    assert len(data["contracts"])==m["contracts"]
    return [cell[k] for k in KEY]+[m["contracts"],n["completions"],n["late_joint"],
            n["late_first"],max(late,default=0.),n["concurrent_jobs"],n["duplicates"],
            n["completed_and_aborted"]]

def collect():
    for f in sorted((B/"raw/7c").glob("*.json.gz")):
        with gzip.open(f) as inp:
            yield measurements(json.load(inp))
    with ZipFile(B/"additional_runs.zip") as archive:
        for name in sorted(archive.namelist()):
            if name.startswith(("raw/7a/","raw/7b/","raw/7c/")):
                yield measurements(json.loads(gzip.decompress(archive.read(name))))

def run():
    cols=["contracts","completions","late_joint","late_first","maximum_lag_s","concurrent_jobs",
          "duplicates","completed_and_aborted"]
    table=pd.DataFrame(collect(),columns=KEY+cols).sort_values(KEY)
    original=missions[missions.tier.isin(["7a","7b","7c"])].set_index(KEY).sort_index()
    audited=table.set_index(KEY)
    assert len(original)==3920 and original.index.is_unique
    assert audited.index.equals(original.index)
    assert (audited.contracts==original.contracts).all()
    assert (audited.duplicates==original.duplicate_service).all()
    assert (audited.completions-audited.duplicates==original.C).all()
    summary=table.groupby(GROUP)[cols].agg({k:"max" if k=="maximum_lag_s" else "sum" for k in cols})
    print(summary.to_string())
    folder=OUTPUT/"analysis"
    folder.mkdir(parents=True,exist_ok=True)
    table.to_csv(folder/"observation.csv",index=False,float_format="%.10g")

if __name__=="__main__":
    run()

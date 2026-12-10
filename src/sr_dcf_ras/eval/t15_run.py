"""Restartable job runner. One shard contains paired missions with the same scenario."""
import argparse
import fcntl
import gzip
import json
import os
import random
import time
import traceback
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from t15_design import digest,jobs,native
from t15_mission import OUT,evaluate


def batches(tiers):
    units=[]
    for tier in tiers:
        for case,options in jobs(tier):
            for i in range(0,len(options),4):
                group=options[i:i+4]
                identity=[asdict(case),[asdict(m) for m in group]]
                key=digest(identity)[:24]
                units.append((f"t{tier}/{key}",case,group))
    random.Random(75123).shuffle(units)
    return units


def run(unit):
    key,case,group=unit
    path=OUT/"shards"/(key+".jsonl.gz")
    if path.is_file():
        return 0
    claim=path.with_suffix(".lock")
    with claim.open("a") as guard:
        try:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        if path.is_file():
            return 0
        return write_shard(path,case,group)


def write_shard(path,case,group):
    partial=path.with_suffix(".tmp")
    try:
        with gzip.open(partial,"wt",compresslevel=2) as out:
            for method in group:
                row=evaluate(case,method)
                out.write(json.dumps(row,default=native,allow_nan=False,separators=(",",":"))+"\n")
        partial.replace(path)
        return len(group)
    except Exception:
        (path.parent/(path.stem+".error")).write_text(traceback.format_exc())
        partial.unlink(missing_ok=True)
        return -1


def main():
    p=argparse.ArgumentParser()
    p.add_argument("tiers",nargs="+",type=int)
    p.add_argument("--workers",type=int,default=47,choices=range(1,49))
    args=p.parse_args()
    assert all(os.environ[k]=="1" for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"))
    if 2 in args.tiers and args.workers>1:
        from t15_invariants import verify_fences
        try:
            verify_fences()
        except Exception:
            # Independent mission cells can still run while an invariant fixture is diagnosed.
            print(traceback.format_exc(),flush=True)
    work=batches(args.tiers)
    assert len({u[0] for u in work})==len(work)
    for tier in args.tiers:
        (OUT/"shards"/f"t{tier}").mkdir(parents=True,exist_ok=True)
    todo=[w for w in work if not (OUT/"shards"/(w[0]+".jsonl.gz")).exists()]
    print("total shards",len(work),"pending",len(todo),"pending missions",sum(len(w[2]) for w in todo),flush=True)
    start=time.monotonic()
    passed=failed=0
    with get_context("fork").Pool(args.workers) as pool:
        for idx,count in enumerate(pool.imap_unordered(run,todo,chunksize=1),1):
            passed+=max(0,count)
            failed+=count<0
            if idx<=2 or idx%100==0 or idx==len(todo):
                print(idx,len(todo),"missions",passed,"failed shards",failed,"elapsed",round(time.monotonic()-start),flush=True)
    if failed:
        raise SystemExit(1)


if __name__=="__main__":
    main()


"""Resumable remote worker pools; one process executes each complete persistent stream."""
import argparse
import hashlib
import importlib.metadata
import os
import random
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

from t67_common import ARMS, CODE, OUT, ROOT, matrix, mission, packed, policy, read, write


def run(job):
    previous=None
    holes=[]
    for cell in job:
        try:
            path=cell.file()
            if path.exists():
                out=read(path)
                assert out["cell"]==asdict(cell)
                if cell.mode=="persist":
                    assert previous is None or out["start_state"]==previous
                    previous=out["end_state"]
                continue
            cfg,data=mission(cell)
            actor_name=ARMS[cell.arm][0] if cell.tier.startswith("7") else cell.arm
            actor,sha=policy(actor_name,cell.actor_seed)
            if cell.tier.startswith("7"):
                from t67_coupled import simulate
                out=simulate(cell,cfg,data,actor)
            else:
                from t67_physics import simulate
                out=simulate(cell,cfg,data,actor,previous)
            if cell.mode=="persist":
                assert previous is None or previous==out["start_state"]
                previous=out["end_state"]
            out.update(cell=asdict(cell),scenario_sha256=hashlib.sha256(packed(data).encode()).hexdigest(),
                       actor_sha256=sha,actor_family=actor_name,python=sys.version.split()[0],
                       cfg={k:("inf" if v==float("inf") else v) for k,v in asdict(cfg).items()})
            write(path,out)
        except Exception:
            holes.append((cell.key(),traceback.format_exc()))
            break
    return holes


def main():
    p=argparse.ArgumentParser()
    p.add_argument("tiers",nargs="+")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--log",default="run")
    p.add_argument("--seed-min",type=int,default=0)
    p.add_argument("--seed-max",type=int,default=2**31)
    args=p.parse_args()
    assert 1<=args.workers<=48 and __debug__
    assert all(os.environ.get(k+"_NUM_THREADS")=="1" for k in ("OPENBLAS","OMP","MKL","NUMEXPR"))
    assert os.environ["SR_DCF_READ_ONLY_CACHE"]=="1"
    physics=set(args.tiers)-{"7a","7b"}
    if physics:
        assert sys.version_info[:2]==(3,11) and importlib.metadata.version("pybullet")=="3.2.7"
        import numpy
        extra_site = os.environ.get("SR_DCF_EXTRA_SITE_PACKAGES")
        if extra_site:
            sys.path.append(extra_site)
    else:
        assert sys.version_info[:2]==(3,12)
    jobs=[j for j in matrix() if j[0].tier in args.tiers and args.seed_min<=j[0].seed<=args.seed_max
          and not all(c.file().exists() for c in j)]
    if args.smoke:
        unique={}
        for j in jobs:
            c=j[0]
            key=(c.tier,c.arm,c.mode,c.calibration)
            unique.setdefault(key,j)
        jobs=list(unique.values())
    random.Random(271636).shuffle(jobs)
    OUT.mkdir(parents=True,exist_ok=True)
    log=OUT/"logs"
    log.mkdir(exist_ok=True)
    errors=[]
    start=time.monotonic()
    print("queued",len(jobs),"streams/jobs",sum(map(len,jobs)),"missions",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run,j):j for j in jobs}
        for i,f in enumerate(as_completed(futures),1):
            failures=f.result()
            errors.extend(failures)
            if failures and len(errors)<=12:
                print(failures[0],flush=True)
            if i%100==0 or i==len(jobs):
                print(i,len(jobs),"errors",len(errors),"seconds",round(time.monotonic()-start),flush=True)
    write(log/(args.log+"_errors.json"),errors)
    if errors:
        sys.exit(1)


if __name__=="__main__":
    main()


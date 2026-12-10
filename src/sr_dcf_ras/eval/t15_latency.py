"""Paired frozen-graph latency. Alternate execution order and rotate the three checkpoints."""
import json
import os
import platform
import time
from pathlib import Path
import numpy as np
from sr_dcf_ras.baselines.policies import RollingMILP
from sr_dcf_ras.env.mrta_env import Config,Env
from sr_dcf_ras.env.observations import observation
from sr_dcf_ras.models.numpy_actor import NumpyActor
from t15_design import SEEDS,digest
from t15_mission import OUT,ROOT,policy


def measure(n,m,size):
    cfg=Config(n=n,m=m,size=size,layout="rooms",arrivals="static_discovery",window=8,buffer=1.)
    env=Env(cfg,8201)
    env.prepare()
    _,graph=observation(env,0)
    assert (len(graph["r"]),len(graph["t"]))==(n,m)
    free=np.arange(n)
    solver=RollingMILP()
    actors=[]
    checks=[]
    for seed in SEEDS:
        baseline,sha=policy("sr_dcf",seed)
        fused=NumpyActor(ROOT/"models"/"sr_dcf"/str(seed)/"best_actor.npz",paired_self=True)
        x,y=baseline.actor(graph),fused(graph)
        err=float(np.max(np.abs(x-y)))
        assert err<1e-5 and x.argmax()==y.argmax()
        assert sum(t.size for t in fused.w.values())==110222
        actors.append(fused)
        checks.append(dict(seed=seed,sha256=sha,logit_error=err))
    trials=[]
    loads=[os.getloadavg()]
    for j in range(-6,200):
        which=j%3
        order=("actor","milp") if j%2 else ("milp","actor")
        times={}
        for operation in order:
            t=time.perf_counter_ns()
            if operation=="actor":
                actors[which](graph)
            else:
                solver.joint(env,free)
            times[operation]=(time.perf_counter_ns()-t)/1e6
        if j>=0:
            trials.append(dict(trial=j,seed=SEEDS[which],first=order[0],actor_ms=times["actor"],milp_ms=times["milp"]))
    loads.append(os.getloadavg())
    stats={}
    for col in ("actor_ms","milp_ms"):
        values=[r[col] for r in trials]
        stats[col]=dict(median=float(np.median(values)),p95=float(np.quantile(values,.95)),max=max(values))
    return dict(n=n,m=m,size=size,test_seed=8201,scenario_sha256=digest(env.data),graph_sha256=digest(graph),
                load=loads,checkpoints=checks,trials=trials,stats=stats)


if __name__=="__main__":
    result=dict(python=platform.python_version(),numpy=np.__version__,cpu_affinity=sorted(os.sched_getaffinity(0)),
                node=platform.node(),graphs=[])
    for n,m,size in ((8,12,16),(16,24,32),(32,48,32),(64,96,48)):
        result["graphs"].append(measure(n,m,size))
        tmp=OUT/"latency.partial"
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(n,m,result["graphs"][-1]["stats"],flush=True)
    tmp.replace(OUT/"latency.json")


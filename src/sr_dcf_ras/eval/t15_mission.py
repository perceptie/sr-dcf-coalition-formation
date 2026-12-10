"""Kinematic missions and raw read-only instrumentation for the gap autopsy."""
from functools import lru_cache
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from sr_dcf_ras.baselines.policies import Learned, RULES
from sr_dcf_ras.env.mrta_env import Env
from sr_dcf_ras.models.numpy_actor import NumpyActor
from t15_design import inputs

ROOT=Path.cwd()
OUT=ROOT/"eval_runs"/"tiers_1_5"


@lru_cache(None)
def policy(family,seed):
    if not seed:
        return RULES[family](),None
    folder=ROOT/"models"/family/str(seed)
    cfg=json.loads((folder/"config.json").read_bytes())
    assert (cfg["family"],cfg["seed"])==(family,seed)
    path=folder/"best_actor.npz"
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert f"{sha}  {family}/{seed}/best_actor.npz" in (ROOT/"models"/"SHA256SUMS").read_text().splitlines()
    actor=NumpyActor(path)
    assert actor.kind==cfg["kind"]
    return Learned(actor,kind=cfg["kind"],ablation=cfg["ablation"]),sha


class GapEnv(Env):
    def __init__(self,*args):
        super().__init__(*args)
        self.trip=np.full(self.n,-1,int)
        self.moved=np.zeros(self.n,bool)
        self.abandoned=0
        self.first_bid=[None]*self.m
        self.first_award=[None]*self.m

    def finish_decision(self,agent,old,free):
        for u in np.unique(self.stage[free]):
            if u>=0 and self.first_bid[u] is None:
                self.first_bid[u]=self.t
        super().finish_decision(agent,old,free)

    def bind(self,u,team):
        super().bind(u,team)
        if self.first_award[u] is None:
            self.first_award[u]=self.t

    def advance(self,agent):
        target=np.where(self.lock<0,self.stage,-1)
        changed=target!=self.trip
        self.abandoned+=int(np.sum(changed & (self.trip>=0) & self.moved & (self.lock!=self.trip)))
        self.moved[changed]=False
        self.trip=target
        pos=self.pos.copy()
        value=super().advance(agent)
        self.moved|=(target>=0)&(np.linalg.norm(self.pos-pos,axis=1)>1e-10)
        return value


def kinematic(case,method,cfg,data,agent):
    gap=method.family in ("sr_dcf","RollingMILP") and (
        case.suite=="B" or case.suite=="A" and case.scarce and case.mode=="AT")
    env=(GapEnv if gap else Env)(cfg,case.seed,data)
    env.dag_enabled=method.family!="no_dag_feat"
    while env.t<cfg.horizon and not env.done.all():
        env.step(agent)
    r=env.metrics()
    if gap:
        early=(env.deadline<cfg.horizon) & ~env.done
        r.update(abandoned_trips=env.abandoned,active_staging_trips=int(np.sum((env.trip>=0)&env.moved)),
                 early_expirations=int(early.sum()),expired_never_awarded=int(np.sum(early & ~env.awarded)),
                 expired_after_award=int(np.sum(early & env.awarded)),expired_never_bid=sum(env.first_bid[u] is None for u in np.flatnonzero(early)),
                 expiry_events=[dict(task=int(u),deadline=env.deadline[u],first_bid=env.first_bid[u],first_award=env.first_award[u]) for u in np.flatnonzero(early)])
    if case.tier==4:
        length={"chain3":3,"forkjoin":3,"chain4":4,"chain5":5,"diamond":4}[case.suite]
        # At the terminal instant, propagate actual upstream failures, not ordinary cutoff.
        # The last decision at H-1 already ran workflow.refresh(). A timeout on the last substep may be new.
        failed=env.aborted.copy()
        for u in env.workflow.children:
            if any(failed[parent] for parent in env.workflow.parents[u]):
                failed[u]=True
        r.update(groups_completed=int(env.done.reshape(-1,length).all(1).sum()),
                 permanently_locked=int(np.sum(failed & (env.task_timeouts==0))),
                 groups_total=cfg.m//length)
    if method.family=="RollingMILP":
        for key in ("milp_deadlines","milp_solves","milp_improved","milp_wall_overruns","milp_cbc_wait_timeouts","milp_max_ms"):
            r[key]=getattr(env,key,0)
    return r


def evaluate(case,method):
    start=time.monotonic()
    cfg,data,scenario_sha=inputs(case)
    agent,sha=policy(method.family,method.seed)
    if case.tier==3:
        from t15_risk import risk_mission
        metrics=risk_mission(case,method,cfg,data,agent)
    elif case.tier==2 and method.setting!="oracle":
        from t15_wireless import radio_mission
        metrics=radio_mission(case,method,cfg,data,agent)
    else:
        metrics=kinematic(case,method,cfg,data,agent)
    assert metrics["completed"]+metrics["never_awarded"]+metrics["attempted_unfinished"]==case.m
    return dict(case=asdict(case),method=asdict(method),scenario_sha256=scenario_sha,
                checkpoint_sha256=sha,metrics=metrics,wall_seconds=time.monotonic()-start)


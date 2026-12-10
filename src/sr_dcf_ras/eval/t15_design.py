"""Manifest for paired unified-model evaluation. Every experiment uses a test-seed cluster."""
from dataclasses import asdict, dataclass, replace
from itertools import product
from functools import lru_cache
import hashlib
import json
import numpy as np

from sr_dcf_ras.env.mrta_env import Config, mission_buffer, scenario

SEEDS = (730101, 730202, 730303)
MAPS = ("rooms", "aisles", "warehouse", "multi_room")
PAIR = ("rooms", "warehouse")
ABLATIONS = ("no_staging","no_gate","no_edge","no_intention","no_revision","no_dag_feat")
LEARNED = ("sr_dcf","hetero_mrta",*ABLATIONS,"fault_aware")
RULES = ("NativeAuction","ScreenedEuc","ScreenedAStar","ScreenedPatrol","PCFARev",
         "GreedyStaged","IntentionGreedyStaged","RollingMILP")
SCALES = ((8,12,16,120),(16,24,32,140),(32,50,32,140),(64,100,48,160),(128,200,64,180))
REGIMES = ("C2-0","C2-15","C2-30","NS-1","NS-2","Strict-30","NS-2-Strict")


@dataclass(frozen=True)
class Case:
    tier: int
    suite: str
    layout: str
    seed: int
    window: int = 8
    mode: str = "BT"
    scarce: bool = False
    n: int = 8
    m: int = 12
    size: int = 16
    horizon: int = 120
    loss: float = 0.
    radius: int = 0
    strict: bool = False
    wall: float = 0.
    collision: float = 0.
    skew: int = 0
    guarded: bool = True


@dataclass(frozen=True)
class Method:
    family: str
    seed: int
    setting: str = "oracle"


def methods(families, setting="oracle"):
    return tuple(Method(f, seed, setting) for f in families
                 for seed in (SEEDS if f in LEARNED else (0,)))


def jobs(tier):
    if tier == 1:
        names = (*RULES,*LEARNED[:-1])
        for seed,layout,w,mode,sc in product(range(4001,4021),MAPS,(8,16),("AT","BT"),(True,False)):
            yield Case(1,"A",layout,seed,w,mode,sc,m=24 if sc else 12), methods(names)
        for seed,layout in product(range(5001,5031),MAPS[2:]):
            yield Case(1,"B",layout,seed,mode="AT",scarce=True,m=24), methods(names)
        for seed,layout,p in product(range(6001,6021),PAIR,(0.,.2,.4)):
            yield Case(1,"C1",layout,seed,m=20,loss=p,radius=8), methods(n for n in names if n!="RollingMILP")
    if tier == 2:
        for seed,layout,p in product(range(6001,6021),PAIR,(0.,.2,.4,.6)):
            base=Case(2,"C1-extended",layout,seed,m=20,loss=p,radius=8)
            sr = tuple(m for setting in ("oracle","p2p","half_p2p","eager-base","qf1","qf")
                       for m in methods(("sr_dcf",),setting))
            controls = (*methods(("IntentionGreedyStaged","PCFARev"),"qf"),
                        *methods(("hetero_mrta",),"p2p"),*methods(("hetero_mrta",),"eager-base"),
                        *methods(("NativeAuction",),"p2p"))
            yield base, (*sr,*controls)
            yield replace(base,suite="matched"), (*methods(("sr_dcf",),"qf"),*methods(("sr_dcf",),"eager"))
            if p == .4:
                yield replace(base,radius=6), sr
                for delta,guard in product((50,100),(False,True)):
                    yield replace(base,suite="clock",skew=delta,guarded=guard), methods(("sr_dcf",),"qf")
            if p < .6:
                radio = tuple(m for s in ("qf","p2p","eager") for m in methods(("sr_dcf",),s))
                for prob in (.15,.30):
                    yield replace(base,suite="MAC",collision=prob), (*radio,*methods(("PCFARev",),"qf"))
                for prob in (.25,.50):
                    yield replace(base,suite="NLOS",wall=prob), radio
    if tier == 3:
        for reg in REGIMES:
            length=15 if reg.startswith("NS") else 20
            static=("static-0.5","static-1.5","static-3.5","member","closed")
            team=tuple(f"team-{score}-{alpha}-{aci}" for score,alpha,aci in
                       product(("add","mult"),("0.05","0.10"),("tight","legacy")))
            settings=(*static,*team)
            if reg=="NS-2-Strict":
                settings+=("phase1","phase2")
            policies=tuple(m for s in settings for m in methods(("sr_dcf",),s))
            policies+=tuple(m for s in ("team-add-0.10-tight","closed") for m in methods(("fault_aware",),s))
            for seed,layout in product(range(7001,7001+length),PAIR):
                yield Case(3,reg,layout,seed,mode="AT",scarce=True,m=20,strict="Strict" in reg), policies
    if tier == 4:
        policies=methods(("sr_dcf","no_dag_feat","hetero_mrta","PCFARev","ScreenedPatrol","IntentionGreedyStaged","RollingMILP"))
        for (top,m),seed,layout,strict in product((("chain3",18),("forkjoin",18),("chain4",16),("chain5",20),("diamond",16)),
                                                   range(98001,98021),PAIR,(False,True)):
            yield Case(4,top,layout,seed,mode="AT",scarce=True,m=m,strict=strict),policies
    if tier == 5:
        for i,(n,m,size,h) in enumerate(SCALES,1):
            for seed,layout in product(range(8001,8011),PAIR):
                base=Case(5,f"S{i}",layout,seed,n=n,m=m,size=size,horizon=h,radius=16)
                yield base,methods(("sr_dcf","hetero_mrta","PCFARev","IntentionGreedyStaged","RollingMILP"))
                if i in (2,3,4):
                    for strict in (False,True):
                        yield replace(base,suite=f"S{i}-AT",m=2*n,mode="AT",scarce=True,strict=strict),methods(
                            ("sr_dcf","no_dag_feat","hetero_mrta","PCFARev","IntentionGreedyStaged"))


def hard_scale(data,seed):
    # Established hard-AT design. A quarter of robots carry the scarce skill.
    cap=np.array(data["caps"])
    n,k=cap.shape
    rng=np.random.default_rng(seed+310003)
    rare=np.sort(rng.choice(n,n//4,replace=False))
    cap[:,-1]=0
    cap[rare,-1]=1
    for i in np.flatnonzero(cap.sum(1)==0):
        cap[i,i%(k-1)]=1
    data["caps"]=cap.tolist()
    for idx,task in enumerate(data["tasks"]):
        force=0 if idx%4==3 else (2 if idx%8 in (0,2,5) else 1)
        team_size=int(rng.integers(2,5))
        carriers=rng.choice(rare,force,replace=False)
        others=rng.choice(np.setdiff1d(np.arange(n),carriers),team_size-force,replace=False)
        total=cap[np.r_[carriers,others]].sum(0)
        available=np.flatnonzero(total)
        use=rng.choice(available,int(rng.integers(min(2,len(available)),len(available)+1)),replace=False)
        req=np.zeros(k,int)
        for j in use:
            req[j]=rng.integers(1,min(2,total[j])+1)
        req[-1]=max(req[-1],force)
        assert np.all(req<=total)
        task.update(requirement=req.tolist(),reward=float(20+5*req.sum()))


def native(x):
    if isinstance(x,np.ndarray):
        return x.tolist()
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"),default=native).encode()).hexdigest()


@lru_cache(16)
def inputs(case):
    c=case
    topo={"chain3":"chain","forkjoin":"join","chain4":"chain4","chain5":"chain5"}.get(c.suite,"flat")
    cfg=Config(layout=c.layout,window=c.window,n=c.n,m=c.m,size=c.size,horizon=c.horizon,
               mode=c.mode,scarce=c.scarce,topology=topo,buffer=.5 if c.suite=="A" else mission_buffer(c.window),
               arrivals="dynamic_bernoulli" if c.suite=="B" else "wave",
               max_task_timeouts=1 if c.strict else None,comm_radius=c.radius or float("inf"),
               view_radius=(8 if c.tier==2 else c.radius) or float("inf"),packet_loss=c.loss,
               drop_prob={"C2-15":.15,"C2-30":.30,"Strict-30":.30}.get(c.suite,0.))
    data=scenario(cfg,c.seed)
    if c.suite=="B":
        for t in data["tasks"]:
            t["deadline"]=t["release"]+38.
    if c.suite=="diamond":
        for t in data["tasks"]:
            i=t["id"]
            offset=i-i%4
            t.update(parents=[offset+j for j in ((),(0,),(0,),(1,2))[i%4]],release=0)
        assert len(data["tasks"])==16 and sum(len(t["parents"]) for t in data["tasks"])==16
    if c.tier==5 and c.scarce:
        hard_scale(data,c.seed)
    return cfg,data,digest(data)


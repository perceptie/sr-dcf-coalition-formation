"""Tier 6–7 frozen mission matrix, paths, artifact serialization and actor loading."""
import gzip
import hashlib
import itertools
import json
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from sr_dcf_ras.baselines.policies import RULES, Learned
from sr_dcf_ras.env.mrta_env import Config, scenario
from sr_dcf_ras.models.numpy_actor import NumpyActor

ROOT = Path(os.environ.get("T67_PROJECT", Path.cwd()))
OUT = ROOT / "eval_runs/tiers_6_7"
CODE = ROOT / "eval_t67_code"
SEEDS = (730101, 730202, 730303)
TRAINED = ("sr_dcf", "hetero_mrta", "no_staging")
MAPS = ("rooms", "aisles", "warehouse", "multi_room")
SIX_A = ("NativeAuction", "ScreenedEuc", "ScreenedAStar", "ScreenedPatrol",
         "PCFARev", "GreedyStaged", "IntentionGreedyStaged", "RollingMILP", *TRAINED)
SIX_B = ("ScreenedAStar", "ScreenedPatrol", "PCFARev", "IntentionGreedyStaged",
         "RollingMILP", "hetero_mrta", "sr_dcf")
# The primary target of the coupled stack is alpha*=0.10.
ARMS = {
    "FullStack": ("sr_dcf", "qf", None),
    "P2P": ("sr_dcf", "p2p", None),
    "Eager": ("sr_dcf", "eager", None),
    "Static05": ("sr_dcf", "qf", .5),
    "Static15": ("sr_dcf", "qf", 1.5),
    "Intention": ("IntentionGreedyStaged", "qf", None),
    "PCFARev": ("PCFARev", "qf", .5),
    "Hetero": ("hetero_mrta", "qf", .5),
}


@dataclass(frozen=True)
class Cell:
    tier: str
    layout: str
    seed: int
    arm: str
    actor_seed: int = 0
    W: int = 8
    delta: float = .5
    loss: float = 0.
    topology: str = "flat"
    target: float = .1
    calibration: str = "tight"
    mode: str = "reset"

    def key(self):
        return "_".join(map(str, asdict(self).values()))

    def file(self):
        return OUT / "raw" / self.tier / (self.key() + ".json.gz")


def actor_seeds(name):
    return SEEDS if name in TRAINED else (0,)


def matrix():
    jobs = []
    for tier, maps, windows, seeds, arms in (
        ("6a", MAPS[:2], (8, 16), range(211, 221), SIX_A),
        ("6b", MAPS, (8,), range(301, 321), SIX_B),
    ):
        for layout, w, seed, arm in itertools.product(maps, windows, seeds, arms):
            jobs.extend([Cell(tier, layout, seed, arm, s, W=w)] for s in actor_seeds(arm))
    for layout, w, seed, s, d in itertools.product(MAPS[:2], (8, 16), range(211,221), SEEDS, np.arange(8)/2):
        jobs.append([Cell("sweep", layout, seed, "sr_dcf", s, W=w, delta=float(d))])
    for layout, w, s, target, cal, mode in itertools.product(
            MAPS[:2], (8, 16), SEEDS, (.05,.10), ("tight","legacy"), ("reset","persist")):
        stream = [Cell("risk", layout, seed, "sr_dcf", s, W=w, target=target,
                       calibration=cal, mode=mode) for seed in range(211,221)]
        jobs.extend([stream] if mode == "persist" else [[x] for x in stream])
    for tier, maps, seeds, losses, topologies in (
        ("7a", ("rooms","warehouse"), range(7201,7216), (0.,.2,.4), ("flat",)),
        ("7b", ("rooms","warehouse"), range(8201,8221), (.2,), ("chain","join")),
        ("7c", ("rooms","aisles"), range(211,231), (.2,), ("flat",)),
    ):
        for layout, seed, loss, topo, arm in itertools.product(maps,seeds,losses,topologies,ARMS):
            if (arm == "Static15" and tier == "7b") or (arm == "PCFARev" and tier == "7c"):
                continue
            for s in actor_seeds(ARMS[arm][0]):
                jobs.append([Cell(tier,layout,seed,arm,s,loss=loss,topology=topo)])
    return jobs


def native(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def packed(x):
    return json.dumps(x, sort_keys=True, default=native, allow_nan=False, separators=(",",":"))


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp=path.with_suffix(".partial")
    payload=packed(obj).encode()
    tmp.write_bytes(gzip.compress(payload, compresslevel=2, mtime=0) if path.suffix==".gz" else payload+b"\n")
    tmp.replace(path)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())


@lru_cache(None)
def policy(name, seed):
    if name not in TRAINED:
        return RULES[name](), None
    path=ROOT / "models" / name / str(seed) / "best_actor.npz"
    actor=NumpyActor(path)
    return Learned(actor,kind=actor.kind,ablation=name if name=="no_staging" else "none"), sha_file(path)


def mission(cell):
    m = {"6b":16, "7a":20, "7b":18}.get(cell.tier,12)
    coupled=cell.tier.startswith("7")
    scarce=cell.tier in ("7a","7b")
    cfg=Config(layout=cell.layout,n=8,m=m,window=cell.W,topology=cell.topology,
               buffer=cell.delta,comm_radius=8. if coupled else float("inf"),
               view_radius=8. if coupled else float("inf"), packet_loss=cell.loss,
               max_task_timeouts=1 if cell.tier=="7b" else None,
               mode="AT" if scarce else "BT",scarce=scarce)
    if cell.tier in ("6a","sweep","risk"):
        data=read(CODE / "inputs" / f"input_{cell.layout}_{cell.seed}.json")
    else:
        data=scenario(cfg,cell.seed)
    assert len(data["tasks"])==cfg.m and data["layout"]==cfg.layout
    return cfg,data


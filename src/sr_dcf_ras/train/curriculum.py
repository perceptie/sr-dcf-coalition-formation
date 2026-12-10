"""Pre-registered, seed-disjoint 1,080-scenario streams and fixed validation."""
from dataclasses import replace
from functools import lru_cache

import numpy as np

from ..env.mrta_env import Config

SEEDS = (730101, 730202, 730303)
FAMILIES = ("sr_dcf","hetero_mrta","no_staging","no_gate","no_edge","no_intention",
            "no_revision","no_dag_feat","fault_aware")
MAPS = ("open","rooms","aisles")
SCENARIOS = 180*6
VALIDATION_BASE = 1820000


def seed_base(seed):
    return 1730000 + 20000*SEEDS.index(seed)


@lru_cache(None)
def stream(seed):
    """Exact stratum counts, random ordering and independent draws within strata."""
    rng = np.random.default_rng([seed, 931])
    strata = np.array(["wave"]*351 + ["dynamic_bernoulli"]*351 + ["chain"]*189 + ["join"]*189)
    rng.shuffle(strata)
    flat = np.flatnonzero(np.isin(strata, ["wave","dynamic_bernoulli"]))
    dag = np.flatnonzero(np.isin(strata, ["chain","join"]))
    return (strata, frozenset(rng.choice(flat,211,replace=False)),
            frozenset(rng.choice(dag,284,replace=False)), frozenset(rng.choice(dag,189,replace=False)),
            frozenset(rng.choice(SCENARIOS,378,replace=False)))


def config(scenario_seed, kind, partial, scarce_at, strict, layout=None):
    rng = np.random.default_rng(scenario_seed)
    dag = kind in ("chain","join")
    n = int(rng.integers(6,15))
    m = int(rng.choice((12,18,24)) if dag else rng.integers(10,29))
    window = int(rng.integers(6,17))
    scarce = scarce_at if dag else bool(rng.integers(2))
    view = float(rng.uniform(7,11)) if partial else np.inf
    mode = "AT" if dag and scarce_at else str(rng.choice(("AT","BT")))
    lifetime = None
    if not dag and rng.random() < .3:
        lifetime = ((28,55),(38,38))[int(rng.integers(2))]
    return Config(n=n, m=m, layout=layout or str(rng.choice(MAPS)), window=window, scarce=scarce,
                  mode=mode, buffer=.5, topology=kind if dag else "flat",
                  arrivals="wave" if dag else kind, view_radius=view, comm_radius=view,
                  packet_loss=float(rng.uniform(0,.25)) if partial else 0.,
                  congestion=float(rng.uniform(.05,.25)), lifetime=lifetime,
                  max_task_timeouts=1 if strict else None)


def training_case(seed, index):
    if not 0 <= index < SCENARIOS:
        raise ValueError("training index outside registered stream")
    strata, partial, scarce_at, strict, faults = stream(seed)
    mission = seed_base(seed) + index
    cfg = config(mission, str(strata[index]), index in partial, index in scarce_at, index in strict)
    fault = None
    if index in faults:
        rng = np.random.default_rng([mission,71123])
        fault = (int(rng.integers(20,46)), tuple(map(int,rng.choice(cfg.n,2,replace=False))))
    return mission, cfg, fault


def validation_cases():
    for i in range(36):
        reg = ("wave","dynamic_bernoulli","partial","chain","join","wave")[i//3 % 6]
        env = config(VALIDATION_BASE+i, "wave" if reg=="partial" else reg, reg=="partial",
                     i%4!=0, reg in ("chain","join") and bool(i%2), MAPS[i%3])
        yield VALIDATION_BASE+i, env, None

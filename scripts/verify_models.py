"""Check public training logs and actor exports without any optimizer checkpoint.

Optional --replay re-evaluates the selected actors on the 36 validation
missions each. --parity uses the released state arrays in both inference
implementations. It requires CPU PyTorch.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from sr_dcf_ras.train.curriculum import FAMILIES, SEEDS, validation_cases
from sr_dcf_ras.train.verify import verify
from sr_dcf_ras.train.rollout import episode
from sr_dcf_ras.models.numpy_actor import NumpyActor


def repeat(job):
    result = episode(job)
    return (result["seed"], result["tasks"], result["metrics"]["completed"], result["mission_return"])


def parity(path,kind):
    import torch
    from sr_dcf_ras.models.parity import compare
    from sr_dcf_ras.models.sr_dcf_net import Actor
    model = Actor(kind)
    with np.load(path,allow_pickle=False) as source:
        assert str(source["kind"])==kind
        model.load_state_dict({k:torch.from_numpy(source[k]) for k in source.files if k!="kind"},strict=True)
    return compare(model,path)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay",action="store_true")
    ap.add_argument("--parity",action="store_true")
    ap.add_argument("--workers",type=int,default=2)
    args=ap.parse_args()
    base=ROOT/"models"
    for line in (base/"SHA256SUMS").read_text().splitlines():
        h,key=line.split(None,1)
        assert sha256((base/key).read_bytes()).hexdigest()==h,key
    tests, refs, reports, discrepancies = [], [], [], []
    for family,seed in product(FAMILIES,SEEDS):
        folder=base/family/str(seed)
        rec=verify(folder,family,seed,parity=False)
        reports.append(rec)
        cfg=json.loads((folder/"config.json").read_text())
        for file in ("best_actor.npz","final_actor.npz"):
            path=folder/file
            impl=NumpyActor(path)
            assert impl.kind==cfg["kind"] and all(np.isfinite(v).all() for v in impl.w.values())
            assert sum(v.size for v in impl.w.values())==cfg["actor_parameters"]
            if args.parity:
                discrepancies.append(parity(path,cfg["kind"]))
        if args.replay:
            history=map(json.loads,(folder/"validation.jsonl").read_text().splitlines())
            expected=next(row["rows"] for row in history if row["update"]==rec["best_update"])
            for row,(s,mission,fault) in zip(expected,validation_cases(),strict=True):
                assert row["seed"]==s
                tests.append((str(folder/"best_actor.npz"),rec["best_update"],s,mission,
                              cfg["ablation"],False,0,family,fault))
                refs.append((family,seed,(s,row["tasks"],row["completed"],row["mission_return"])))
    print("Training histories and finite arrays:",len(reports),"runs,",len(reports)*2,"actors",flush=True)
    if args.parity:
        print("Current backends, max absolute PyTorch vs NumPy logit error",max(discrepancies),flush=True)
    if not args.replay:
        return
    assert len(tests)==27*36
    n=equal=counts=0
    errors=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool:
        for actual,(family,seed,expected) in zip(pool.map(repeat,tests,chunksize=3),refs,strict=True):
            n+=1
            equal+=int(actual==expected)
            counts+=int(actual[:3]==expected[:3])
            errors.append(abs(actual[-1]-expected[-1]))
            if actual[:3]!=expected[:3] or errors[-1]>1e-9:
                print(f"Replay difference {family} {seed}: archived {expected}, local {actual}",flush=True)
    print("Greedy validation replays",n,"| counts matched",counts,"| exact rows",equal,
          "| max absolute return difference",max(errors),flush=True)
    if counts!=n or max(errors)>1e-9:
        raise RuntimeError("Validation replay differs from archived training log")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without Python -O")
    main()

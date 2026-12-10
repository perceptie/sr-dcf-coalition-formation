"""Independently verify training records, PyTorch checkpoint exports and SHA-256."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from .curriculum import FAMILIES, SEEDS, seed_base, validation_cases

FILES = ("best_actor.npz","final_actor.npz","checkpoint.pt","config.json",
         "curve.jsonl","validation.jsonl","finished.json")


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def verify(folder, family, seed, parity=True):
    cfg,end = [json.loads((folder/p).read_text()) for p in ("config.json","finished.json")]
    assert (cfg["family"],cfg["seed"],cfg["updates"])==(family,seed,180)
    assert cfg["initialization"]=="from_scratch" and cfg["scenario_base"]==seed_base(seed)
    assert cfg["actor_health"] == (family=="fault_aware")
    assert (end["updates"],end["episodes"])==(180,4320)
    curve,val = [read_rows(folder/p) for p in ("curve.jsonl","validation.jsonl")]
    assert [r["update"] for r in curve]==list(range(1,181))
    assert [r["update"] for r in val]==list(range(0,181,15))
    missions=list(itertools.chain.from_iterable(r["scenario_seeds"] for r in curve))
    assert missions==list(range(seed_base(seed),seed_base(seed)+1080))
    assert sum(r["episodes"] for r in curve)==4320
    assert sum(r["fault_episodes"] for r in curve)==(1512 if cfg["actor_health"] else 0)
    for row in curve:
        assert all(np.isfinite(row[k]) for k in ("kl","policy_loss","value_loss","entropy","clip_fraction"))
        assert row["decisions"]>0 and 1<=row["epochs_run"]<=2
    for row in val:
        assert [v["seed"] for v in row["rows"]]==[s for s,_,_ in validation_cases()]
        assert all(0<=v["completed"]<=v["tasks"] for v in row["rows"])
        assert abs(row["rate"]-np.mean([v["completed"]/v["tasks"] for v in row["rows"]]))<1e-12
        assert abs(row["mean_return"]-np.mean([v["mission_return"] for v in row["rows"]]))<1e-9
    best=max(val,key=lambda r:(r["rate"],r["mean_return"],-r["update"]))
    assert end["best_update"]==best["update"]
    assert max(end["best_parity"],end["final_parity"])<1e-5
    if parity:
        import torch
        from ..models.parity import compare
        from ..models.sr_dcf_net import Actor
        ck = torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=False)
        assert ck["update"]==180 and ck["curve"]==curve and ck["validation"]==val
        actor=Actor(cfg["kind"])
        for name,key in (("best_actor","best_actor"),("final_actor","actor")):
            path=folder/(name+".npz")
            actor.load_state_dict(ck[key])
            with np.load(path,allow_pickle=False) as archive:
                assert str(archive["kind"])==actor.kind
                assert all(np.array_equal(v.numpy(),archive[k]) for k,v in actor.state_dict().items())
            compare(actor,path)
    return dict(family=family,seed=seed,initial=val[0]["rate"],final=val[-1]["rate"],
                final_return=val[-1]["mean_return"],best=best["rate"],best_update=best["update"],
                best_return=best["mean_return"],best_error=end["best_parity"],final_error=end["final_parity"],
                wall_s=end["wall_s"],max_kl=max(r["kl"] for r in curve))


def inspect(root, parity=True):
    summary=[]
    hashes=[]
    for family,seed in itertools.product(FAMILIES,SEEDS):
        folder=root/family/str(seed)
        summary.append(verify(folder,family,seed,parity))
        for name in FILES:
            path=folder/name
            hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
    return summary,"\n".join(hashes)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("models",type=Path)
    p.add_argument("--seal",action="store_true")
    p.add_argument("--local",action="store_true")
    args=p.parse_args()
    rows,manifest=inspect(args.models,parity=not args.local)
    path=args.models/"SHA256SUMS"
    if args.seal:
        path.write_text(manifest)
    else:
        assert path.read_text()==manifest
    print(json.dumps(rows,indent=2,allow_nan=False))

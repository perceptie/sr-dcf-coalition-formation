"""Resumable from-scratch training on a single pinned GPU."""
import argparse
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import time

import numpy as np

from .curriculum import FAMILIES, SEEDS, seed_base, training_case, validation_cases
from .rollout import episode


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2)+"\n")
    tmp.replace(path)


def journal(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row,allow_nan=False)+"\n" for row in rows))
    tmp.replace(path)


def export(actor, path):
    tmp = path.with_name(path.stem+".tmp.npz")
    actor.export(tmp)
    tmp.replace(path)


def fit(args):
    import torch
    from ..models.sr_dcf_net import Actor, Critic
    from ..models.parity import compare
    from .mappo import optimize
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count()!=1:
        raise RuntimeError("training requires CUDA_VISIBLE_DEVICES=0")
    if "2080 Ti" not in torch.cuda.get_device_name(0):
        raise RuntimeError("unexpected GPU identity")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(args.seed)
    kind = "HeteroMRTAAdapt" if args.family=="hetero_mrta" else "SR-DCF"
    actor, critic = Actor(kind).cuda(), Critic().cuda()
    optimizer = torch.optim.Adam([dict(params=actor.parameters(),lr=1.5e-4),
                                  dict(params=critic.parameters(),lr=6e-4)],fused=True)
    scaler = torch.amp.GradScaler("cuda",init_scale=64.,growth_interval=100000000)
    ablation = args.family if args.family.startswith("no_") else "none"
    folder = args.out / args.family / str(args.seed)
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder/"run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    cp = folder/"checkpoint.pt"
    config = dict(family=args.family,seed=args.seed,scenario_base=seed_base(args.seed),updates=args.updates,
                  groups=6,replicas=4,epochs=2,minibatch=512,group_weight=0.,actor_lr=.00015,critic_lr=.0006,
                  target_kl=.025,entropy=.005,workers=args.workers,microbatch=args.microbatch,
                  actor_parameters=sum(x.numel() for x in actor.parameters()),critic_parameters=sum(x.numel() for x in critic.parameters()),
                  kind=kind,ablation=ablation,actor_health=args.family=="fault_aware",train_maps=["open","rooms","aisles"],
                  validation_seeds=[c[0] for c in validation_cases()],validation_interval=15,
                  torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),cuda=torch.version.cuda,
                  logical_minibatch=512,discount=.985,gae_lambda=.95,ppo_clip=.2,norm_clip=.5,
                  actor_width=64,heads=4,feature_widths=[15,26,14],fault_scenario_fraction=.35 if args.family=="fault_aware" else 0.,
                  validation_maps=["open","rooms","aisles"],held_out_maps=["warehouse","multi_room"],
                  gpu=torch.cuda.get_device_name(),source_sha256=source_digest(),initialization="from_scratch")
    config_file = folder/"config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise RuntimeError("existing run configuration differs from request")
    save_json(config_file,config)
    curve, val, best, best_state = [], [], None, None
    if cp.exists():
        ck = torch.load(cp,map_location="cpu",weights_only=False)
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng"]
        curve, val, best, best_state = ck["curve"], ck["validation"], ck["best"], ck["best_actor"]
        journal(folder/"curve.jsonl",curve)
        journal(folder/"validation.jsonl",val)
        if (folder/"finished.json").exists() and len(curve)==args.updates:
            return
    elapsed = curve[-1]["elapsed_s"] if curve else 0.
    started = time.monotonic()
    current = folder/"rollout_actor.npz"
    export(actor,current)
    # spawn keeps the CUDA context out of CPU-only rollout workers.
    with mp.get_context("spawn").Pool(args.workers) as workers:
        def collect(cases, u, training):
            jobs = [(str(current),u,s,cfg,ablation,training,b,args.family,fault)
                    for s,cfg,fault in cases for b in range(4 if training else 1)]
            return workers.map(episode,jobs,chunksize=1)
        def validate(u):
            nonlocal best,best_state
            result = collect(validation_cases(),u,False)
            rate = float(np.mean([r["metrics"]["completion_rate"] for r in result]))
            mean_return = float(np.mean([r["mission_return"] for r in result]))
            rank = (rate,mean_return,-u)
            if best is None or rank > tuple(best):
                best = rank
                best_state = {k:v.detach().cpu().clone() for k,v in actor.state_dict().items()}
            val.append(dict(update=u,rate=rate,mean_return=mean_return,
                            rows=[dict(seed=r["seed"],completed=r["metrics"]["completed"],tasks=r["tasks"],
                                       mission_return=r["mission_return"]) for r in result]))
        if not val:
            validate(0)
        for u in range(len(curve)+1,args.updates+1):
            tic = time.monotonic()
            cases = [training_case(args.seed,i) for i in range(6*(u-1),6*u)]
            rows = collect(cases,u-1,True)
            rollout_s = time.monotonic()-tic
            losses = optimize(actor,critic,optimizer,rows,rng,microbatch=args.microbatch,scaler=scaler)
            rate = float(np.mean([r["metrics"]["completion_rate"] for r in rows]))
            faults = sum(r["fault"] is not None for r in rows)
            fault_ticks = sum(r["fault_ticks"] for r in rows)
            del rows
            export(actor,current)
            if u%15==0 or u==args.updates:
                validate(u)
            curve.append(dict(update=u,elapsed_s=elapsed+time.monotonic()-started,
                              update_s=time.monotonic()-tic,rollout_s=rollout_s,rate=rate,**losses,
                              scenario_seeds=[c[0] for c in cases],episodes=24,
                              fault_episodes=faults,fault_ticks=fault_ticks,
                              gpu_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
            tmp = cp.with_suffix(".tmp")
            torch.save(dict(update=u,actor=actor.state_dict(),critic=critic.state_dict(),optimizer=optimizer.state_dict(),
                            scaler=scaler.state_dict(),rng=rng.bit_generator.state,curve=curve,validation=val,
                            best=best,best_actor=best_state),tmp)
            tmp.replace(cp)
            journal(folder/"curve.jsonl",curve)
            journal(folder/"validation.jsonl",val)
            print(json.dumps(curve[-1]),flush=True)
    final_path = folder/"final_actor.npz"
    export(actor,final_path)
    final_error = compare(actor,final_path)
    actor.load_state_dict(best_state)
    best_path = folder/"best_actor.npz"
    export(actor,best_path)
    best_error = compare(actor,best_path)
    save_json(folder/"finished.json",dict(updates=len(curve),episodes=len(curve)*24, best_update=-best[2],
              final_parity=final_error,best_parity=best_error,wall_s=elapsed+time.monotonic()-started))
    current.unlink(missing_ok=True)


def source_digest():
    import hashlib
    h = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for path in sorted([*root.glob("*/*.py"),*root.glob("*/*.cpp")]):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--workers",type=int,default=24)
    p.add_argument("--microbatch",type=int,default=64)
    p.add_argument("--updates",type=int,choices=[10,180],default=180)
    p.add_argument("--out",type=Path,required=True)
    fit(p.parse_args())

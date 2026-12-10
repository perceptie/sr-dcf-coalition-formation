"""Re-open every mission and exhaustively reconcile raw audits before writing tables."""
import argparse
import collections
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from t67_common import ARMS, CODE, OUT, ROOT, SEEDS, matrix, mission, packed, read, sha_file, write
from t67_stats import correlation, label, summaries, table

TIMEOUT={"assembly_timeout","presence_interruption_timeout","fence_timeout"}


def audit_input(cell,raw,scenarios,scenario_meta):
    cfg=raw["cfg"]
    identity=(cell.tier,cell.layout,cell.seed,cell.topology)
    if identity not in scenario_meta:
        _,data=mission(cell)
        digest=hashlib.sha256(packed(data).encode()).hexdigest()
        scenario_meta[identity]=digest
        if digest not in scenarios:
            scenarios[digest]=dict(sha256=digest,data=data)
    assert raw["scenario_sha256"]==scenario_meta[identity]
    assert cfg["size"]==16 and cfg["n"]==8 and cfg["m"] in (12,16,18,20)
    if cell.tier.startswith("7"):
        assert cfg["packet_loss"]==cell.loss and cfg["comm_radius"]==8.
        assert raw["fault_at_s"]==30 and len(set(raw["fault_robots"]))==2
        expected_fault=np.random.default_rng(cell.seed+910001).choice(cfg["n"],2,replace=False)
        assert np.array_equal(raw["fault_robots"],expected_fault)
        assert raw["simulator"]["fault_ticks"]==max(0,int(raw["end_s"])-30)
        assert max(abs(o) for o in raw["robot_offsets_ms"]+raw["site_offsets_ms"])<=50
        assert cfg["max_task_timeouts"]==(1 if cell.tier=="7b" else None)
        if cell.tier=="7c":
            assert raw["simulator"]["physics_steps"]==int(raw["end_s"]*60)
    else:
        assert raw["physics_steps"]==cfg["horizon"]*60


def audit_six(cell,r,corr):
    m=r["metrics"]
    contracts=r["contracts"]
    if cell.tier=="sweep":
        m.update(strict_envelope=0,strict_observed_envelope=0,strict_censored_envelope=0)
    if cell.arm=="RollingMILP":
        m.update({k:r["simulator"][k] for k in ("milp_solves","milp_deadlines","milp_max_ms")})
    for c in contracts:
        assert set(map(int,c["arrivals"]))<=set(c["team"])
        assert len(c["nominal"])==len(c["team"]) and c["end"]>=c["start"]
        assert all(c["start"]-1e-9<=t<=c["end"]+1e-9 for t in c["arrivals"].values())
        if c["reason"]=="completed":
            assert len(c["arrivals"])==len(c["team"])
        if cell.tier!="sweep":
            continue
        observed=lower=strict_observed=strict_lower=False
        for i,eta in zip(c["team"],c["nominal"]):
            limit=eta/(1-cell.delta/cell.W)+1/60
            t=c["arrivals"].get(str(i))
            if t is None:
                lower|=(c["end"]-c["start"]>limit+1e-8)
                strict_lower|=(c["end"]-c["start"]>eta/(1-cell.delta/cell.W)+1e-10)
            else:
                observed|=(t-c["start"]>limit+1e-8)
                strict_observed|=(t-c["start"]>eta/(1-cell.delta/cell.W)+1e-10)
        m["strict_envelope"]+=int(strict_observed or strict_lower)
        m["strict_observed_envelope"]+=int(strict_observed)
        m["strict_censored_envelope"]+=int(strict_lower)
        assert observed==c["observed_violation"] and lower==c["censored_violation"]
        eta=max(c["nominal"])
        if len(c["arrivals"])==len(c["team"]) and eta>=.5:
            elapsed=max(c["arrivals"].values())-c["start"]
            if elapsed>0:
                corr.append(dict(layout=cell.layout,seed=cell.seed,actor_seed=cell.actor_seed,W=cell.W,
                            delta=cell.delta,task=c["task"],start=c["start"],epsilon=1-eta/elapsed,
                            clearance=min(c["clearance"]),door_peers=float(np.mean(c["door_peers"]))))
    assert m["TO"]==sum(c["reason"] in TIMEOUT for c in contracts)
    assert m["C"]==sum(c["reason"]=="completed" for c in contracts)
    if cell.tier=="sweep":
        assert m["envelope"]==sum(c["observed_violation"] or c["censored_violation"] for c in contracts)
    if cell.tier=="risk":
        updates=r["start_state"]["updates"]
        alpha=r["start_state"]["alpha"]
        gamma,ceiling=(.05,.30) if cell.calibration=="tight" else (.02,.50)
        samples=list(r["start_state"]["samples"])
        for c in contracts:
            ev=c["risk_event"]
            assert max(c["prediction"].values())<=cell.W+1e-9 and ev["alpha_before"]==alpha
            if c["reason"] in TIMEOUT or c["reason"]=="completed":
                updates+=1
                scores=[(v["arrival"]-v["base"])/max(.5,v["base"]) for v in ev["members"] if v["arrival"] is not None]
                if c["reason"] in TIMEOUT:
                    mx=max(v["base"] for v in ev["members"])
                    scores.append((cell.W-mx)/max(.5,mx))
                assert math.isclose(ev["score"],max(scores),abs_tol=1e-10)
                samples=(samples+[ev["score"]])[-32:]
                alpha=float(np.clip(alpha+gamma*(cell.target-(c["reason"] in TIMEOUT)),.005,ceiling))
            assert alpha==ev["alpha_after"]
        assert r["end_state"]==dict(samples=samples,alpha=alpha,updates=updates)
        warm=[c for c in contracts if c["updates_before"]>=32]
        m.update(warm_contracts=len(warm),warm_resolved=sum(c["reason"]!="mission_horizon" for c in warm),
                 warm_timeouts=sum(c["reason"] in TIMEOUT for c in warm))


def audit_seven(cell,r):
    m=r["metrics"]
    m["decided"]=m["contracts"]
    m["resolved_commits"]=m["full"]+m["partial"]
    assert m["C"]==len([x for x in r["task_done"] if x])
    assert m["partial"]+m["full"]+m["pending_commit"]==m["contracts"]
    s=r["simulator"]["protocol"]
    assert len(r["proposals"])==m["attempts"] and len(r["contracts"])==m["contracts"]
    assert m["TO"]==sum(e["reason"] in TIMEOUT for e in r["contracts"])
    assert m["double_bookings"]==s.get("double_booking",0) and m["split_brains"]==s.get("split_pairs",0)
    m["other_epoch_completion_at_timeout"]=m.get("other_epoch_completion_at_timeout",0)
    m["regrants_with_old_bound_team"]=s.get("regrants_with_old_bound_team",0)
    m["zombie_missing_quorum"]=s.get("zombies_missing_peer_ack",0)
    m["binding_predictions_over_window"]=0
    for contract,event in zip(sorted(r["contracts"],key=lambda c:(c["end"],c["start"])),sorted(
            [e for e in r["simulator"]["risk_events"] if "end" in e],key=lambda e:(e["end"],e["start"]))):
        # Multiple epochs may close at the same instant. Reconcile time order
        # separately below without assuming an ordering across task IDs.
        assert abs(contract["end"]-event["end"])<1e-8
    updates=r["simulator"]["risk_events"]
    if r["static_buffer_s"] is None:
        alpha=.1
        for event in updates:
            assert event["alpha_before"]==alpha
            assert event["reason"] in TIMEOUT|{"completed","mission_horizon"}
            if event["reason"]!="mission_horizon":
                miss=event["reason"] in TIMEOUT
                alpha=float(np.clip(alpha+.05*(.1-int(miss)),.005,.30))
                scores=[(v["arrival"]-v["base"])/max(.5,v["base"]) for v in event["members"] if v["arrival"] is not None]
                if miss:
                    mx=max(v["base"] for v in event["members"])
                    scores.append((cell.W-mx)/max(.5,mx))
                assert math.isclose(event["score"],max(scores),abs_tol=1e-10)
            assert event["alpha_after"]==alpha
    for contract in r["contracts"]:
        assert set(map(int,contract["predictions"]))==set(contract["team"])
        m["binding_predictions_over_window"]+=int(max(contract["predictions"].values())>cell.W+1e-9)
    proposals={(p["coordinator"],p["epoch"]):p for p in r["proposals"]}
    occupancy=collections.defaultdict(list)
    sites=collections.defaultdict(list)
    for c in r["contracts"]:
        p=proposals[c["coordinator"],c["epoch"]]
        assert p["received_ms"]==c["join_ms"] and math.isclose(c["start"]*1000,min(c["join_ms"].values()))
        sites[c["task"]].append((c["start"],c["end"]))
        for robot,joined in c["join_ms"].items():
            end=c["end"]
            if p["f_robot_ms"] is not None:
                end=min(end,(p["f_robot_ms"]-r["robot_offsets_ms"][int(robot)])/1000)
            occupancy[robot].append((joined/1000,end))
    def overlaps(groups):
        return sum(max(a[0],b[0])+1e-8<min(a[1],b[1]) for spans in groups.values()
                   for a,b in itertools.combinations(spans,2))
    m["reconstructed_robot_overlap"]=overlaps(occupancy)
    m["reconstructed_site_overlap"]=overlaps(sites)
    for proposal in r["proposals"]:
        if r["protocol"]=="qf" and proposal["site_grant_ms"] is not None:
            assert proposal["site_grant_ms"]>=proposal["start_ms"]+400
        if proposal["decision_ms"] is not None:
            assert proposal["decision_ms"]>=proposal["start_ms"]
            if r["protocol"]!="p2p":
                assert proposal["site_grant_ms"]<=proposal["decision_ms"]
    if cell.tier=="7b":
        assert m["groups"]==np.array(r["task_done"]).reshape(6,3).all(1).sum()
        assert m["partial_roots"]==sum(a["root"] and a["state"]=="partial" for a in r["proposals"])
    if r["protocol"]!="p2p":
        assert m["double_bookings"]==m["split_brains"]==m["regrants_with_old_bound_team"]==0
        assert m["reconstructed_site_overlap"]==m["reconstructed_robot_overlap"]==0
    if r["protocol"]=="qf":
        assert m["zombie_missing_quorum"]==0


def corr_tables(corr):
    out=[]
    for w,d in [(None,None)]+list(itertools.product((8,16),np.arange(8)/2)):
        obs=[r for r in corr if w is None or (r["W"]==w and r["delta"]==d)]
        for field in ("clearance","door_peers"):
            vals=[(r["epsilon"],r[field]) for r in obs]
            keys=[(r["layout"],r["seed"]) for r in obs]
            out.append(dict(W=w if w else "pooled",delta=d if w else "pooled",covariate=field,
                            **correlation(vals,keys,(w,d,field))))
    return out


def gantt(raw):
    events=[]
    for k,c in enumerate(raw["contracts"]):
        base=dict(task=c["task"],contract=k)
        events.append(dict(**base,t=c["start"],event="bind",team=c["team"]))
        events.extend(dict(**base,t=t,event="arrival",robot=int(i)) for i,t in c["arrivals"].items())
        for lo,hi in c["joint_segments"]:
            events.extend([dict(**base,t=lo,event="joint_start"),dict(**base,t=hi,event="joint_end")])
        events.append(dict(**base,t=c["end"],event=c["reason"]))
    return sorted(events,key=lambda x:x["t"])


def audit():
    jobs=matrix()
    expected={c.file() for j in jobs for c in j}
    assert len(expected)==sum(map(len,jobs))
    actual=set((OUT/"raw").glob("*/*.json.gz"))
    assert actual==expected,(len(actual),len(expected),list(expected-actual)[:8],list(actual-expected)[:8])
    scenarios={}
    meta={}
    rows=[]
    corrs=[]
    calib={}
    cases={}
    replay={}
    arena=None
    actors={str(p.relative_to(ROOT)):sha_file(p) for p in sorted((ROOT/"models").glob("*/*/best_actor.npz"))}
    assert len(actors)==27
    per_tier=collections.Counter()
    checked=collections.Counter()
    for j in jobs:
        prior=None
        for cell in j:
            r=read(cell.file())
            assert r["cell"]==asdict(cell)
            assert r["python"]==("3.12.3" if cell.tier in ("7a","7b") else "3.11.17")
            if cell.actor_seed:
                assert r["actor_sha256"]==actors[f"models/{r['actor_family']}/{cell.actor_seed}/best_actor.npz"]
            else:
                assert r["actor_sha256"] is None
            audit_input(cell,r,scenarios,meta)
            if cell.tier.startswith("7"):
                audit_seven(cell,r)
                checked["wireless_proposals"]+=len(r["proposals"])
            else:
                audit_six(cell,r,corrs)
            checked["contracts"]+=len(r["contracts"])
            if cell.tier=="risk":
                key=(cell.layout,cell.W,cell.calibration,cell.actor_seed,cell.target)
                if cell.mode=="persist" and prior is not None:
                    assert prior==r["start_state"]
                    checked["persistent_links"]+=1
                else:
                    assert r["start_state"]==dict(alpha=cell.target,samples=[0,.05,.1,.2],updates=0)
                prior=r["end_state"]
                if cell.seed==211:
                    calib.setdefault(key,{})[cell.mode]=[r["metrics"],r["contracts"],r["end_state"]]
            if cell.arm=="sr_dcf" and cell.tier in ("6a","sweep") and cell.delta==.5:
                key=(cell.W,cell.layout,cell.seed,cell.actor_seed)
                cases.setdefault(key,{})[cell.tier]=[r["metrics"][v] for v in ("C","TO","Dist","contracts")]
            if "replay" in r:
                frames=r["replay"]["frames"]
                assert [f["t"] for f in frames]==list(range(121)) and all(len(f["robots"])==8 for f in frames)
                assert all(set(("x","y","heading","speed","phase","lock","target","skills"))<=set(robot)
                           for f in frames for robot in f["robots"])
                arena=r["replay"]["arena"] if arena is None else arena
                assert arena==r["replay"]["arena"]
                replay[cell.arm]=dict(actor_seed=cell.actor_seed or None,scenario_sha256=r["scenario_sha256"],
                                    frames=frames,contracts=r["contracts"],gantt=gantt(r))
            per_tier[cell.tier]+=1
            rows.append(dict(**asdict(cell),scenario_sha256=r["scenario_sha256"],actor_sha256=r["actor_sha256"],
                             **r["metrics"]))
    assert len(calib)==48 and all(x["reset"]==x["persist"] for x in calib.values())
    assert len(cases)==120 and all(x["6a"]==x["sweep"] for x in cases.values())
    assert checked["persistent_links"]==432
    assert set(replay)=={"sr_dcf","NativeAuction","ScreenedAStar","ScreenedPatrol"}
    assert len(set(r["scenario_sha256"] for r in replay.values()))==1
    write(OUT/"seed211_replay.json",dict(layout="aisles",seed=211,W=8,delta=.5,
        frame_hz=1,physics_hz=60,arena=arena,policies=replay,
        heading_definition="body yaw (rad); course is atan2(vy,vx) for moving bodies, radians CCW from +x"))
    table(OUT/"missions.csv",rows)
    table(OUT/"slowdown_contracts.csv",corrs)
    write(OUT/"scenarios.json.gz",scenarios)
    models=sorted(set(r["actor_sha256"] for r in rows if r["actor_sha256"]))
    assert len(models)==9
    write(OUT/"verified_inputs.json",dict(models=actors,used_actor_sha256=models,scenarios=len(scenarios),
        mission_counts=per_tier,checks=checked,matched_reset_persist_first=48,matched_static_05=120))
    return rows,corrs,per_tier,checked


def main():
    rows,corr,per_tier,checked=audit()
    print("audited",per_tier,checked,flush=True)
    summary,seeds,pairs=summaries(rows)
    all_pairs=[p for p in pairs if p["family"]=="all_pairs"]
    pairs=[p for p in pairs if p["family"]!="all_pairs"]
    corr=corr_tables(corr)
    table(OUT/"summary.csv",summary)
    table(OUT/"summary_per_actor_seed.csv",seeds)
    table(OUT/"paired_statistics.csv",pairs)
    table(OUT/"all_pairwise_statistics.csv",all_pairs)
    seed_pairs=[]
    for actor_seed in SEEDS:
        subset=[r for r in rows if r["actor_seed"] in (0,actor_seed)]
        _,_,by_seed=summaries(subset,include_all_pairs=False)
        seed_pairs.extend(dict(training_seed=actor_seed,**row) for row in by_seed)
    table(OUT/"paired_statistics_per_actor_seed.csv",seed_pairs)
    table(OUT/"spearman.csv",corr)
    write(OUT/"summary.json",dict(arms=summary,correlations=corr,counts=per_tier,checks=checked))
    from t67_report import report
    report(summary,seeds,pairs,corr,per_tier,checked)
    print("tables",len(summary),len(seeds),len(pairs),len(corr),flush=True)


if __name__=="__main__":
    main()


"""Aggregate all verified shards; pair settings by mission and test-seed cluster."""
import csv
import gzip
import hashlib
import json
import os
import platform
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import shutil
import sys
import numpy as np
import pulp

from t15_design import ABLATIONS,LEARNED,SEEDS,digest,native
from t15_mission import OUT,ROOT
from t15_run import batches
from t15_stats import flip_p,holm,interval,rank_p,selfcheck

PACK=OUT/"evidence"
MAP={"C":"completed","rate":"completion_rate","TO":"assembly_timeouts","N0":"never_awarded","Nf":"attempted_unfinished",
     "C_occ":"reserved_robot_seconds","AWT":"awt","AWAR":"awar","Dist":"fleet_distance","groups":"groups_completed",
     "locked_desc":"permanently_locked","early_expirations":"early_expirations","expired_never_awarded":"expired_never_awarded",
     "expired_after_award":"expired_after_award","abandoned_trips":"abandoned_trips","partial":"partial","decisions":"local_commits",
     "attempts":"attempts","tx":"tx","zombie_s":"zombie_s","orphan_grants":"orphan_grants","double_bookings":"double_booking",
     "task_splits":"split_pairs","full_splits":"full_split_pairs","wall_drops":"wall_drops","contracts":"contracts",
     "horizon_contracts":"horizon_contracts","faults":"faults","detected":"fault_detections","precontract":"detected_precontract",
     "healthy":"healthy","FP":"healthy_fp","MILP_deadline_ticks":"milp_deadlines","MILP_wall_overruns":"milp_wall_overruns",
     "MILP_CBC_wait_timeouts":"milp_cbc_wait_timeouts"}
BASE=("C","rate","TO","N0","Nf","C_occ","AWT","AWAR","Dist")


def table(path,rows):
    if not rows:
        raise ValueError(f"empty table {path}")
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def slices(c):
    t,s=c["tier"],c["suite"]
    if t==1:
        yield s
        if s=="A":
            unseen=c["layout"] in ("warehouse","multi_room")
            if unseen:
                yield "A unseen"
                yield "A "+c["layout"]
            if c["mode"]=="AT" and c["scarce"]:
                yield "A scarce AT"
                if unseen:
                    yield "A scarce AT unseen"
        if s=="B":
            yield "B "+c["layout"]
        if s=="C1":
            yield f"C1 p={c['loss']:.1f}"
    elif t==2:
        unit=f"{s} R={c['radius']} p={c['loss']:.1f}"
        if s=="MAC":
            unit+=f" coll={c['collision']:.2f}"
        if s=="NLOS":
            unit+=f" wall={c['wall']:.2f}"
        if s=="clock":
            unit+=f" skew={c['skew']}"
        yield unit
    elif t==3:
        yield s
    else:
        yield s+(" strict" if c["strict"] else " soft")


def method_label(c,m):
    label=m["family"]
    if c["tier"] in (2,3):
        label+="/"+m["setting"]
        if c["suite"]=="clock":
            label+=("/guard" if c["guarded"] else "/unguarded")
    return label


def numeric(raw):
    values={k:raw[src] for k,src in MAP.items() if raw.get(src) is not None}
    for col,a,b in (("partial_fraction","partial","decisions"),("contract_risk","TO","contracts"),
                    ("fault_recall","detected","faults"),("healthy_FP_rate","FP","healthy")):
        if b in values and values[b]:
            values[col]=values[a]/values[b]
    if values.get("contracts"):
        values["risk_upper"]=(values["TO"]+values["horizon_contracts"])/values["contracts"]
    if raw.get("latencies"):
        values["median_latency_s"]=float(np.median(raw["latencies"]))
    return values


def load_all():
    rawdir=PACK/"raw"
    rawdir.mkdir(parents=True,exist_ok=True)
    checks={}
    by_group=defaultdict(lambda:defaultdict(dict))
    scenario_hashes={}
    checkpoint={}
    expected={s.split("  ")[1]:s[:64] for s in (ROOT/"models/SHA256SUMS").read_text().splitlines()}
    latencies=defaultdict(list)
    for tier in range(1,6):
        plan=batches([tier])
        expected_keys={Path(key).name for key,_,_ in plan}
        paths=OUT/"shards"/f"t{tier}"
        assert {p.name.split(".")[0] for p in paths.glob("*.gz")}==expected_keys
        count=0
        with gzip.open(rawdir/f"tier{tier}.jsonl.gz","wt",compresslevel=6) as merged:
            for key,case,methods in sorted(plan,key=lambda w:w[0]):
                with gzip.open(OUT/"shards"/(key+".jsonl.gz"),"rt") as f:
                    for line,m in zip(f,methods,strict=True):
                        r=json.loads(line)
                        c,rmethod=r["case"],r["method"]
                        assert c==asdict(case) and rmethod==asdict(m)
                        if m.seed:
                            sha=r["checkpoint_sha256"]
                            assert expected[f"{m.family}/{m.seed}/best_actor.npz"]==sha
                            checkpoint[f"{m.family}/{m.seed}"]=sha
                        identity=tuple(sorted(c.items()))
                        assert scenario_hashes.setdefault(identity,r["scenario_sha256"])==r["scenario_sha256"]
                        vals=numeric(r["metrics"])
                        assert vals["C"]+vals["N0"]+vals["Nf"]==case.m
                        mission=(c["seed"],c["layout"],c["window"],c["mode"],c["scarce"],c["loss"],r["scenario_sha256"])
                        label=method_label(c,rmethod)
                        for subset in slices(c):
                            point=by_group[tier,subset][label].setdefault(mission,{})
                            assert m.seed not in point
                            point[m.seed]=vals
                            if "latencies" in r["metrics"]:
                                latencies[tier,subset,label].extend(r["metrics"]["latencies"])
                        merged.write(line)
                        count+=1
        checks[tier]=dict(shards=len(plan),rows=count,conditions=len({case for _,case,_ in plan}))
        print("loaded",tier,checks[tier],flush=True)
    assert len(checkpoint)==27
    table(PACK/"scenario_manifest.csv",[dict(dict(key),scenario_sha256=h) for key,h in sorted(scenario_hashes.items())])
    return by_group,checks,checkpoint,latencies


def means(items):
    sums=defaultdict(list)
    for row in items:
        for k,x in row.items():
            sums[k].append(x)
    return {k:sum(v)/len(v) for k,v in sums.items()}


def group_tables(tier,subset,label,points,latencies):
    seeds=sorted(next(iter(points.values())))
    assert seeds==(list(SEEDS) if label.split("/")[0] in LEARNED else [0])
    assert all(sorted(d)==seeds for d in points.values())
    by_seed=[]
    for seed in seeds:
        items=[d[seed] for d in points.values()]
        by_seed.append(dict(tier=tier,subset=subset,method=label,training_seed=seed,missions=len(points),**means(items)))
    data={m:means(d.values()) for m,d in points.items()}
    sums=defaultdict(float)
    for d in points.values():
        for r in d.values():
            for k in ("double_bookings","task_splits","full_splits","wall_drops","partial","decisions","TO","contracts","horizon_contracts",
                      "faults","detected","healthy","FP","precontract","MILP_deadline_ticks","MILP_wall_overruns"):
                if k in r:
                    sums[k]+=r[k]
    result={}
    interval_rows=[]
    for met in sorted({k for d in data.values() for k in d}):
        blocks=defaultdict(list)
        for mi,d in data.items():
            if met in d:
                blocks[mi[0]].append(d[met])
        values=[np.mean(v) for _,v in sorted(blocks.items())]
        avg,lo,hi=interval(values)
        result[met]=avg
        interval_rows.append(dict(tier=tier,subset=subset,method=label,metric=met,
                                  missions=sum(map(len,blocks.values())),clusters=len(blocks),mean=avg,lo95=lo,hi95=hi))
    row=dict(tier=tier,subset=subset,method=label,missions=len(points),runs=len(points)*len(seeds),**result)
    row.update({"total_"+k:int(v) for k,v in sums.items()})
    for col,a,b in (("pooled_partial_fraction","partial","decisions"),("pooled_risk","TO","contracts"),
                    ("pooled_recall","detected","faults"),("pooled_FP_rate","FP","healthy"),("pooled_precontract_fraction","precontract","detected")):
        if sums.get(b):
            row[col]=sums[a]/sums[b]
    if latencies:
        row["pooled_median_latency_s"]=float(np.median(latencies))
    if sums.get("contracts"):
        row["pooled_risk_upper"]=(sums["TO"]+sums["horizon_contracts"])/sums["contracts"]
        resolved=sums["contracts"]-sums["horizon_contracts"]
        row["pooled_resolved_risk"]=sums["TO"]/resolved if resolved else None
    return data,row,interval_rows,by_seed


def contrasts(tier,subset,labels):
    if tier in (1,4,5):
        ref="sr_dcf"
    elif tier==2:
        ref="sr_dcf/qf/guard" if subset.startswith("clock") else "sr_dcf/qf"
    else:
        ref="sr_dcf/team-add-0.10-tight"
    for label in sorted(labels-{ref}):
        family="ablation" if label in ABLATIONS else "primary"
        if tier==3:
            family="identification" if "/phase" in label else "calibration" if "/team-" in label and label.startswith("sr_dcf") else "primary"
        yield ref,label,family
    if tier==3:
        yield "fault_aware/team-add-0.10-tight","fault_aware/closed","separation"
        yield "fault_aware/closed","sr_dcf/closed","separation"
        yield "sr_dcf/team-add-0.10-tight","sr_dcf/closed","separation"
        yield "fault_aware/team-add-0.10-tight","sr_dcf/team-add-0.10-tight","separation"
        if subset=="NS-2-Strict":
            yield "sr_dcf/phase1","sr_dcf/phase2","identification"
        for score,alpha in (("add","0.05"),("mult","0.05"),("mult","0.10")):
            yield f"sr_dcf/team-{score}-{alpha}-tight",f"sr_dcf/team-{score}-{alpha}-legacy","calibration"


def paired(tier,subset,family,a,b,group_a,group_b):
    if group_a.keys()!=group_b.keys():
        raise ValueError(f"Unpaired input {tier} {subset} {a} {b}")
    measures=BASE
    if tier==1:
        measures+=("early_expirations","expired_never_awarded","expired_after_award","abandoned_trips")
    elif tier==2:
        measures+=("zombie_s","partial","partial_fraction","task_splits","double_bookings","tx")
    elif tier==3:
        measures+=("contract_risk","risk_upper","fault_recall","precontract","median_latency_s","healthy_FP_rate")
    elif tier==4:
        measures+=("groups","locked_desc")
    for metric in measures:
        blocks=defaultdict(list)
        for mission,x in group_a.items():
            y=group_b[mission]
            if metric in x and metric in y:
                blocks[mission[0]].append(x[metric]-y[metric])
        if not blocks:
            continue
        v=np.array([np.mean(z) for _,z in sorted(blocks.items())])
        eff,lo,hi=interval(v)
        suite_family=family
        yield dict(tier=tier,subset=subset,family=suite_family,metric=metric,left=a,right=b,
                   paired_missions=sum(map(len,blocks.values())),clusters=len(v),effect=eff,lo95=lo,hi95=hi,
                   wilcoxon_p=rank_p(v),signflip_p=flip_p(v))


def sha(file):
    d=hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            d.update(chunk)
    return d.hexdigest()


def latency_table():
    data=json.loads((OUT/"latency.json").read_bytes())
    rows=[]
    for graph in data["graphs"]:
        times=graph["trials"]
        assert len(times)==200 and all(times[i]["first"]!=times[i-1]["first"] for i in range(1,200))
        dif=np.array([r["milp_ms"]-r["actor_ms"] for r in times])
        value,lo,hi=interval(dif)
        if min(dif)>0 or max(dif)<0:
            # The observed signed sum is at the unique maximum magnitude up to sign.
            exact=2.**(1-len(dif))
        else:
            raise ValueError("The heterogeneous-sign latency differences require a different exact sign-sum calculation")
        rows.append(dict(n=graph["n"],m=graph["m"],trials=len(times),milp_minus_actor_ms=value,
                         lo95=lo,hi95=hi,wilcoxon_p=rank_p(dif),signflip_p=exact))
    for name in ("wilcoxon","signflip"):
        holm(rows,name+"_p",name+"_holm")
    table(PACK/"latency_paired.csv",rows)
    return rows


def main(*, statistics_only=False):
    selfcheck()
    groups,counts,models,latencies=load_all()
    summaries,group_ci,seed_rows,diffs,seed_diffs=[],[],[],[],[]
    for (tier,subset),gs in sorted(groups.items()):
        data={}
        for label,d in sorted(gs.items()):
            arr,row,ci,seeds=group_tables(tier,subset,label,d,latencies[tier,subset,label])
            data[label]=arr
            summaries.append(row)
            group_ci.extend(ci)
            seed_rows.extend(seeds)
        for a,b,fam in contrasts(tier,subset,set(gs)):
            diffs.extend(paired(tier,subset,fam,a,b,data[a],data[b]))
            for seed in SEEDS:
                left={mi:rows[seed] if seed in rows else rows[0] for mi,rows in gs[a].items()}
                right={mi:rows[seed] if seed in rows else rows[0] for mi,rows in gs[b].items()}
                seed_diffs.extend(dict(r,training_seed=seed) for r in paired(tier,subset,fam,a,b,left,right))
        if tier==3:
            interaction={}
            for actor in ("fault_aware","sr_dcf"):
                dec,cl=data[actor+"/team-add-0.10-tight"],data[actor+"/closed"]
                assert dec.keys()==cl.keys()
                interaction[actor]={mi:{k:value-cl[mi][k] for k,value in d.items() if k in cl[mi]} for mi,d in dec.items()}
            diffs.extend(paired(tier,subset,"separation","fault_aware (decoupled - closed)",
                                "sr_dcf (decoupled - closed)",interaction["fault_aware"],interaction["sr_dcf"]))
    families=defaultdict(list)
    for r in [*diffs,*seed_diffs]:
        families[r["tier"],r["family"],r["metric"],r.get("training_seed")].append(r)
    for rows in families.values():
        holm(rows,"wilcoxon_p","wilcoxon_holm")
        holm(rows,"signflip_p","signflip_holm")
        for r in rows:
            r["family_tests"]=len(rows)
    for name,rows in (("summary",summaries),("summary_ci",group_ci),("per_training_seed",seed_rows),
                      ("paired",diffs),("paired_per_training_seed",seed_diffs)):
        table(PACK/(name+".csv"),rows)
    for name in ("wireless_controls.json","controlled_handshakes.csv.gz","latency.json","fenced_checks.json"):
        shutil.copyfile(OUT/name,PACK/name)
    latency=latency_table()
    if statistics_only:
        # Archived results have no new hardware or runtime measurements.
        return counts
    source={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/"sr_dcf_ras").rglob("*")) if p.is_file() and p.suffix in (".py",".cpp") and "eval" not in p.parts}
    scripts={p.name:sha(p) for p in sorted((ROOT/"eval_t15_code").glob("t15_*.py"))}
    nlos=[r for r in summaries if r["tier"]==2 and r["subset"].startswith("NLOS ") and r["method"]=="sr_dcf/qf"]
    radio_checks={"nlos_qf_runs":sum(r["runs"] for r in nlos),
                 "nlos_double_bookings":sum(r["total_double_bookings"] for r in nlos),
                 "nlos_task_splits":sum(r["total_task_splits"] for r in nlos),
                 "nlos_wall_drops":sum(r["total_wall_drops"] for r in nlos),
                 "unfenced_p2p_ext_suite_observed_splits":sum(r["total_task_splits"] for r in summaries
                      if r["tier"]==2 and r["subset"].startswith("C1-extended ") and r["method"].endswith("/p2p"))}
    radio_checks["nlos_dual_zero"]=radio_checks["nlos_double_bookings"]==radio_checks["nlos_task_splits"]==0
    maps={}
    for ready in sorted((OUT/"scale_cache").glob("*/ready")):
        bits=ready.read_bytes()
        assert bits and all(bit==1 for bit in bits)
        maps[ready.parent.name]=dict(source_rows=len(bits),initialized_rows=sum(bits),ready_sha256=sha(ready))
    receipt=dict(counts=counts,models=models,remote_core=source,eval_scripts=scripts,
                 core_models_manifest=sha(ROOT/"models/SHA256SUMS"),runtime=dict(host=platform.node(),python=sys.version,
                 executable=sys.executable,os=platform.platform(),logical_cpus=os.cpu_count(),max_eval_workers=48,
                 cpu=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),None),
                 threads={k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","CUDA_VISIBLE_DEVICES")},
                 numpy=np.__version__,pulp=pulp.__version__,cbc=sha(Path(pulp.PULP_CBC_CMD().path))),
                 bootstrap=10000,interval="percentile, test-seed clusters",families=len(families),
                 summary_rows=len(summaries),ci_rows=len(group_ci),paired_rows=len(diffs),
                 per_seed_paired_rows=len(seed_diffs),latency_pairs=latency,wireless_invariants=radio_checks,
                 routing_cache=maps)
    (PACK/"verification.json").write_text(json.dumps(receipt,indent=2,allow_nan=False,default=native)+"\n")
    from t15_report import report
    report(PACK,summaries,group_ci,diffs,receipt)
    tmp=PACK/".SHA256SUMS.tmp"
    files=sorted(f for f in PACK.rglob("*") if f.is_file() and f.name!="SHA256SUMS" and f!=tmp)
    tmp.write_text("".join(f"{sha(p)}  {p.relative_to(PACK)}\n" for p in files))
    tmp.replace(PACK/"SHA256SUMS")


if __name__=="__main__":
    main()


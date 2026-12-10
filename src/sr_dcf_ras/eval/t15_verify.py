"""Independent, read-only verification of sealed delivery and source/model correspondence."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter,defaultdict
from pathlib import Path


def sha(p):
    d=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):
            d.update(block)
    return d.hexdigest()


def verify(pack,core,models,evaldir):
    sums={name:h for h,name in (row.split("  ",1) for row in (pack/"SHA256SUMS").read_text().splitlines())}
    present={str(p.relative_to(pack)) for p in pack.rglob("*") if p.is_file() and p.name!="SHA256SUMS"}
    assert present==sums.keys() and all(sha(pack/f)==h for f,h in sums.items())
    audit=json.loads((pack/"verification.json").read_bytes())
    assert all(sha(core.parent/f)==h for f,h in audit["remote_core"].items())
    assert all(sha(evaldir/f)==h for f,h in audit["eval_scripts"].items())
    assert len(audit["models"])==27 and all(sha(models/k/"best_actor.npz")==h for k,h in audit["models"].items())
    assert sha(models/"SHA256SUMS")==audit["core_models_manifest"]
    counts={}
    nlos=Counter()
    cmp={}
    natural_splits=0
    gap=defaultdict(lambda:defaultdict(list))
    for tier,target in enumerate((26120,11040,11430,5200,2220),1):
        n=0
        with gzip.open(pack/"raw"/f"tier{tier}.jsonl.gz","rt") as f:
            for line in f:
                row=json.loads(line)
                c,m,v=row["case"],row["method"],row["metrics"]
                assert c["tier"]==tier and c["m"]==v["completed"]+v["never_awarded"]+v["attempted_unfinished"]
                assert 0<=v["completion_rate"]<=1 and math.isclose(v["completed"]/c["m"],v["completion_rate"])
                if m["seed"]:
                    assert row["checkpoint_sha256"]==audit["models"][f"{m['family']}/{m['seed']}"]
                if tier==2 and m["family"]=="sr_dcf" and m["setting"]=="qf":
                    if c["suite"]=="NLOS":
                        nlos.update(runs=1,double=v["double_booking"],split=v["split_pairs"],wall=v["wall_drops"])
                    elif c["suite"] in ("C1-extended","matched") and c["radius"]==8:
                        key=c["seed"],c["layout"],c["loss"],m["seed"]
                        state=tuple(v[k] for k in ("completed","assembly_timeouts","never_awarded","zombie_s","partial","local_commits","split_pairs"))
                        assert cmp.setdefault(key,[state,0])[0]==state
                        cmp[key][1]+=1
                if tier==2 and c["suite"]=="C1-extended" and m["setting"]=="p2p":
                    natural_splits+=v["split_pairs"]
                if tier==4 and c["suite"]=="diamond":
                    assert c["m"]==16 and v["groups_total"]==4 and v["groups_completed"]*4<=v["completed"]
                if tier==3:
                    assert v["contracts"]==len(v["risk_contracts"]) and v["assembly_timeouts"]==sum(e["reason"]=="assembly_timeout" for e in v["risk_contracts"])
                if tier==1 and c["suite"]=="A" and c["mode"]=="AT" and c["scarce"] and m["family"] in ("sr_dcf","RollingMILP"):
                    gap[c["seed"],c["window"],c["layout"]][m["family"]].append(v["completed"])
                n+=1
        assert n==target==audit["counts"][str(tier)]["rows"]
        counts[tier]=n
    assert nlos["runs"]==720 and nlos["wall"]>0 and len(cmp)==480 and all(v[1]==2 for v in cmp.values())
    assert len(gap)==160 and all(len(v["sr_dcf"])==3 and len(v["RollingMILP"])==1 for v in gap.values())
    expected=sum(sum(v["sr_dcf"])/3-v["RollingMILP"][0] for v in gap.values())/len(gap)
    with (pack/"paired.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==audit["paired_rows"]
    headline=next(r for r in rows if (r["tier"],r["subset"],r["metric"],r["right"])==("1","A scarce AT","C","RollingMILP"))
    assert math.isclose(float(headline["effect"]),expected,abs_tol=1e-10)
    for r in rows:
        assert float(r["lo95"])<=float(r["hi95"])
        for typ in ("signflip","wilcoxon"):
            assert 0<=float(r[typ+"_p"])<=float(r[typ+"_holm"])<=1 and int(r["clusters"])>=1
    controls=json.loads((pack/"wireless_controls.json").read_bytes())
    cells=controls["cells"]
    obs=defaultdict(Counter)
    with gzip.open(pack/"controlled_handshakes.csv.gz","rt") as f:
        for row in csv.DictReader(f):
            j=int(row["cell"])
            mask=(1<<(cells[j]["k"]-1))-1
            decision=int(row["acks_received"])==mask
            delivered=0
            for i in range(4):
                delivered|=int(row[f"commit_{i}"] or 0)
            assert decision or delivered==0
            obs[j].update(trials=1,decision=int(decision),full=int(delivered==mask),partial=int(decision and delivered!=mask))
    assert len(obs)==72 and sum(s["trials"] for s in obs.values())==240000
    for j,values in obs.items():
        assert all(values[k]==cells[j][k] for k in ("trials","decision","full","partial"))
    lat=json.loads((pack/"latency.json").read_bytes())
    assert [len(g["trials"]) for g in lat["graphs"]]==[200]*4
    print(json.dumps(dict(files=len(sums),sha256_manifest=sha(pack/"SHA256SUMS"),period_counts=counts,
                          nlos=dict(nlos),p2p_observed_splits=natural_splits,matched_qf_replays=len(cmp),
                          gap_sr_minus_milp=expected,all_models=len(audit["models"]),handshakes=240000,latency_pairs=800)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("pack","core","models","evaldir"):
        p.add_argument(arg,type=Path)
    verify(**vars(p.parse_args()))


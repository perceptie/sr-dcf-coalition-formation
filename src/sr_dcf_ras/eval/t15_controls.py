"""Controlled independent-link packet experiment and defensive protocol invariant receipts."""
import csv
import gzip
from itertools import product
import json
import math
import numpy as np
from sr_dcf_ras.tests.wireless_fixtures import drive,mac_checks
from sr_dcf_ras.wireless.lease import Proposal
from sr_dcf_ras.wireless.register import SiteWord
from t15_design import native
from t15_mission import OUT


def handshake():
    cells=list(product((2,3,4),(0.,.1,.2,.3,.4,.5),range(4)))
    rows=[]
    with gzip.open(OUT/"controlled_handshakes.csv.gz","wt",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("cell","trial","propose_received","acks_received","commit_0","commit_1","commit_2","commit_3"))
        for j,(k,p,retries) in enumerate(cells):
            n=3333+int(j%3==0)
            rng=np.random.default_rng([8120329,j])
            peers=k-1
            proposal=rng.random((n,peers))>=p
            acknowledged=proposal & (rng.random((n,peers))>=p)
            decision=acknowledged.all(1)
            copies=[decision[:,None] & (rng.random((n,peers))>=p) for _ in range(1+retries)]
            full=np.logical_or.reduce(copies).all(1)
            partial=decision & ~full
            weights=2**np.arange(peers)
            masks=[x.astype(np.int8)@weights for x in (proposal,acknowledged,*copies)]
            for tr,entry in enumerate(zip(*masks)):
                writer.writerow((j,tr,*entry,*(("",)*(3-retries))))
            truth_local=(1-p)**(2*peers)
            truth_full=truth_local*(1-p**(1+retries))**peers
            r=dict(cell=j,k=k,p=p,retries=retries,trials=n)
            for name,events,truth in (("decision",decision,truth_local),("full",full,truth_full),
                                       ("partial",partial,truth_local-truth_full)):
                r.update({name:int(events.sum()),name+"_theory":truth,name+"_error":float(events.mean()-truth)})
            r["tolerance"]=math.sqrt(math.log(2*len(cells)*3/.05)/(2*n))
            r["pass"]=max(abs(r[name+"_error"]) for name in ("decision","full","partial"))<=r["tolerance"]
            rows.append(r)
    assert sum(r["trials"] for r in rows)==240000
    return rows


def fixtures():
    skew=[]
    for phase,delta,guard in product(("boundary","grid"),(50,100),(False,True)):
        row,_=drive("qf",delta,guard,challenge=True,phase=phase)
        skew.append(row)
    ordering=[]
    for lost,variant in product((False,True),("qf","eager")):
        row,log=drive(variant,lost_ack=lost)
        ordering.append(dict(protocol=variant,lost_ack=lost,full=row["full"],orphan_grants=row["orphan_grants"],
                             count_acquire=sum(k=="acquire" for _,k,_ in log),
                             count_commit=sum(k in ("commit","repeat_commit") for _,k,_ in log),
                             count_piggy=sum(k=="piggy" for _,k,_ in log)))
        assert row["register_bytes"]==16 and row["full"]==int(not lost)
        assert row["orphan_grants"]==int(lost and variant=="eager")
    p=Proposal(0,0,1,(0,1),0,2000)
    other=Proposal(0,2,2,(2,3),0,2000)
    site=SiteWord()
    assert site.request(0,p,2000)=="granted" and site.request(5,p,2000)=="duplicate"
    assert site.request(5,other,2000)=="denied" and not site.commit(8,other)
    assert site.commit(10,p) and site.read()[2:]==(2000,1)
    site.finish()
    assert site.request(2200,other,4000)=="denied"
    # Supply known contradictory abstract observations to the diagnostic recorder.
    # The fixtures exercise its ground-truth labels independently of packet delivery.
    from sr_dcf_ras.wireless.stress import StressEnv
    from sr_dcf_ras.tests.wireless_fixtures import fixture
    f=fixture("p2p",near=True,two_sites=True)
    e=StressEnv(f.cfg,11,f.data,"p2p")
    for i in p.team:
        e.join(0,i,p)
    for i in other.team:
        e.join(0,i,other)
    first=dict(split_pairs=len(e.split_pairs),full_split_pairs=len(e.full_split_pairs))
    assert first==dict(split_pairs=1,full_split_pairs=1)
    e.join(0,0,Proposal(1,1,3,(0,1),0,2000))
    assert e.audit_count["double_booking"]==1
    return dict(clock=skew,ordered_commit=ordering,mac=mac_checks(),register_bytes=len(site.data),
                register_checks=["idempotent","mutual exclusion","stale epoch","matching commit","terminal"],
                observer_positive_control=dict(**first,double_booking=1,source="synthetic overlapping bindings"))


if __name__=="__main__":
    cases=handshake()
    result=dict(cells=cases,fixtures=fixtures(),total=sum(r["trials"] for r in cases),
                max_abs_full=max(abs(r["full_error"]) for r in cases),all_cells_in_joint_bound=all(r["pass"] for r in cases))
    (OUT/"wireless_controls.json").write_text(json.dumps(result,indent=2,default=native,allow_nan=False)+"\n")
    print(result["total"],result["max_abs_full"],result["all_cells_in_joint_bound"],flush=True)


"""Defensive lifecycle checks on the guarded in-memory robot simulator."""
from dataclasses import replace
import json
import io
import hashlib
from pathlib import Path
import unittest
import numpy as np
from sr_dcf_ras.tests.wireless_fixtures import fixture
from sr_dcf_ras.wireless.stress import StressEnv
from sr_dcf_ras.baselines.policies import GreedyStaged
from t15_design import native
from t15_wireless import OneAcquire
from t15_mission import OUT


def run(tries,condition):
    base=fixture("cas",near=True,two_sites=condition=="shared_robot")
    e=StressEnv(replace(base.cfg,horizon=30),731,base.data,"qf",delta_ms=100,guarded=True)
    if tries==1:
        e.radio=OneAcquire(e,e.radio.rng,False)
    omit={"lost_propose":{"propose"},"lost_ack":{"ack"},"lost_acquire":{"acquire"},
          "lost_ok":{"cas_ok"},"unmarked_commit":{"site_commit"},
          "partial_commit":{"commit","repeat_commit","piggy"}}.get(condition,set())
    counts={}
    queue=e.channel.queue
    def enqueue(t,kind,sender,recipients,payload):
        if kind in omit:
            counts[kind]=counts.get(kind,0)+1
            return
        queue(t,kind,sender,recipients,payload)
        if condition=="duplicates" and kind in ("cas_ok","site_commit","ack","commit"):
            queue(t,kind,sender,recipients,payload)
            counts[kind]=counts.get(kind,0)+1
    e.channel.queue=enqueue
    if condition=="partial_commit":
        transmit=e.radio.transmit
        def transmit_with_beacon(t,kind,*args,**kwargs):
            if kind=="piggy":
                counts[kind]=counts.get(kind,0)+1
                return
            transmit(t,kind,*args,**kwargs)
        e.radio.transmit=transmit_with_beacon
    if condition=="range_partition":
        e.cfg=replace(e.cfg,comm_radius=3.)
    if condition=="stage2_range":
        e.radio.inside=lambda i,u:False
    if condition=="stage2_eta":
        eligible=e.eligible
        e.eligible=lambda i,u,d: i!=0 and eligible(i,u,d)
    if condition=="stalled_service":
        nominal=e.actual_speeds
        e.actual_speeds=lambda: np.where(e.lock>=0,0.,nominal())
    agent=GreedyStaged()
    while e.t<e.cfg.horizon and not e.done.all():
        e.tick(agent)
    e.channel.flush(e.ms)
    stats=e.results()["protocol"]
    assert stats["double_booking"]==0 and stats["split_pairs"]==0
    assert all(len(s.data)==16 for s in e.radio.sites)
    if omit:
        assert sum(counts.values())>0
    if condition in ("lost_propose","lost_ack","stage2_range"):
        assert stats.get("site_grants",0)==0
    if condition=="lost_ok":
        assert stats.get("grants_without_decision",0)>0 and stats.get("local_commits",0)==0
    if condition=="partial_commit":
        assert stats.get("partial",0)>0
    if condition=="duplicates":
        assert sum(counts.values())>0 and stats.get("full",0)>0
    if condition=="stalled_service":
        assert e.timeouts>0
    return dict(acquire_tries=tries,case=condition,frames=counts,stats=stats,completed=int(e.done.sum()))


def verify_fences():
    path=OUT/"fenced_checks.json"
    version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if path.is_file() and json.loads(path.read_bytes()).get("source_sha256")==version:
        return
    conditions=("normal","range_partition","lost_propose","lost_ack","lost_acquire","lost_ok",
                "unmarked_commit","partial_commit","duplicates","stage2_range","stage2_eta","stalled_service","shared_robot")
    results=[run(tries,c) for tries in (1,2) for c in conditions]
    suite=unittest.defaultTestLoader.loadTestsFromName("sr_dcf_ras.tests.test_wireless")
    log=io.StringIO()
    checks=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    assert checks.wasSuccessful() and checks.testsRun==3,log.getvalue()
    receipt=dict(source_sha256=version,lifecycle=results,unified_tests=log.getvalue())
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(receipt,indent=2,default=native,allow_nan=False)+"\n")
    tmp.replace(path)
    print("guarded lifecycle checks",len(results),flush=True)


if __name__=="__main__":
    verify_fences()


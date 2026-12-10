"""Per-epoch instrumentation for the unmodified coupled simulator."""
from collections import Counter
import numpy as np

from sr_dcf_ras.coupled.stack import CoupledStack
from sr_dcf_ras.risk.gate import DecoupledTeamCens, StaticGate
from t67_common import ARMS

TIMEOUT = {"assembly_timeout","presence_interruption_timeout","fence_timeout"}


class AuditStack(CoupledStack):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.epochs = {}
        self.safety = Counter()

    def join(self,t,i,p):
        if p not in self.contracts:
            self.epochs[p] = dict(task=int(p.u),coordinator=int(p.c),epoch=int(p.epoch),
                team=list(p.team),start=t/1000,join_ms={},strict_root=not self.workflow.parents[p.u],
                task_done_at_bind=bool(self.done[p.u]),task_aborted_at_bind=bool(self.aborted[p.u]),
                parents_done_at_bind=all(self.done[j] for j in self.workflow.parents[p.u]))
            assert p.c in p.team and len(set(p.team))==len(p.team)
            assert self.q[p.u]<=len(p.team)<=self.K[p.u]
            assert (self.cap[list(p.team)].sum(0)>=self.req[p.u]).all()
        old=self.epochs[p]["join_ms"]
        assert i in p.team and i not in old
        old[i]=int(t)
        super().join(t,i,p)
        if self.mode=="cas":
            assert p in self.radio.grants
            assert t+self.robot_offsets[i]<p.f_robot
            assert p.f_robot-self.robot_offsets[i] <= p.f_robot+self.guard_ms-self.site_offsets[p.u]

    def contract_closed(self,p,c,reason):
        event=self.epochs[p]
        assert "end" not in event
        # WirelessEnv derives the reason from the global task-done bit. In the
        # P2P split-brain control a different epoch may have completed that task.
        if reason=="completed" and (c["joint"] is None or self.t-c["joint"]<self.service[p.u]-1e-9):
            assert self.mode=="p2p" and self.done[p.u]
            self.safety["other_epoch_completion_at_timeout"]+=1
            reason="presence_interruption_timeout" if c.get("previously_joint") else "assembly_timeout"
        active=self.gate.active[p]
        event.update(end=self.t,reason=reason,arrivals=dict(c["arrivals"]),joint_start=c["joint"],
                     nominal_or_health_base=active.base,predictions=active.predictions,
                     members_at_close=sorted(c["members"]))
        if reason=="completed":
            assert set(c["arrivals"])==set(p.team)
        super().contract_closed(p,c,reason)

    def proposals(self):
        records=[]
        for a in self.radio.audit.values():
            p=a.proposal
            assert p.c in p.team and len(p.team)==len(set(p.team))
            assert self.q[p.u]<=len(p.team)<=self.K[p.u] and (self.cap[list(p.team)].sum(0)>=self.req[p.u]).all()
            decision=a.decision
            state="pending_prepare" if decision is None else "full"
            if decision is None:
                if (self.mode=="cas" and p in self.radio.closed) or (self.mode=="p2p" and self.ms>=p.expiry):
                    state="abort"
                assert not a.received and p not in self.epochs
            else:
                assert p.start<=decision<p.expiry and p in self.epochs
                assert all(i in p.team and decision<=t<p.expiry for i,t in a.received.items())
                assert self.epochs[p]["join_ms"]==a.received
                if len(a.received)<len(p.team):
                    final=self.radio.last_peer_copy[p] if self.mode=="cas" else ((p.start+4*self.radio.h+999)//1000)*1000+self.radio.h
                    state="partial" if self.ms>=final else "pending_commit"
            grant=self.radio.grants.get(p) if self.mode=="cas" else None
            if self.mode=="cas" and decision is not None:
                assert (p.c,p.epoch) in self.radio.approved and grant is not None and grant<=decision
            records.append(dict(task=p.u,coordinator=p.c,epoch=p.epoch,team=p.team,start_ms=p.start,
                         expiry_ms=p.expiry,decision_ms=decision,received_ms=a.received,state=state,
                         site_grant_ms=grant,f_robot_ms=getattr(p,"f_robot",None),
                         abort_reason=self.radio.closed.get(p) if self.mode=="cas" else None,
                         root=not self.workflow.parents[p.u]))
        return records


def simulate(cell,cfg,data,actor):
    _, protocol, buffer=ARMS[cell.arm]
    risk=(DecoupledTeamCens(cfg.n,score="mult",target=cell.target,gamma_aci=.05,alpha_max=.30)
          if buffer is None else StaticGate(cfg.n,buffer))
    env=AuditStack(cfg,cell.seed,data,protocol=protocol,physics=cell.tier=="7c",risk=risk)
    out=env.run(actor)
    proposals=env.proposals()
    epochs=list(env.epochs.values())
    stats=out["protocol"]
    counts=Counter(a["state"] for a in proposals)
    closed=Counter(e["reason"] for e in epochs)
    assert all(counts[key]==stats.get(key,0) for key in ("full","partial","pending_prepare","pending_commit"))
    assert counts["abort"]==stats.get("aborts",0) and len(proposals)==stats.get("attempts",0)
    assert len(epochs)==stats.get("local_commits",0)==len(risk.events)
    assert not risk.active and all("reason" in e for e in epochs)
    assert sum(closed[t] for t in TIMEOUT)==env.timeouts
    assert closed["completed"]==int(env.done.sum())+stats.get("duplicate_service",0)
    assert out["physics_steps"]==(int(env.t*60) if cell.tier=="7c" else 0)
    env.workflow.refresh(env)
    children=env.workflow.children
    locked=int(np.isinf(env.release[children]).sum()) if children else 0
    deadlocked=int((env.aborted[children]&np.isinf(env.release[children])).sum()) if children else 0
    aggregates=dict(C=int(env.done.sum()),TO=int(env.timeouts),Dist=float(env.distance),
        contracts=len(epochs),resolved=sum(closed[t] for t in TIMEOUT)+closed["completed"],
        truncated=closed["mission_horizon"],partial=counts["partial"],full=counts["full"],
        pending_commit=counts["pending_commit"],attempts=len(proposals),
        partial_roots=sum(a["state"]=="partial" and a["root"] for a in proposals) if children else 0,
        groups=int(env.done.reshape(-1,3).all(1).sum()) if children else None,
        locked_descendants=locked,failed_parent_locked_descendants=deadlocked,
        zombie_site_s=stats.get("orphan_hold_ms",0)/1000,double_bookings=stats["double_booking"],
        split_brains=stats["split_pairs"],duplicate_service=stats.get("duplicate_service",0),
        voted_on_aborted=sum(e["task_aborted_at_bind"] for e in epochs),
        repeated_task_timeouts=int(np.maximum(0,env.task_timeouts-1).sum()),
        predecessor_violations=sum(not e["parents_done_at_bind"] for e in epochs),
        post_completion_bindings=sum(e["task_done_at_bind"] for e in epochs),
        **env.safety)
    return dict(metrics=aggregates,contracts=epochs,proposals=proposals,simulator=out,
        fault_at_s=env.fault[0],fault_robots=list(env.fault[1]),end_s=env.t,
        static_buffer_s=buffer,protocol=protocol,ACI="Mult" if buffer is None else None,
        speed_ratio=env.speed_id.rho,task_done=env.done,task_aborted=env.aborted,
        task_timeouts=env.task_timeouts,robot_offsets_ms=env.robot_offsets,site_offsets_ms=env.site_offsets)


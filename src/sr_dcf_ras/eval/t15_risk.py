"""Oracle Phase 2 with post-actor team gates; no radio events enter Tier 3."""
from dataclasses import replace
import numpy as np
from sr_dcf_ras.env.mrta_env import Env,RHO,best_team
from sr_dcf_ras.risk.gate import ClosedLoopTC,DecoupledTeamCens,GateOnly,StaticGate


class ObservedMemberGate(GateOnly):
    """Fit member residuals / ACI on observed arrivals only in this uncensored control."""
    def close(self,key,reason,at=None):
        c=self.active.pop(key)
        self.events.append(dict(reason=reason,observed=len(c.arrivals),missing=len(c.base)-len(c.arrivals)))


def make_gate(n,setting):
    if setting.startswith("static-"):
        return StaticGate(n,buffer=float(setting.split("-")[1]))
    if setting=="member":
        return ObservedMemberGate(n,score="add",target=.10)
    if setting=="closed":
        return ClosedLoopTC(n,score="add",target=.10)
    if setting.startswith("phase"):
        return DecoupledTeamCens(n,phases=(int(setting[-1])-1,))
    _,score,target,aci=setting.split("-")
    return DecoupledTeamCens(n,score=score,target=float(target),gamma_aci=.05 if aci=="tight" else .02,
                             alpha_max=.30 if aci=="tight" else .50,alpha_min=.005)


class RiskEnv(Env):
    def __init__(self,case,setting,cfg,data):
        buffer=float(setting.split("-")[1]) if setting.startswith("static-") else .5
        super().__init__(replace(cfg,buffer=buffer),case.seed,data)
        self.gate=make_gate(self.n,setting)
        self.speed_id=self.gate.speed
        self.actor_health=self.gate.actor_health
        self.regime=case.suite
        self.records=[]
        self.open_records={}
        self.id_updates=[]
        if self.regime.startswith("NS-2"):
            self.fault=(30,sorted(np.random.default_rng(case.seed+910001).choice(self.n,2,replace=False).tolist()))

    def prepare(self):
        before=self.speed_id.updates.copy() if self.fault else None
        super().prepare()
        if self.fault:
            for phase,i in zip(*np.nonzero(self.speed_id.updates-before)):
                self.id_updates.append((self.t,int(i),int(phase),float(self.speed_id.rho[i])))

    def actual_speeds(self):
        speeds=super().actual_speeds()
        if self.regime=="NS-1" and self.t>=50:
            speeds*=np.where(self.noise_rng.random(self.n)<.4,.5,1.)
        return speeds

    def finish_decision(self,agent,old,free):
        # Gate once after all local actors choose. Preserve the nominal cover tie breaker.
        comparing=(old>=0)&(self.lock<0)
        self.revisions+=int(np.sum(comparing & (self.stage!=old)))
        self.opportunities+=int(comparing.sum())
        self.last_actions={int(i):int(self.stage[i]) for i in free}
        for u in np.unique(self.stage[free]):
            if u<0 or not self.open[u]:
                continue
            pool=free[self.stage[free]==u]
            feasible=self.gate.predict(self.eta[pool,u],pool)<=self.cfg.window+1e-9
            team=best_team(pool[feasible],self.cap,self.req[u],self.q[u],self.K[u],self.eta[:,u])
            if team:
                self.bind(int(u),list(team))
        self.ticks+=1

    def bind(self,u,team):
        super().bind(u,team)
        self.gate.bind(u,team,self.eta[team,u],self.t,self.cfg.window)
        rec=dict(task=u,team=[int(i) for i in team],start=self.t,alpha=self.gate.alpha)
        self.records.append(rec)
        self.open_records[u]=rec
        # Members already in the service disk at grant have zero arrival lag.
        for i in team:
            if np.linalg.norm(self.pos[i]-self.sites[u])<=RHO:
                self.gate.arrive(u,i,self.t)

    def close_gate(self,u,why):
        self.gate.close(u,why,self.t)
        self.open_records.pop(u).update(end=self.t,reason=why,feedback=self.gate.events[-1])
        
    def settle(self):
        prior=tuple(self.active.items())
        super().settle()
        for u,c in prior:
            tracked=self.gate.active[u]
            for i,at in c["arrivals"].items():
                if i not in tracked.arrivals:
                    self.gate.arrive(u,i,at)
            if u not in self.active:
                self.close_gate(u,"completed" if self.done[u] else "assembly_timeout")

    def detection(self):
        if self.fault is None:
            return {}
        onset,faults=self.fault
        detections=[]
        for i in range(self.n):
            streak=0
            found=None
            for t,robot,phase,rho in self.id_updates:
                if robot!=i or t<=onset:
                    continue
                streak=streak+1 if rho<.7 else 0
                if streak==3:
                    used=any(x["start"]<t and x["end"]>onset and i in x["team"] for x in self.records)
                    found=dict(time=t,latency=t-onset,phase=phase,precontract=not used)
                    break
            detections.append(dict(robot=i,fault=i in faults,detected=found))
        positives=[x["detected"] for x in detections if x["fault"] and x["detected"]]
        return dict(faults=len(faults),fault_detections=len(positives),healthy=self.n-len(faults),
                    healthy_fp=sum(x["detected"] is not None for x in detections if not x["fault"]),
                    detected_precontract=sum(x["precontract"] for x in positives),
                    latencies=[x["latency"] for x in positives],diagnoses=detections)


def risk_mission(case,method,cfg,data,agent):
    e=RiskEnv(case,method.setting,cfg,data)
    while e.t<cfg.horizon and not e.done.all():
        e.step(agent)
    for u in list(e.gate.active):
        e.close_gate(u,"mission_horizon")
    assert not e.open_records and sum(r["reason"]=="assembly_timeout" for r in e.records)==e.timeouts
    return dict(e.metrics(),contracts=len(e.records),horizon_contracts=sum(r["reason"]=="mission_horizon" for r in e.records),
                risk_contracts=e.records,phase_updates=e.speed_id.updates.sum(1).tolist(),**e.detection())


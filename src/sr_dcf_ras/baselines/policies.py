"""Shared deterministic heuristic policies and learned-policy adapter."""
from contextlib import ExitStack
import itertools
import math
import os
import signal
import subprocess

import time
from pathlib import Path
import numpy as np
from ..env.mrta_env import best_team, RHO

class NativeAuction:
    staged=False
    legacy=True
    gate='none'
    patrol=False
    def choose(self,e,i):
        mask=e.known_open[i] & e.overlap[i] & (e.t+e.eu[i]/e.v[i]+e.service<=e.deadline+1e-9)
        if self.gate=='straight0':
            mask &= np.ceil(np.maximum(0,e.eu[i]-RHO)/e.v[i])<=e.cfg.window
        elif self.gate=='path0':
            screen=e.eta[i].copy()
            if e.cfg.size==16 and e.cfg.layout in ('open','rooms','aisles'):
                from ..env.maps import GridWorld
                if not hasattr(e,'original_map'):
                    e.original_map=GridWorld(e.cfg.layout)
                # Shortest grid path ties can change the continuous first segment by at most twice
                # the start-to-grid displacement. Recheck ambiguous threshold cases.
                for u in np.flatnonzero(mask & (np.abs(screen-e.cfg.window)<=.75/e.v[i]) & (e.eu[i]>RHO)):
                    route=e.original_map.route(e.pos[i],e.sites[u])
                    points=[e.pos[i],*route[1:],e.sites[u]]
                    screen[u]=max(0,sum(math.dist(a,b) for a,b in zip(points,points[1:]))-RHO)/e.v[i]
            mask &= np.ceil(screen)<=e.cfg.window
        utility=e.reward/(1+e.eu[i]/e.v[i]+e.service)
        return int(np.argmax(np.where(mask,utility,-np.inf))) if mask.any() else -1

class ScreenedEuc(NativeAuction):
    gate='straight0'
class ScreenedAStar(NativeAuction):
    gate='path0'
class ScreenedPatrol(ScreenedAStar):
    patrol=True

class GreedyStaged:
    staged=True
    def choose(self,e,i):
        mask=e.mask(i)
        score=e.reward/(1+e.eta[i]+e.service)
        return int(np.argmax(np.where(mask,score,-np.inf))) if mask.any() else -1

class IntentionGreedyStaged(GreedyStaged):
    def choose(self,e,i):
        mask=e.mask(i)
        if not mask.any():
            return -1
        intents=e.intentions(i)
        intents[i]=-1
        peers=np.flatnonzero(intents>=0)
        count=np.bincount(intents[peers],minlength=e.m)
        supply=np.zeros_like(e.req)
        eta_sum=np.zeros(e.m)
        if len(peers):
            np.add.at(supply,intents[peers],e.cap[peers])
            np.add.at(eta_sum,intents[peers],e.eta[peers,intents[peers]])
        residual=np.maximum(0,e.req-supply)
        gain=np.minimum(residual,e.cap[i]).sum(-1)
        useful=(gain>0)|(count<e.q)
        mask &= useful & (count<e.K)
        if not mask.any():
            return -1
        mismatch=np.where(count>0,np.abs(e.eta[i]-eta_sum/np.maximum(1,count)),0)
        waste=e.cap[i].sum()-gain
        # Reward coalitions that this agent can finish; retain an open slot for an essential skill.
        resulting=np.maximum(0,residual-e.cap[i]).sum(-1)
        finish=(resulting==0)&(count+1>=e.q)
        mask &= ~((count+1>=e.K)&(resulting>0))
        score=e.reward*(1+.65*gain/np.maximum(1,residual.sum(-1))+.45*finish+.10*(count>0))/(1+e.service+e.eta[i]+.45*mismatch+.35*waste)
        return int(np.argmax(np.where(mask,score,-np.inf))) if mask.any() else -1

class PCFARev:
    """One-tick project managers solicit visible skill bids and resolve conflicting offers."""
    staged=False
    def joint(self,e,free):
        proposals=[]
        for u in np.flatnonzero(e.open):
            candidates=free[e.visible[free,u]&e.overlap[free,u]&(e.t+e.eta[free,u]+e.service[u]<=e.deadline[u])]
            if len(candidates)<e.q[u]:
                continue
            manager=min(candidates,key=lambda i:(e.eta[i,u],i))
            pool=candidates[e.comm[manager,candidates] & e.comm[candidates,manager]]
            team=best_team(pool,e.cap,e.req[u],e.q[u],e.K[u],e.eta[:,u])
            if team:
                eta=e.eta[list(team),u]
                utility=e.reward[u]/(1+max(eta)+e.service[u]+np.mean(max(eta)-eta))
                proposals.append((-utility,u,team))
        chosen={}
        for _,u,team in sorted(proposals):
            if all(i not in chosen for i in team):
                chosen.update((i,u) for i in team)
        return chosen

class RollingMILP:
    """Rolling weighted set packing over feasible coalitions, including out-of-window staging."""
    staged=True
    def joint(self,e,free):
        # All supported entry points call policies on the process main thread.
        # Bound Python model construction and CBC together, including cleanup headroom.
        prior=signal.getsignal(signal.SIGALRM)
        e.milp_incumbent={}
        def deadline(signum,frame):
            raise TimeoutError('rolling decision budget expired')
        signal.signal(signal.SIGALRM,deadline)
        start=time.monotonic()
        signal.setitimer(signal.ITIMER_REAL,.94)
        try:
            return self.solve(e,free)
        except TimeoutError:
            e.milp_deadlines=getattr(e,'milp_deadlines',0)+1
            return e.milp_incumbent
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,prior)
            elapsed_ms=1000*(time.monotonic()-start)
            e.milp_max_ms=max(getattr(e,'milp_max_ms',0),elapsed_ms)
            if elapsed_ms>940:
                e.milp_wall_overruns=getattr(e,'milp_wall_overruns',0)+1
    def solve(self,e,free):
        import pulp
        start=time.monotonic()
        deadline=start+.90
        if len(free)<2:
            return {}
        options=[]
        for u in np.flatnonzero(e.open):
            pool=free[e.overlap[free,u] & (e.t+e.eta[free,u]+e.service[u]<=e.deadline[u])]
            for k in range(int(e.q[u]),min(len(pool),int(e.K[u]))+1):
                for team in itertools.combinations(pool,k):
                    if time.monotonic()>start+.30:
                        break
                    supply=e.cap[list(team)].sum(0)
                    if (supply<e.req[u]).any():
                        continue
                    eta=e.eta[list(team),u]
                    score=e.reward[u]/(1+max(eta)+e.service[u]+.12*sum(eta)+.25*(supply-e.req[u]).sum())
                    options.append((float(score),int(u),team))
                if time.monotonic()>start+.30:
                    break
            if time.monotonic()>start+.30:
                break
        if not options:
            return {}
        options.sort(reverse=True)
        def unpack(selected):
            return {i:u for _,u,team in selected for i in team}
        used=set()
        tasks=set()
        greedy=[]
        for opt in options:
            _,u,team=opt
            if u not in tasks and not used.intersection(team):
                greedy.append(opt)
                used.update(team)
                tasks.add(u)
        e.milp_incumbent=unpack(greedy)
        max_task={}
        for score,u,_ in options:
            max_task.setdefault(u,score)
        if abs(sum(x[0] for x in greedy)-sum(max_task.values()))<1e-9:
            return unpack(greedy)
        prob=pulp.LpProblem('rolling',pulp.LpMaximize)
        vars=[pulp.LpVariable('x'+str(j),cat='Binary') for j in range(len(options))]
        prob+=pulp.lpSum(v*opt[0] for v,opt in zip(vars,options))
        for u in max_task:
            prob+=pulp.lpSum(v for v,(_,task,_) in zip(vars,options) if task==u)<=1
        for i in free:
            prob+=pulp.lpSum(v for v,(_,_,team) in zip(vars,options) if i in team)<=1
        # Bound subprocess wall time, including CBC startup. A verified feasible incumbent
        # remains available on timeout, fractional relaxation, or no integer solution.
        # Anonymous RAM files keep per-tick CBC exchange independent of disk/writeback load.
        with ExitStack() as stack:
            mfd=os.memfd_create('rolling-mps')
            stack.callback(os.close,mfd)
            sfd=os.memfd_create('rolling-solution')
            stack.callback(os.close,sfd)
            lp=Path(f'/proc/self/fd/{mfd}')
            sol=Path(f'/proc/self/fd/{sfd}')
            prob.writeMPS(str(lp))
            remaining=deadline-time.monotonic()-.012
            if remaining<=0:
                return unpack(greedy)
            solver_start=time.monotonic()
            process=subprocess.Popen([pulp.PULP_CBC_CMD().path,str(lp),'-max','-threads','1','-seconds',str(max(.001,remaining-.02)),
                                      '-solve','-solution',str(sol)],pass_fds=(mfd,sfd),
                                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            e.milp_solves=getattr(e,'milp_solves',0)+1
            try:
                process.wait(timeout=max(.001,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                e.milp_cbc_wait_timeouts=getattr(e,'milp_cbc_wait_timeouts',0)+1
                return unpack(greedy)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                if hasattr(e,'milp_cbc_samples'):
                    e.milp_cbc_samples.append((time.monotonic()-solver_start)*1000)
            if sol.stat().st_size:
                _,vals,*_=pulp.PULP_CBC_CMD().readsol_LP(str(sol),prob,vars)
                if all(abs(v-round(v))<1e-5 for v in vals.values()):
                    selected=[opt for v,opt in zip(vars,options) if vals.get(v.name,0)>.5]
                    robots=[i for _,_,team in selected for i in team]
                    if len(robots)==len(set(robots)) and len({u for _,u,_ in selected})==len(selected) and sum(x[0] for x in selected)>=sum(x[0] for x in greedy):
                        if sum(x[0] for x in selected)>sum(x[0] for x in greedy)+1e-8:
                            e.milp_improved=getattr(e,'milp_improved',0)+1
                        return unpack(selected)
        return unpack(greedy)

class Learned:
    def __init__(self,actor,kind='SR-DCF',ablation='none',sample=False,rng=None):
        self.actor,self.kind,self.ablation,self.sample=actor,kind,ablation,sample
        self.staged=kind=='SR-DCF' and ablation!='no_staging'
        self.rng=rng
        self.records=None
    def choose(self,e,i):
        from ..env.observations import observation
        ids,obs=observation(e,i,self.ablation,self.kind)
        if not len(ids) or not obs['mask'].any():
            return -1
        logits=self.actor(obs)
        if self.sample:
            p=np.exp(logits-logits.max())
            p/=p.sum()
            action=int(self.rng.choice(len(p),p=p))
            if self.records is not None:
                self.records.append((obs,action,float(np.log(max(1e-30,p[action])))))
        else:
            action=int(logits.argmax())
        return int(ids[action]) if action<len(ids) else -1

class HeteroMRTAAdapt(Learned):
    def __init__(self,actor,**kwargs):
        super().__init__(actor,kind='HeteroMRTAAdapt',**kwargs)

RULES={cls.__name__:cls for cls in (NativeAuction,ScreenedEuc,ScreenedAStar,ScreenedPatrol,PCFARev,
                                    GreedyStaged,IntentionGreedyStaged,RollingMILP)}


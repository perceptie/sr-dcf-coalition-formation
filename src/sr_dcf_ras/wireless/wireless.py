"""Wireless mission integration. Epoch records observe bindings and score physical
service. Election, ACK, retry, and receipt never consult these records.
"""
from collections import Counter
import math
import numpy as np
from ..env.mrta_env import Env, RHO
from ..env.metrics import completed_costs
from .lease import Radio2PC, Beacon

class WirelessEnv(Env):
    def __init__(self,cfg,seed,data,h,retries,delta):
        super().__init__(cfg,seed,data)
        self.radio=Radio2PC(self,round(1000*h),retries,delta,np.random.default_rng(seed+4500007))
        self.ms=0
        self.contracts={}
        self.audit_count=Counter()
        self.split_pairs=set()
        self.full_split_pairs=set()
        self.first_split=None
        self.first_partial_timeout=None

    def eligible(self,i,u,delta):
        if math.dist(self.pos[i],self.sites[u])<=RHO:
            return True
        d=self.map.distances(self.pos[i:i+1],self.sites[u:u+1])[0,0]
        return max(0.,d-RHO)/self.v[i]<=self.cfg.window-delta+1e-9

    def bound_header(self,i):
        p=self.radio.bound[i]
        return self.contracts[p]

    def join(self,t,i,p):
        # Record independently by epoch, so two coalitions may own the same task.
        con=self.contracts.setdefault(p,dict(members=set(),start=t/1000,arrivals={},joint=None))
        con['members'].add(i)
        self.lock[i]=p.u
        self.stage[i]=-1
        self.awarded[p.u]=True
        angle=2*math.pi*p.team.index(i)/len(p.team)
        self.set_goal(i,self.sites[p.u]+.36*np.array([math.cos(angle),math.sin(angle)]))
        if sum(i in v['members'] for v in self.contracts.values())>1:
            self.audit_count['double_booking']+=1
        for other,v in self.contracts.items():
            if other.u!=p.u or other==p or not con['members'].isdisjoint(v['members']):
                continue
            pair=tuple(sorted(((p.c,p.epoch),(other.c,other.epoch))))
            self.split_pairs.add(pair)
            if len(con['members'])==len(p.team) and len(v['members'])==len(other.team):
                self.full_split_pairs.add(pair)
            if self.first_split is None:
                self.first_split=dict(t=t/1000,task=p.u,epochs=pair,
                                      received=[sorted(con['members']),sorted(v['members'])],
                                      target_teams=[p.team,other.team])

    def take_actions(self,policy):
        assert not self.active     # Never advertise global reservations through task status.
        self.prepare()
        for j,p in enumerate(self.radio.bound):
            if p is not None:
                heard=self.comm[:,j]
                self.known_open[heard,p.u]=False
                self.status_memory[heard,p.u]=2
        old=self.stage.copy()
        free=np.array([i for i in range(self.n) if self.radio.lease[i] is None and self.radio.bound[i] is None],int)
        if hasattr(policy,'joint'):
            choices=policy.joint(self,free)
            self.stage[free]=[choices.get(int(i),-1) for i in free]
        else:
            for i in self.rng.permutation(free):
                self.stage[i]=policy.choose(self,int(i))
        comparing=(old>=0)&(self.lock<0)
        self.revisions+=int(np.sum(comparing & (self.stage!=old)))
        self.opportunities+=int(comparing.sum())
        beacons=[]
        for i in range(self.n):
            lease,bound=self.radio.lease[i],self.radio.bound[i]
            phase='BOUND' if bound else ('LEASE' if lease else 'FREE')
            target=int(self.stage[i]) if phase=='FREE' else (bound or lease).u
            if lease and policy.staged:
                self.stage[i]=target
            eta=self.broadcast_eta(i,target) if target>=0 else math.inf
            if getattr(self, 'half_range', False) and phase == 'FREE' and target >= 0:
                if math.dist(self.pos[i],self.sites[target]) > self.cfg.comm_radius / 2:
                    phase = 'GATED'
            beacons.append(Beacon(i,target,eta,tuple(self.cap[i]),phase))
        self.radio.on_beacons(self.ms,beacons,self.comm)
        if not policy.staged:
            self.stage[:]=-1
        self.free_goals(policy)
        self.ticks+=1

    def broadcast_eta(self, robot, task):
        return float(self.eta[robot,task])

    def first_arrival(self, proposal, robot, at):
        pass

    def contract_closed(self, proposal, contract, reason):
        pass

    def record_timeout(self, task):
        self.timeouts += 1
        self.task_timeouts[task] += 1
        if self.cfg.max_task_timeouts is not None and self.task_timeouts[task] >= self.cfg.max_task_timeouts:
            self.aborted[task] = True

    def settle_epochs(self):
        for p,con in list(self.contracts.items()):
            members=con['members']
            inside=[i for i in members if math.dist(self.pos[i],self.sites[p.u])<=RHO]
            for i in inside:
                if i not in con['arrivals']:
                    con['arrivals'][i] = self.t
                    self.first_arrival(p, i, self.t)
            if len(inside)==len(p.team):
                if con['joint'] is None:
                    con['joint']=self.t
                    con['previously_joint']=True
            else:
                con['joint']=None
            if con['joint'] is not None and self.t-con['joint']>=self.service[p.u]-1e-9 and self.t<=self.deadline[p.u]:
                if self.done[p.u]:
                    self.audit_count['duplicate_service']+=1
                else:
                    self.done[p.u]=True
                    w,a=completed_costs(list(con['arrivals'].values()),self.cap,p.team,self.req[p.u])
                    self.wait+=w
                    self.waste+=a
            elif con['joint'] is None and self.t-con['start']>=self.cfg.window-1e-9:
                self.record_timeout(p.u)
                if len(members)<len(p.team):
                    self.audit_count['partial_timeout']+=1
                    if self.first_partial_timeout is None:
                        self.first_partial_timeout=dict(task=p.u,t=self.t,start=con['start'],
                                                        team=p.team,received=sorted(members))
            else:
                continue
            reason = 'completed' if self.done[p.u] else ('presence_interruption_timeout' if con.get('previously_joint') else 'assembly_timeout')
            self.contract_closed(p, con, reason)
            for i in members:
                assert self.radio.bound[i]==p
                self.radio.bound[i]=None
                self.lock[i]=-1
                self.set_goal(i,None)
            del self.contracts[p]

    def move_until(self,end,speeds):
        dt=(end-self.ms)/1000
        self.reserved+=dt*sum(x is not None for x in self.radio.bound)
        for i,route in enumerate(self.routes):
            budget=dt*speeds[i]
            while route and budget>1e-9:
                dx,dy=route[0][0]-self.pos[i,0],route[0][1]-self.pos[i,1]
                length=math.hypot(dx,dy)
                move=min(length,budget)
                if length<=budget:
                    self.pos[i]=route.pop(0)
                else:
                    self.pos[i,0]+=dx*move/length
                    self.pos[i,1]+=dy*move/length
                budget-=move
                self.distance+=move
                if self.lock[i]<0:
                    self.idle_distance+=move
        self.ms=end
        self.t=end/1000

    def tick(self,policy):
        self.take_actions(policy)
        neighborhood=(np.linalg.norm(self.pos[:,None]-self.pos,axis=-1)<.85).sum(1)-1
        speeds=self.v/(1+self.cfg.congestion*neighborhood)
        end=self.ms+1000
        while self.ms<end:
            quarter=(self.ms//250+1)*250
            # An expiry between decision ticks must be effective at the next
            # packet boundary, even if no other robot observes that expiry.
            event=self.radio.queue[0][0] if self.radio.queue else end
            self.move_until(min(event,quarter,end),speeds)
            self.radio.process(self.ms)
            if not self.ms%250:
                self.settle_epochs()

    def results(self):
        row=self.metrics()
        out={k:row[k] for k in ('completed','task_value','assembly_timeouts','never_awarded','fleet_distance','reserved_robot_seconds')}
        stats=self.radio.stats(self.ms)
        stats.update(self.audit_count)
        stats.update(split_pairs=len(self.split_pairs),full_split_pairs=len(self.full_split_pairs),
                     double_booking=self.audit_count['double_booking'])
        stats['physical_tx']=sum(stats.get('tx_'+x,0) for x in ('propose','ack','commit','repeat_commit'))+stats['beacon']
        stats['robot_seconds']=self.n*self.t
        return dict(out,protocol=stats,first_split=self.first_split,first_partial_timeout=self.first_partial_timeout)


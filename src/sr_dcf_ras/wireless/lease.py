"""Local receiver handlers and an event-driven directed broadcast radio.

Integer milliseconds are simulation time. Audit state is write-only to protocol
decisions. The coordinator owns its ACK set; recipients know only their ballot.
"""
from collections import Counter
from dataclasses import dataclass, field
import heapq
import itertools
import math
import numpy as np

@dataclass(frozen=True)
class Proposal:
    u: int
    c: int
    epoch: int
    team: tuple
    start: int
    expiry: int

@dataclass
class Attempt:
    proposal: Proposal
    acks: set = field(default_factory=set)
    received: dict = field(default_factory=dict)
    decision: int | None = None

@dataclass(frozen=True)
class Beacon:
    robot: int
    task: int
    eta: float
    cap: tuple
    phase: str

def coalition(peers, c, req, q, limit):
    """Minimum cardinality, then bottleneck ETA, excess skills and robot IDs."""
    peers = sorted(peers,key=lambda b:b.robot)
    for size in range(int(q), min(len(peers),int(limit))+1):
        covers=[]
        for members in itertools.combinations(peers,size):
            ids=tuple(b.robot for b in members)
            if c not in ids:
                continue
            supply=tuple(map(sum,zip(*(b.cap for b in members))))
            if all(a>=b for a,b in zip(supply,req)):
                covers.append((max(b.eta for b in members),sum(supply)-sum(req),ids))
        if covers:
            return min(covers)[-1]
    return ()

class Radio2PC:
    def __init__(self, host, h, retries, delta, rng):
        self.host, self.h, self.retries, self.delta, self.rng = host,h,retries,delta,rng
        self.lease=[None]*host.n
        self.bound=[None]*host.n
        self.epochs=[0]*host.n
        self.pending={}       # local (coordinator, epoch) ACK inboxes
        self.audit={}         # measurement only
        self.queue=[]
        self.serial=itertools.count()
        self.piggy={}
        self.count=Counter()

    def expire(self,t):
        for i,p in enumerate(self.lease):
            if p is not None and t>=p.expiry:
                self.lease[i]=None
                self.pending.pop((i,p.epoch),None) if i==p.c else None
                self.count['lease_expiries']+=1

    def arm(self,t,kind,*args):
        heapq.heappush(self.queue,(t,next(self.serial),kind,args))

    def transmit(self,t,kind,sender,recipients,p,heard=None,copy=0):
        self.count['tx_'+kind]+=1
        for j in recipients:
            if j==sender:
                continue
            self.count['links_'+kind]+=1
            if heard is None:
                if math.dist(self.host.pos[sender],self.host.pos[j])>self.host.cfg.comm_radius:
                    self.count['range_'+kind]+=1
                    continue
                if self.rng.random()<self.host.cfg.packet_loss:
                    self.count['loss_'+kind]+=1
                    continue
            elif not heard[j,sender]:
                self.count['miss_piggy_link']+=1
                continue
            self.arm(t+self.h,kind,sender,j,p,copy)

    def elect(self,t,c,inbox):
        own=inbox[c]
        if own.phase!='FREE' or own.task<0 or own.eta>self.host.cfg.window-self.delta+1e-9:
            return
        group=[b for b in inbox.values() if b.phase=='FREE' and b.task==own.task
               and b.eta<=self.host.cfg.window-self.delta+1e-9]
        if c!=min(b.robot for b in group):
            return
        u=own.task
        team=coalition(group,c,self.host.req[u],self.host.q[u],self.host.K[u])
        if not team:
            return
        self.epochs[c]+=1
        final_send=((t+4*self.h+999)//1000)*1000 if self.retries else t+2*self.h
        p=Proposal(u,c,self.epochs[c],team,t,final_send+2*self.h)
        key=(c,p.epoch)
        self.lease[c]=p
        self.pending[key]={c}
        self.audit[key]=Attempt(p)
        self.transmit(t,'propose',c,team,p)

    def on_beacons(self,t,beacons,heard):
        # A packet's body uses the same directed link as its carrier beacon.
        self.count['beacon']+=self.host.n
        for p in self.piggy.pop(t,[]):
            self.transmit(t,'piggy',p.c,p.team,p,heard,copy=2)
        for c in range(self.host.n):
            inbox={b.robot:b for b in beacons if heard[c,b.robot]}
            self.elect(t,c,inbox)

    def bind(self,t,i,p):
        if self.lease[i]!=p or self.bound[i] is not None or t>=p.expiry:
            self.count['rejected_stale_commit']+=1
            return
        self.bound[i]=p
        self.lease[i]=None
        self.audit[p.c,p.epoch].received[i]=t
        self.host.join(t,i,p)

    def process(self,t):
        self.expire(t)
        while self.queue and self.queue[0][0]==t:
            _,_,kind,args=heapq.heappop(self.queue)
            if kind=='repeat':
                p,=args
                self.transmit(t,'repeat_commit',p.c,p.team,p,copy=1)
                continue
            sender,i,p,copy=args
            key=(p.c,p.epoch)
            if kind=='propose':
                if (t<p.expiry and self.lease[i] is None and self.bound[i] is None
                        and self.host.eligible(i,p.u,self.delta)):
                    self.lease[i]=p
                    self.transmit(t,'ack',i,(p.c,),p)
                else:
                    self.count['nack_silent']+=1
            elif kind=='ack':
                if self.lease[i]!=p or t>=p.expiry or key not in self.pending:
                    continue
                acks=self.pending[key]
                acks.add(sender)
                if len(acks)==len(p.team):
                    del self.pending[key]
                    self.audit[key].decision=t
                    self.bind(t,i,p)
                    self.transmit(t,'commit',i,p.team,p)
                    if self.retries:
                        self.arm(t+self.h,'repeat',p)
                        piggy_t=((t+2*self.h+999)//1000)*1000
                        self.piggy.setdefault(piggy_t,[]).append(p)
            else:
                if self.bound[i]!=p:
                    self.bind(t,i,p)

    def stats(self,end):
        out=Counter(self.count)
        for a in self.audit.values():
            p=a.proposal
            out['attempts']+=1
            if a.decision is None:
                out['aborts' if end>=p.expiry else 'pending_prepare']+=1
                continue
            out['local_commits']+=1
            out['local_ms']+=a.decision-p.start
            first=a.decision+self.h
            if end>=first and sum(t<=first for t in a.received.values())<len(p.team):
                out['partial_first']+=1
            if len(a.received)==len(p.team):
                out['full']+=1
                out['full_ms']+=max(a.received.values())-p.start
            else:
                # Final possible delivery can be before expiry. Open attempts
                # at the horizon are censored only while a copy could still arrive.
                final=((p.start+4*self.h+999)//1000)*1000+self.h if self.retries else first
                out['partial' if end>=final else 'pending_commit']+=1
        assert out['attempts']==out['aborts']+out['pending_prepare']+out['local_commits']
        assert out['local_commits']==out['full']+out['partial']+out['pending_commit']
        return dict(out)


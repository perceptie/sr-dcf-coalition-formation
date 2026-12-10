"""One-second allocation clock with reversible staging and binding contracts."""
import itertools
import math
import time
from dataclasses import dataclass
import numpy as np
from .maps import get_map
from .workflow import Workflow, parents_for
from ..risk.gate import SpeedID
from ..env.metrics import completed_costs

RHO=.75
GAMMA=.985

def mission_buffer(window):
    return min(1.5,max(.5,.125*window))

@dataclass(frozen=True)
class Config:
    layout:str='rooms'
    n:int=8
    m:int=12
    window:float=8
    topology:str='flat'
    skills:int=4
    mode:str='BT'
    arrivals:str='wave'
    size:int=16
    horizon:int=120
    buffer:float=.5
    view_radius:float=math.inf
    comm_radius:float=math.inf
    packet_loss:float=0.
    congestion:float=.10
    drop_prob:float=0.
    varying_speed:bool=False
    varying_service:bool=False
    scarce:bool=False
    lifetime:tuple | None=None
    timeout_cooldown:float=0.
    max_task_timeouts:int | None=None

    def __post_init__(self):
        if not math.isfinite(self.timeout_cooldown) or self.timeout_cooldown < 0:
            raise ValueError('timeout_cooldown must be finite and nonnegative')
        if self.max_task_timeouts is not None and (type(self.max_task_timeouts) is not int or self.max_task_timeouts < 1):
            raise ValueError('max_task_timeouts must be a positive integer or None')

def scenario(cfg,seed):
    world=get_map(cfg.layout,cfg.size)
    rng=np.random.default_rng(seed)
    starts=world.sample(seed*211+9,cfg.n,1.1)
    interior=[tuple(p) for p in world.xy if all(world.clear((p[0]+a,p[1]+b))
              for a,b in ((.65,0),(-.65,0),(0,.65),(0,-.65)))]
    rng.shuffle(interior)
    sites=[]
    for p in interior:
        if all(math.dist(p,x)>=1.1 for x in sites):
            sites.append(p)
            if len(sites)==cfg.m:
                break
    if len(sites)<cfg.m:
        raise ValueError('insufficient task sites')
    caps=(rng.random((cfg.n,cfg.skills))<.33).astype(int)
    caps[np.arange(cfg.n),np.arange(cfg.n)%cfg.skills]=1
    if cfg.scarce:
        caps[:,-1]=0
        caps[:2,-1]=1
        for i in np.flatnonzero(caps.sum(1)==0):
            caps[i,i%(cfg.skills-1)]=1
    if cfg.arrivals=='wave':
        release=np.arange(cfg.m)//math.ceil(cfg.m/3)*(cfg.horizon//4)
    elif cfg.arrivals=='static_discovery':
        release=np.zeros(cfg.m,int)
    elif cfg.arrivals=='dynamic_bernoulli':
        # Bernoulli process conditioned on a fixed mission size (distinct event slots).
        stop=max(cfg.m,round(cfg.horizon*.8))
        if stop>cfg.horizon:
            raise ValueError('increase horizon for one-spawn-per-second Bernoulli process')
        release=np.sort(rng.choice(stop,cfg.m,replace=False))
    else:
        raise ValueError(cfg.arrivals)
    tasks=[]
    for u,p in enumerate(sites):
        # Sample feasible demands from a witness team, including additive demands.
        team=rng.choice(cfg.n,min(cfg.n,int(rng.integers(2,5))),replace=False)
        supply=caps[team].sum(0)
        available=np.flatnonzero(supply)
        use=rng.choice(available,int(rng.integers(min(2,len(available)),len(available)+1)),replace=False)
        req=np.zeros(cfg.skills,int)
        req[use]=[rng.integers(1,min(2,supply[k])+1) if cfg.mode=='AT' else 1 for k in use]
        tasks.append(dict(id=u,position=p,requirement=req.tolist(),release=int(release[u]),
                          reward=float(20+5*req.sum()),service=float(rng.uniform(2,5) if cfg.varying_service else 2),
                          q=2,K=min(cfg.n,4)))
    if cfg.topology != 'flat':
        for task, parents in zip(tasks, parents_for(cfg.topology, cfg.m)):
            task.update(parents=parents, release=0)
    if cfg.lifetime:
        deadline_rng=np.random.default_rng(seed+250001)
        for task in tasks:
            task['deadline']=min(cfg.horizon,task['release']+deadline_rng.uniform(*cfg.lifetime))
    return dict(seed=seed,layout=cfg.layout,starts=starts,caps=caps.tolist(),tasks=tasks,
                speeds=rng.uniform(.5,1.1,cfg.n) if cfg.varying_speed else np.full(cfg.n,.8),
                horizon=cfg.horizon)

def best_team(pool,cap,req,q,K,eta):
    """Minimum-cardinality cover; lexicographic bottleneck, excess and ID tie breaking."""
    pool=sorted(map(int,pool))
    if len(pool)<q or (cap[pool].sum(0)<req).any():
        return ()
    for k in range(q,min(K,len(pool))+1):
        # Keep only the best supply vector per exact capped cover at each ETA threshold.
        # Small pools use exhaustive combinations to minimize allocation overhead.
        if len(pool)>16:
            ordered=sorted(pool,key=lambda i:(eta[i],i))
            state={(0,tuple(np.zeros_like(req))):(0,())}
            for i in ordered:
                for (n,cover),(cost,team) in list(state.items()):
                    if n>=k:
                        continue
                    key=(n+1,tuple(np.minimum(req,np.array(cover)+cap[i])))
                    val=(int(cost+cap[i].sum()),team+(i,))
                    if val<state.get(key,(math.inf,())):
                        state[key]=val
                if (k,tuple(req)) in state:
                    # Include all tied bottleneck arrivals before selecting minimum overkill.
                    threshold=eta[i]
                    if i==ordered[-1] or eta[ordered[ordered.index(i)+1]]>threshold:
                        return state[k,tuple(req)][1]
            continue
        best=None
        for team in itertools.combinations(pool,k):
            supply=cap[list(team)].sum(0)
            if (supply>=req).all():
                key=(max(eta[i] for i in team),int((supply-req).sum()),team)
                if best is None or key<best:
                    best=key
        if best is not None:
            return best[-1]
    return ()

class Env:
    def __init__(self,cfg,seed,data=None):
        self.cfg=cfg
        self.data=data if data is not None else scenario(cfg,seed)
        d=self.data
        self.map=get_map(cfg.layout,cfg.size)
        self.pos=np.array(d['starts'],float)
        self.cap=np.array(d['caps'],int)
        self.sites=np.array([t['position'] for t in d['tasks']])
        self.req=np.array([t['requirement'] for t in d['tasks']],int)
        for field in ('reward','release','service','q','K'):
            setattr(self,field,np.array([t[field] for t in d['tasks']]))
        self.deadline=np.array([task.get('deadline',cfg.horizon) for task in d['tasks']],float)
        self.n,self.m=len(self.pos),len(self.sites)
        self.v=np.broadcast_to(np.asarray(d.get('speeds',d.get('speed',.8))),(self.n,))
        self.rng=np.random.default_rng(seed+880001)
        self.noise_rng=np.random.default_rng(seed+770001)
        self.t=0.
        self.lock=np.full(self.n,-1,int)
        self.stage=self.lock.copy()
        self.done=np.zeros(self.m,bool)
        self.task_timeouts=np.zeros(self.m,int)
        self.aborted=np.zeros(self.m,bool)
        self.available_at=np.zeros(self.n,float)
        self.recovery_robot_seconds=0.
        self.awarded=self.done.copy()
        self.active={}
        self.targets=[None]*self.n
        self.routes=[[] for _ in self.pos]
        self.discovered=np.zeros((self.n,self.m),bool)
        self.status_memory=np.zeros((self.n,self.m),np.int8)
        self.status_time=np.full((self.n,self.m),-1.)
        self.visited=[set() for _ in self.pos]
        self.patrol=[None]*self.n
        self.patrol_index=np.zeros(self.n,int)
        self.distance=self.idle_distance=self.reserved=0.
        self.timeouts=self.revisions=self.opportunities=0
        self.wait=self.waste=self.decision_secs=self.return_=0.
        self.ticks=0
        self.tick_reward=0.
        self.overlap=(self.cap[:,None,:]*self.req[None,:,:]).any(-1)
        self.last_actions={}
        self.workflow = Workflow([task.get('parents', ()) for task in d['tasks']])
        self.earliest = self.release.copy()
        self.release = self.release.astype(float)
        self.release[self.workflow.children] = np.inf
        self.dag_enabled = True
        self.commitment_events = 0
        self.actor_health = False
        self.speed_id = None
        self.fault = None
        self.exposed_ticks = 0

    def bound_header(self, i):
        return self.active[self.lock[i]]

    def actual_speeds(self):
        neighborhood = (np.linalg.norm(self.pos[:, None] - self.pos, axis=-1) < .85).sum(1) - 1
        speeds = self.v / (1 + self.cfg.congestion * neighborhood)
        if self.fault is not None and self.t >= self.fault[0]:
            speeds[list(self.fault[1])] *= .5
            self.exposed_ticks += 1
        if self.cfg.drop_prob:
            speeds *= np.where(self.noise_rng.random(self.n) < self.cfg.drop_prob, .5, 1.)
        return speeds
    def receive_beacons(self):
        links=np.linalg.norm(self.pos[:,None]-self.pos,axis=-1)<=self.cfg.comm_radius
        if self.cfg.packet_loss:
            links &= self.rng.random((self.n,self.n))>=self.cfg.packet_loss
        np.fill_diagonal(links,True)
        return links

    def prepare(self):
        self.workflow.refresh(self)
        if self.speed_id is not None:
            self.speed_id.observe(self)
        self.eu=np.linalg.norm(self.pos[:,None]-self.sites,axis=-1)
        self.eta=np.maximum(0,self.map.distances(self.pos,self.sites)-RHO)/self.v[:,None]
        self.eta[self.eu<=RHO]=0
        self.open=(self.release<=self.t)&(self.t<self.deadline)&~self.done&~self.aborted
        if self.cfg.max_task_timeouts is not None:
            self.open &= ~self.aborted
        if self.active:
            self.open[list(self.active)]=False
        self.comm=self.receive_beacons()
        nearby=self.eu<=self.cfg.view_radius
        released=self.release<=self.t
        direct=nearby & released
        terminal=self.done|self.aborted
        truth=np.where(terminal,3,np.where(self.open,1,2))
        self.status_memory=np.where(direct,truth,self.status_memory).astype(np.int8)
        self.status_time[direct]=self.t
        if direct.all() or np.isinf(self.cfg.view_radius):
            self.visible=np.broadcast_to(released,(self.n,self.m))
        else:
            # Each receiver may use direct observations and delivered reports. Retained
            # discoveries change state only when a newer observation reaches that receiver.
            old_time=self.status_time.copy()
            old_status=self.status_memory.copy()
            for i,links in enumerate(self.comm):
                peers=np.flatnonzero(links)
                newest=peers[old_time[peers].argmax(axis=0)]
                columns=np.arange(self.m)
                self.status_time[i]=old_time[newest,columns]
                self.status_memory[i]=old_status[newest,columns]
            self.visible=(self.status_time>=0 if self.cfg.arrivals=='static_discovery' else self.status_time==self.t)
        self.discovered |= self.visible
        self.known_open=self.visible & (self.status_memory==1)
        self.stage[(self.stage>=0)&~self.known_open[np.arange(self.n),np.maximum(self.stage,0)]]=-1
    def mask(self,i):
        return self.known_open[i] & self.overlap[i] & (self.t+self.eta[i]+self.service<=self.deadline)
    def training_action_reward(self, i, target, ids, mask):
        """Use the bidder's current deficit mask, before its intention changes."""
        previous = self.stage[i]
        penalty = 0.
        if (self.cfg.scarce and self.cap[i,-1] and previous >= 0 and target != previous
            and self.open[previous] and mask[ids == previous].any() and self.eta[i,previous] <= 1.5*self.cfg.window):
            self.commitment_events += 1
            penalty = -.25
        if target < 0:
            return penalty + (-.06 if np.isinf(self.cfg.view_radius) and mask.any() else 0.)
        previous = self.stage[i]
        if previous >= 0 and target != previous and self.open[previous] and mask[ids == previous].any():
            return penalty - .08
        return penalty
    def intentions(self,i):
        return np.where(self.comm[i] & (self.lock<0),self.stage,-1)
    def decide(self,policy):
        start=time.perf_counter()
        self.prepare()
        if hasattr(policy,'observe_global'):
            policy.observe_global(self)
        old=self.stage.copy()
        free=np.flatnonzero(self.lock<0)
        if self.cfg.timeout_cooldown:
            free=free[self.available_at[free]<=self.t]
        if hasattr(policy,'joint'):
            choices=policy.joint(self,free)
            self.stage[free]=[choices.get(int(i),-1) for i in free]
        else:
            for i in self.rng.permutation(free):
                if getattr(policy,'ablation','none')=='no_revision' and old[i]>=0 and self.mask(i)[old[i]]:
                    continue
                self.stage[i]=int(policy.choose(self,int(i)))
        self.finish_decision(policy,old,free)
        self.decision_secs+=time.perf_counter()-start
    def finish_decision(self,policy,old,free):
        comparing=(old>=0)&(self.lock<0)
        self.revisions+=int(np.sum(comparing & (self.stage!=old)))
        self.opportunities+=int(comparing.sum())
        self.last_actions={int(i):int(self.stage[i]) for i in free}
        for u in np.unique(self.stage[free]):
            if u<0 or not self.open[u]:
                continue
            pool=free[self.stage[free]==u]
            if policy.staged and getattr(policy,'ablation','none')!='no_gate':
                pool=pool[self.eta[pool,u]<=self.cfg.window-self.cfg.buffer+1e-9]
            if getattr(policy,'legacy',False):
                team=legacy_cover(self,pool,u)
            else:
                team=best_team(pool,self.cap,self.req[u],self.q[u],self.K[u],self.eta[:,u])
            if len(team):
                self.bind(int(u),list(team))
        if not policy.staged:
            self.stage[:]=-1
        self.ticks+=1
    def bind(self,u,team):
        assert not self.active.get(u) and all(self.lock[i]<0 for i in team)
        if self.aborted[u] or (self.cfg.timeout_cooldown and np.any(self.available_at[team]>self.t)):
            raise ValueError('contract is closed or a team member is recovering')
        self.active[u]=dict(team=team,start=self.t,arrivals={},joint=None)
        self.awarded[u]=True
        for j,i in enumerate(team):
            self.lock[i]=u
            self.stage[i]=-1
            angle=2*math.pi*j/len(team)
            self.set_goal(i,self.sites[u]+.36*np.array([math.cos(angle),math.sin(angle)]))
    def set_goal(self,i,goal):
        key=None if goal is None else tuple(goal)
        if key!=self.targets[i]:
            self.targets[i]=key
            self.routes[i]=[] if key is None else self.map.route(self.pos[i],key)
    def free_goals(self,policy):
        for i in np.flatnonzero(self.lock<0):
            if self.cfg.timeout_cooldown and self.t<self.available_at[i]:
                self.set_goal(i,None)
            elif self.stage[i]>=0:
                self.set_goal(i,self.sites[self.stage[i]])
            elif getattr(policy,'patrol',False):
                if self.patrol[i] is None:
                    self.patrol[i]=self.map.sample(20261127+137*int(i),8,2.)
                p=self.patrol[i][self.patrol_index[i]]
                if math.dist(self.pos[i],p)<.24:
                    self.patrol_index[i]=(self.patrol_index[i]+1)%8
                self.set_goal(i,self.patrol[i][self.patrol_index[i]])
            elif math.isfinite(self.cfg.view_radius) and policy.staged:
                self.visited[i].update(np.flatnonzero(np.linalg.norm(self.map.xy-self.pos[i],axis=1)<=self.cfg.view_radius))
                if self.targets[i] is None or math.dist(self.pos[i],self.targets[i])<.4 or tuple(self.targets[i]) in map(tuple,self.sites):
                    frontier=[j for j in range(len(self.map.xy)) if j not in self.visited[i]]
                    self.set_goal(i,self.map.xy[min(frontier,key=lambda j:math.dist(self.map.xy[j],self.pos[i]))] if frontier else None)
            else:
                self.set_goal(i,None)
    def settle(self):
        for u,c in list(self.active.items()):
            present=[]
            for i in c['team']:
                inside=math.dist(self.pos[i],self.sites[u])<=RHO
                present.append(inside)
                if inside:
                    c['arrivals'].setdefault(i,self.t)
            if all(present):
                if c['joint'] is None:
                    c['joint']=self.t
            else:
                c['joint']=None
            if c['joint'] is not None and self.t<=self.deadline[u]+1e-9 and self.t-c['joint']>=self.service[u]-1e-9:
                self.done[u]=True
                w,a=completed_costs(list(c['arrivals'].values()),self.cap,c['team'],self.req[u])
                self.wait+=w
                self.waste+=a
                self.tick_reward+=self.reward[u]-.25*w-.50*a
            elif self.t>=self.deadline[u] and self.deadline[u]<self.cfg.horizon:
                pass
            elif c['joint'] is None and self.t-c['start']>=self.cfg.window-1e-9:
                self.timeouts+=1
                self.task_timeouts[u]+=1
                if self.cfg.max_task_timeouts is not None and self.task_timeouts[u]>=self.cfg.max_task_timeouts:
                    self.aborted[u]=True
                if self.cfg.timeout_cooldown:
                    self.available_at[c['team']]=self.t+self.cfg.timeout_cooldown
                self.tick_reward-=6.
            else:
                continue
            self.lock[c['team']]=-1
            for i in c['team']:
                self.set_goal(i,None)
            del self.active[u]
    def step(self,policy):
        self.tick_reward=0.
        self.decide(policy)
        return self.advance(policy)
    def staging_potential(self):
        # Pre-decision state. For each skill-covering cohort the tightest
        # feasible subteam determines the bottleneck. Smaller ETA scores higher.
        value=0.
        for u in np.unique(self.stage[self.stage>=0]):
            if not self.open[u]:
                continue
            pool=np.flatnonzero((self.stage==u)&(self.lock<0))
            if len(pool)<self.q[u] or (self.cap[pool].sum(0)<self.req[u]).any():
                continue
            ordered=sorted(pool,key=lambda i:self.eta[i,u])
            for k in range(int(self.q[u]),len(ordered)+1):
                team=best_team(ordered[:k],self.cap,self.req[u],self.q[u],self.K[u],self.eta[:,u])
                if team:
                    value+=1/(1+max(self.eta[i,u] for i in team)/self.cfg.window)
                    break
        return value
    def advance(self,policy):
        self.free_goals(policy)
        if self.speed_id is not None:
            self.speed_id.remember(self)
        speeds = self.actual_speeds()
        # Substeps resolve joint presence/service and timeout before integer bid clocks.
        for _ in range(4):
            self.reserved+=.25*np.sum(self.lock>=0)
            if self.cfg.timeout_cooldown:
                self.recovery_robot_seconds+=np.clip(self.available_at-self.t,0.,.25).sum()
            for i,route in enumerate(self.routes):
                budget=.25*speeds[i]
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
                    self.tick_reward-=.03*move
            self.t+=.25
            self.settle()
        self.return_+=self.tick_reward
        return self.tick_reward
    def metrics(self):
        n=int(self.done.sum())
        val=float(self.reward[self.done].sum())
        return dict(**({k:getattr(self,k,0) for k in ('milp_max_ms','milp_deadlines','milp_solves','milp_improved')} if hasattr(self,'milp_max_ms') else {}),
                    completed=n,completion_rate=n/self.m,task_value=val,assembly_timeouts=self.timeouts,
                    never_awarded=int((~self.awarded).sum()),attempted_unfinished=int((self.awarded&~self.done).sum()),
                    awt=self.wait/n if n else None,awar=self.waste/n if n else None,
                    fleet_distance=self.distance,staging_or_idle_distance=self.idle_distance,
                    value_per_meter=val/self.distance if self.distance else None,reserved_robot_seconds=float(self.reserved),
                    revision_rate=self.revisions/max(1,self.opportunities),avg_decision_ms=1000*self.decision_secs/max(1,self.ticks))

def legacy_cover(env,pool,u):
    remaining=list(pool)
    chosen=[]
    residual=env.req[u].copy()
    while remaining and len(chosen)<env.K[u]:
        i=min(remaining,key=lambda j:(-np.minimum(residual,env.cap[j]).sum(),env.eu[j,u],j))
        chosen.append(i)
        remaining.remove(i)
        residual=np.maximum(0,residual-env.cap[i])
        if len(chosen)>=env.q[u] and not residual.any():
            return chosen
    return []


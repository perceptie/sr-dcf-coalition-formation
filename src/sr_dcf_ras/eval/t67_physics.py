"""Central 1 Hz allocations with archived 60 Hz planar obstacle/robot motion for Tier 6."""
import math
from collections import Counter
from functools import lru_cache
import numpy as np

from sr_dcf_ras.coupled.physics import BulletMotion
from sr_dcf_ras.env.grid import GRID, GridWorld, LAYOUTS, RADIUS
from sr_dcf_ras.env.maps import get_map
from sr_dcf_ras.env.metrics import completed_costs
from sr_dcf_ras.env.mrta_env import Env, RHO, best_team
from sr_dcf_ras.risk.gate import DecoupledTeamCens


@lru_cache(None)
def router(layout):
    if layout in LAYOUTS:
        return GridWorld(layout)
    grid=GridWorld.__new__(GridWorld)
    physical=get_map(layout,16)
    grid.layout=layout
    grid.obstacles=physical.obstacles
    grid.cells=set(physical.ids)
    grid._routes={}
    return grid


def portals(world):
    spans={}
    for x,y,hx,hy in world.obstacles:
        if hy>hx:
            spans.setdefault(x,[]).append((y-hy,y+hy))
    mids=[]
    for x,segments in spans.items():
        last=0.
        for low,high in sorted(segments)+[(world.size,world.size)]:
            if low-last>=.8:
                mids.append((x,(last+low)/2))
            last=max(last,high)
    return world.xy[world.cells(np.asarray(mids))]


class PhysicalEnv(Env):
    def __init__(self,cfg,seed,data,cell,prior):
        super().__init__(cfg,seed,data)
        self.cell=cell
        self.world=router(cfg.layout)
        self.waypoint=[0]*self.n
        self.events=[]
        self.doorways=portals(self.map)
        self.audit_geometry=cell.tier=="sweep"
        self.gate=None
        self.updates=0
        if cell.tier=="risk":
            tight=cell.calibration=="tight"
            self.gate=DecoupledTeamCens(self.n,score="mult",target=cell.target,
                                        gamma_aci=.05 if tight else .02,alpha_max=.30 if tight else .50)
            self.speed_id=self.gate.speed
            if prior is not None:
                self.gate.samples.clear()
                self.gate.samples.extend(prior["samples"])
                self.gate.alpha=prior["alpha"]
                self.updates=prior["updates"]

    def snapshot(self):
        if self.gate:
            return dict(alpha=self.gate.alpha,samples=list(self.gate.samples),updates=self.updates)
        return None

    def set_goal(self,i,goal):
        key=None if goal is None else tuple(goal)
        if key!=self.targets[i]:
            self.targets[i]=key
            self.routes[i]=[] if key is None else self.world.route(self.pos[i],key)+[key]
            self.waypoint[i]=min(1,len(self.routes[i])-1)

    def finish_decision(self,policy,old,free):
        if not self.gate:
            return super().finish_decision(policy,old,free)
        comparing=(old>=0)&(self.lock<0)
        self.revisions+=int(np.sum(comparing & (self.stage!=old)))
        self.opportunities+=int(comparing.sum())
        self.last_actions={int(i):int(self.stage[i]) for i in free}
        for u in np.unique(self.stage[free]):
            if u<0 or not self.open[u]:
                continue
            pool=free[self.stage[free]==u]
            pool=pool[self.gate.predict(self.eta[pool,u],pool)<=self.cfg.window+1e-9]
            team=best_team(pool,self.cap,self.req[u],self.q[u],self.K[u],self.eta[:,u])
            if team:
                self.bind(int(u),list(team))
        self.ticks+=1

    def bind(self,u,team):
        # Replan when the same endpoint changes from a staging to a binding goal.
        team=list(map(int,team))
        for i in team:
            self.targets[i]=None
        super().bind(u,team)
        c=self.active[u]
        c.update(task=u,nominal=[float(self.eta[i,u]) for i in team],first_joint=None,
                 joint_segments=[],award_positions=self.pos[team].tolist())
        if self.gate:
            self.gate.bind(u,team,self.eta[team,u],self.t,self.cfg.window)
            c.update(updates_before=self.updates,alpha_bind=self.gate.alpha,
                     base=dict(self.gate.active[u].base),prediction=dict(self.gate.active[u].predictions))
            assert max(c["prediction"].values())<=self.cfg.window+1e-9
        if self.audit_geometry:
            ds=np.linalg.norm(self.pos[:,None]-self.doorways,axis=2)
            nearest=ds.argmin(1)
            c["door_peers"]=[int((ds[:,nearest[i]]<=2.).sum()-(ds[i,nearest[i]]<=2.)) for i in team]
            c["clearance"]=[min(math.dist(self.pos[i],self.pos[j]) for j in range(self.n) if i!=j)-2*RADIUS for i in team]
        self.observe(c,u,self.pos)

    def observe(self,c,u,pos):
        inside=[]
        for j,i in enumerate(c["team"]):
            here=math.dist(pos[i],self.sites[u])<=RHO
            inside.append(here)
            if i not in c["arrivals"]:
                if self.audit_geometry:
                    nearest=min(math.dist(pos[i],pos[k]) for k in range(self.n) if k!=i)-2*RADIUS
                    c["clearance"][j]=min(c["clearance"][j],nearest)
                if here:
                    c["arrivals"][i]=self.t
                    if self.gate:
                        self.gate.arrive(u,i,self.t)
        if all(inside):
            if c["joint"] is None:
                c["joint"]=self.t
                c["joint_segments"].append([self.t,None])
                if c["first_joint"] is None:
                    c["first_joint"]=self.t
        elif c["joint"] is not None:
            c["joint_segments"][-1][1]=self.t
            c["joint"]=None

    def close(self,u,c,reason):
        if c["joint_segments"] and c["joint_segments"][-1][1] is None:
            c["joint_segments"][-1][1]=self.t
        if reason=="completed":
            self.done[u]=True
            w,a=completed_costs(c["arrivals"].values(),self.cap,c["team"],self.req[u])
            self.wait+=w
            self.waste+=a
        elif reason.endswith("timeout"):
            self.timeouts+=1
        if self.gate:
            c["risk_event"]=self.gate.close(u,reason,self.t)
            self.updates+=int("score" in c["risk_event"])
        c.update(end=self.t,reason=reason)
        if self.audit_geometry:
            bounds=[x/(1-self.cfg.buffer/self.cfg.window)+1/60 for x in c["nominal"]]
            c["observed_violation"]=any(c["arrivals"][i]-c["start"]>b+1e-8 for i,b in zip(c["team"],bounds) if i in c["arrivals"])
            c["censored_violation"]=any(self.t-c["start"]>b+1e-8 for i,b in zip(c["team"],bounds) if i not in c["arrivals"])
            assert max(c["nominal"])<=self.cfg.window-self.cfg.buffer+1e-8
        self.events.append(c)
        self.reserved+=len(c["team"])*(self.t-c["start"])
        for i in c["team"]:
            self.lock[i]=-1
            self.set_goal(i,None)
        del self.active[u]


def frame(env,body,pos):
    robots=[]
    for i,b in enumerate(body.bodies):
        pb=body.pb
        quaternion=pb.getBasePositionAndOrientation(b,physicsClientId=body.client)[1]
        vx,vy=pb.getBaseVelocity(b,physicsClientId=body.client)[0][:2]
        robots.append(dict(id=i,x=pos[i][0],y=pos[i][1],heading=pb.getEulerFromQuaternion(quaternion)[2],
                           speed=math.hypot(vx,vy),course=math.atan2(vy,vx) if math.hypot(vx,vy)>1e-8 else None,
                           phase="bound" if env.lock[i]>=0 else ("staging" if env.stage[i]>=0 else "idle"),
                           lock=int(env.lock[i]),intention=int(env.stage[i]),target=env.targets[i],skills=env.cap[i]))
    return dict(t=env.t,robots=robots,completed=np.flatnonzero(env.done).tolist())


def geometry(env):
    s=env.cfg.size
    rectangles=list(env.map.obstacles)+[(-.25,s/2,.25,s/2+.5),(s+.25,s/2,.25,s/2+.5),
                       (s/2,-.25,s/2+.5,.25),(s/2,s+.25,s/2+.5,.25)]
    polys=[[(x-hx,y-hy),(x+hx,y-hy),(x+hx,y+hy),(x-hx,y+hy)] for x,y,hx,hy in rectangles]
    return dict(size_m=s,wall_polygons_m=polys,wall_boxes_cx_cy_hx_hy=rectangles,
                navigable_cells_ij=sorted(env.world.cells),grid_m=GRID,robot_radius_m=RADIUS,
                site_radius_m=RHO,tasks=env.data["tasks"],starts=env.data["starts"],skills=env.cap)


def simulate(cell,cfg,data,actor,previous):
    env=PhysicalEnv(cfg,cell.seed,data,cell,previous)
    body=BulletMotion(env)
    pb,cid=body.pb,body.client
    start_state=env.snapshot()
    replay=(cell.tier=="6a" and cell.layout=="aisles" and cell.seed==211 and cell.W==8
            and (cell.arm in ("NativeAuction","ScreenedAStar","ScreenedPatrol") or
                 (cell.arm=="sr_dcf" and cell.actor_seed==730101)))
    history=[]
    pos=[tuple(v) for v in env.pos]
    patrol=getattr(actor,"patrol",False)
    patrol_routes=[env.world.sample(20261127+137*i,8,2.) for i in range(env.n)] if patrol else []
    patrol_index=[0]*env.n
    final_step=cfg.horizon*60
    try:
        for step in range(final_step+1):
            env.t=step/60
            for u,c in list(env.active.items()):
                env.observe(c,u,pos)
                if c["joint"] is not None and env.t-c["joint"]>=env.service[u]-1e-9:
                    env.close(u,c,"completed")
                elif c["joint"] is None and env.t-c["start"]>=cfg.window-1e-9:
                    env.close(u,c,"assembly_timeout" if c["first_joint"] is None else "presence_interruption_timeout")
            if step==final_step:
                for u,c in list(env.active.items()):
                    env.close(u,c,"mission_horizon")
                if replay:
                    history.append(frame(env,body,pos))
                break
            if step%60==0:
                env.pos[:]=pos
                env.decide(actor)
                if not patrol:
                    env.free_goals(actor)
                if env.speed_id:
                    env.speed_id.remember(env)
            for i in range(env.n) if patrol else ():
                if patrol and env.lock[i]<0:
                    target=patrol_routes[i][patrol_index[i]]
                    if math.dist(pos[i],target)<.24:
                        patrol_index[i]=(patrol_index[i]+1)%len(patrol_routes[i])
                        target=patrol_routes[i][patrol_index[i]]
                    if target!=env.targets[i]:
                        env.pos[i]=pos[i]
                        env.set_goal(i,target)
            if replay and step%60==0:
                history.append(frame(env,body,pos))
            for i,b in enumerate(body.bodies):
                route=env.routes[i]
                vx=vy=0.
                if route:
                    k=env.waypoint[i]
                    while k<len(route)-1 and math.dist(pos[i],route[k])<.20:
                        k+=1
                    env.waypoint[i]=k
                    x,y=pos[i]
                    dx,dy=route[k][0]-x,route[k][1]-y
                    norm=max(math.hypot(dx,dy),.001)
                    if math.dist(pos[i],env.targets[i])>=.12:
                        vx,vy=env.v[i]*dx/norm,env.v[i]*dy/norm
                    for j,(px,py) in enumerate(pos):
                        if i!=j:
                            dx,dy=x-px,y-py
                            d=math.hypot(dx,dy)
                            if .001<d<.85:
                                coef=.85*(.85-d)/((.85-2*RADIUS)*d)
                                vx+=coef*dx
                                vy+=coef*dy
                    factor=min(1.,env.v[i]/max(.001,math.hypot(vx,vy)))
                    vx*=factor
                    vy*=factor
                pb.resetBaseVelocity(b,linearVelocity=[vx,vy,0],angularVelocity=[0,0,0],physicsClientId=cid)
            pb.stepSimulation(physicsClientId=cid)
            nxt=[pb.getBasePositionAndOrientation(b,physicsClientId=cid)[0][:2] for b in body.bodies]
            for i,(a,b) in enumerate(zip(pos,nxt)):
                d=math.dist(a,b)
                env.distance+=d
                if env.lock[i]<0:
                    env.idle_distance+=d
            pos=nxt
    finally:
        body.close()
    counts=Counter(c["reason"] for c in env.events)
    assert counts["completed"]==env.done.sum() and env.timeouts==counts["assembly_timeout"]+counts["presence_interruption_timeout"]
    metrics=dict(C=int(env.done.sum()),TO=env.timeouts,assembly=counts["assembly_timeout"],
               interruptions=counts["presence_interruption_timeout"],Dist=env.distance,
               contracts=len(env.events),resolved=len(env.events)-counts["mission_horizon"],truncated=counts["mission_horizon"])
    if cell.tier=="sweep":
        metrics.update(envelope=sum(c["observed_violation"] or c["censored_violation"] for c in env.events),
                       censored_envelope=sum(c["censored_violation"] for c in env.events))
    out=dict(metrics=metrics,contracts=env.events,simulator=env.metrics(),physics_steps=final_step,
             start_state=start_state,end_state=env.snapshot())
    if replay:
        out.update(replay=dict(frames=history,arena=geometry(env)))
        assert len(history)==cfg.horizon+1
    return out


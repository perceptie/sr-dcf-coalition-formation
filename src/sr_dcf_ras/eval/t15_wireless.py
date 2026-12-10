"""Short-range site-register and robot-radio mission controls."""
from sr_dcf_ras.wireless.stress import MatchedRadio,StressEnv


class OneAcquire(MatchedRadio):
    def send_pair(self,t,p):
        self.acquiring.add((p.c,p.epoch))
        self.count["stage2_started"]+=1
        self.site_send(t,"acquire",p)


class EagerBase(OneAcquire):
    """One eager ACQUIRE, three OK, two robot COMMIT plus beacon, 0.8s decision budget."""
    def __init__(self,host,rng):
        super().__init__(host,rng,True)
        self.max_decision=4*self.h

    def elect(self,t,c,inbox):
        own=inbox[c]
        if own.task>=0 and self.inside(c,own.task):
            super().elect(t,c,inbox)

    def arm(self,t,kind,*args):
        if kind=="robot_retry" and args[1]==2:
            return
        super().arm(t,kind,*args)


def radio_mission(case,method,cfg,data,agent):
    name=method.setting
    base={"qf1":"qf","eager-base":"eager"}.get(name,name)
    e=StressEnv(cfg,case.seed,data,base,case.collision,case.skew,case.guarded,case.wall)
    if name=="qf1":
        e.radio=OneAcquire(e,e.radio.rng,False)
    elif name=="eager-base":
        e.radio=EagerBase(e,e.radio.rng)
    while e.t<cfg.horizon and not e.done.all():
        e.tick(agent)
    e.channel.flush(e.ms)
    p=e.results()["protocol"]
    if e.mode=="cas":
        assert all(len(s.data)==16 for s in e.radio.sites)
    r=e.metrics()
    r.update(protocol=p,double_booking=p["double_booking"],split_pairs=p["split_pairs"],
             full_split_pairs=p["full_split_pairs"],partial=p.get("partial",0),local_commits=p.get("local_commits",0),
             attempts=p.get("attempts",0),tx=p.get("physical_tx",0),zombie_s=p.get("orphan_hold_ms",0)/1000 if e.mode=="cas" else None,
             orphan_grants=p.get("grants_without_decision",0) if e.mode=="cas" else None,
             guard_ms=e.guard_ms,end_ms=e.ms)
    if case.wall:
        r["wall_drops"]=p.get("beacon_wall_drops",0)+p.get("control_wall_drops",0)
    return r


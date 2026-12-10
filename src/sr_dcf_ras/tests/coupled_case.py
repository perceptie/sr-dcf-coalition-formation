"""Matched coupled smoke fixture used by both Python runtimes."""
from ..env.mrta_env import Config
from ..coupled.stack import CoupledStack


def run(weights, physics):
    cfg=Config(layout="rooms",n=4,m=3,topology="chain",horizon=16,window=8,
               comm_radius=8,packet_loss=.20,view_radius=8,max_task_timeouts=1)
    data=dict(starts=[(2.,2.),(2.4,2.),(2.,2.8),(2.4,2.8)],caps=[[1,1,0,0]]*4,
              speeds=[.8]*4,tasks=[dict(position=(2+i*.6,3.),requirement=[1,1,0,0],
              service=1,reward=30,q=2,K=2,release=0,parents=[] if i==0 else [i-1]) for i in range(3)])
    env=CoupledStack(cfg,44,data,physics=physics,fault=(0,[0,1]),p_wall=.25)
    result=env.run(weights)
    p=result["protocol"]
    assert p["double_booking"]==p["split_pairs"]==0
    assert p["attempts"]>0 and p["local_commits"]>0
    assert result["risk_events"] and any("score" in event for event in result["risk_events"])
    assert result["fault_ticks"]>0 and env.distance>0
    assert result["metrics"]["completed"]+result["metrics"]["never_awarded"]+result["metrics"]["attempted_unfinished"]==3
    assert result["physics_steps"]==(int(env.t*60) if physics else 0)
    return result


if __name__ == "__main__":
    import sys
    run(sys.argv[1],True)

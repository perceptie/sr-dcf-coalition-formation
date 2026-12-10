"""Persistent rollout workers reload the policy once per optimizer version."""
from dataclasses import asdict
import numpy as np
from ..env.mrta_env import Env, GAMMA
from ..env.observations import observation, critic_observation
from ..models.numpy_actor import NumpyActor
from ..baselines.policies import Learned
from ..risk.gate import SpeedID

_actor = _version = None

def shape_rewards(rewards, potentials):
    return [r + GAMMA * following - current for r, current, following in
            zip(rewards, potentials, potentials[1:] + [0.])]


def episode(job):
    global _actor, _version
    path, version, seed, cfg, ablation, training, *replicas = job
    replica = replicas[0] if replicas else 0
    key = (path, version)
    if key != _version:
        _actor = NumpyActor(path)
        _version = key
    variant = replicas[1]
    fault = replicas[2] if variant == 'fault_aware' else None
    env = Env(cfg, seed)
    env.dag_enabled = variant != 'no_dag_feat'
    env.fault = fault
    env.actor_health = variant == 'fault_aware'
    if env.actor_health:
        env.speed_id = SpeedID(env.n)
    topology = cfg.topology
    policy = Learned(_actor, _actor.kind, ablation)
    rng = np.random.default_rng(np.random.SeedSequence([seed, replica, 1100001]))
    records, states, phi, rewards = [], [], [], []
    forced = 0
    idle = chatter = 0
    action_reward = 0.
    decision_calls = 0

    def choose(e, i):
        nonlocal forced, decision_calls, action_reward, idle, chatter
        decision_calls += 1
        ids, ob = observation(e, i, ablation, _actor.kind)
        if not ob['mask'].any():
            forced += 1
            return -1
        # Rollout and PPO use the same represented edge values.
        compressed = ob['e'].astype(np.float16)
        ob['e'] = compressed.astype(np.float32)
        logits = _actor(ob)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        action = int(rng.choice(len(p), p=p))
        target = int(ids[action]) if action < len(ids) else -1
        adjustment = e.training_action_reward(i, target, ids, ob['mask'])
        action_reward += adjustment
        idle += int(adjustment == -.06)
        chatter += int(adjustment == -.08)
        ob['e'] = compressed
        records.append((len(rewards), ob, action if action<len(ids) else -1, float(np.log(p[action]))))
        return target

    if training:
        policy.choose = choose
        def observe(e):
            states.append(critic_observation(e))
            phi.append(e.staging_potential())
        policy.observe_global = observe
    while env.t < cfg.horizon and not env.done.all():
        action_reward = 0.
        mission_reward = env.step(policy)
        rewards.append(mission_reward + action_reward)
    assert not training or decision_calls == len(records)+forced
    cfg_json = {k: ('inf' if isinstance(v,float) and np.isinf(v) else v) for k,v in asdict(cfg).items()}
    return dict(seed=seed, replica=replica, config=cfg_json, metrics=env.metrics(), mission_return=env.return_,
                fault=fault, fault_ticks=getattr(env,'exposed_ticks',0),
                health_updates=env.speed_id.updates.sum(1).tolist() if env.speed_id else [0,0],
                topology=topology, commitment_events=env.commitment_events, idle=idle, chatter=chatter,
                rewards=shape_rewards(rewards, phi) if training else rewards, states=states, records=records,
                forced=forced, decisions=len(records)+forced, tasks=env.m)



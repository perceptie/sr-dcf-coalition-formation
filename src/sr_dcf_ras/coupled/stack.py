"""Event-driven integration of wireless admission, online risk and physical motion."""
import numpy as np

from ..baselines.policies import Learned
from ..env.mrta_env import RHO, scenario
from ..models.numpy_actor import NumpyActor
from ..risk.gate import DecoupledTeamCens
from ..wireless.stress import StressEnv
from .physics import BulletMotion


class CoupledStack(StressEnv):
    def __init__(self, cfg, seed, data=None, *, protocol="qf", collision=.15,
                 delta_ms=50, guarded=True, p_wall=0., risk=None, physics=False, fault="NS2"):
        super().__init__(cfg, seed, data if data is not None else scenario(cfg,seed),
                         protocol, collision, delta_ms, guarded, p_wall)
        self.gate = risk if risk is not None else DecoupledTeamCens(self.n)
        self.speed_id = self.gate.speed
        self.actor_health = self.gate.actor_health
        self.radio.delta = 0.
        if isinstance(fault, str) and fault == "NS2":
            fault = (30, np.random.default_rng(seed+910001).choice(self.n, min(self.n,2), replace=False))
        self.fault = fault
        self.motion = BulletMotion(self) if physics else None

    def nominal(self, robots, task):
        positions = self.pos[robots]
        distances = self.map.distances(positions, self.sites[task:task+1])[:,0]
        eta = np.maximum(0, distances - RHO) / self.v[robots]
        eta[np.linalg.norm(positions-self.sites[task], axis=1) <= RHO] = 0.
        return eta

    def broadcast_eta(self, robot, task):
        return float(self.gate.predict(self.eta[robot,task], robot))

    def eligible(self, robot, task, delta):
        eta = self.nominal([robot], task)[0]
        return self.gate.predict(eta, robot) <= self.cfg.window + 1e-9

    def join(self, t, i, proposal):
        if proposal not in self.contracts:
            team = list(proposal.team)
            self.gate.bind(proposal, team, self.nominal(team, proposal.u), t/1000, self.cfg.window)
        super().join(t, i, proposal)
        if np.linalg.norm(self.pos[i]-self.sites[proposal.u]) <= RHO:
            self.contracts[proposal]['arrivals'][i] = t/1000
            self.first_arrival(proposal, i, t/1000)

    def first_arrival(self, proposal, robot, at):
        self.gate.arrive(proposal, robot, at)

    def contract_closed(self, proposal, contract, reason):
        self.gate.close(proposal, reason, self.t)
        if self.aborted[proposal.u] and self.mode == "cas":
            self.radio.sites[proposal.u].finish()

    def move_until(self, end, speeds):
        if self.motion is None:
            super().move_until(end, speeds)
        else:
            self.motion.advance(self, end, speeds)

    def run(self, policy):
        if isinstance(policy, (str, bytes)) or hasattr(policy, "__fspath__"):
            actor = NumpyActor(policy)
            policy = Learned(actor, kind=actor.kind)
        try:
            while self.t < self.cfg.horizon and not self.done.all():
                self.tick(policy)
            for proposal, contract in self.contracts.items():
                self.contract_closed(proposal, contract, "mission_horizon")
            return dict(self.results(), metrics=self.metrics(), risk_events=self.gate.events,
                        speed_updates=self.speed_id.updates.tolist(), fault_ticks=self.exposed_ticks,
                        physics_steps=self.motion.steps if self.motion else 0)
        finally:
            if self.motion:
                self.motion.close()

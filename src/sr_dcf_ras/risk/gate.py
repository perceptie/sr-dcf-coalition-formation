"""Causal displacement measurements and team-level right-censored feedback."""
from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np


class SpeedID:
    def __init__(self, n, phases=(0, 1)):
        self.phases = phases
        self.rho = np.ones(n)
        self.updates = np.zeros((2, n), int)
        self.low_run = np.zeros(n, int)
        self.detected = np.zeros(n, bool)
        self.first_detection_s = np.full(n, np.nan)
        self.previous = None

    def remember(self, env):
        self.previous = (env.t, env.pos.copy(), list(env.targets), env.stage.copy(), env.lock.copy())

    def observe(self, env):
        if self.previous is None:
            return
        start, pos, goals, stage, lock = self.previous
        dt = env.t - start
        if dt < 1 - 1e-9:
            return
        self.previous = None
        for i, goal in enumerate(goals):
            phase = int(lock[i] >= 0)
            if phase not in self.phases or goal is None or (not phase and stage[i] < 0):
                continue
            if math.dist(pos[i], goal) <= env.v[i] * dt + .2:
                continue
            ratio = min(1.2, math.dist(pos[i], env.pos[i]) / (env.v[i] * dt))
            self.rho[i] = .65 * self.rho[i] + .35 * ratio
            self.low_run[i] = self.low_run[i] + 1 if self.rho[i] < .70 else 0
            if self.low_run[i] >= 3 and not self.detected[i]:
                self.first_detection_s[i] = env.t
                self.detected[i] = True
            self.updates[phase, i] += 1


@dataclass
class Contract:
    base: dict
    window: float
    start: float
    arrivals: dict = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)


class DecoupledTeamCens:
    actor_health = False

    def __init__(self, n, score="add", target=.1, gamma_aci=.05,
                 alpha_max=.30, alpha_min=.005, phases=(0, 1)):
        if score not in ("add", "mult") or not 0 < alpha_min <= target <= alpha_max < 1 or gamma_aci <= 0:
            raise ValueError("invalid calibration")
        self.score, self.target, self.alpha = score, target, target
        self.gamma, self.bounds = gamma_aci, (alpha_min, alpha_max)
        self.speed = SpeedID(n, phases)
        prior = [0, .25, .5, 1] if score == "add" else [0, .05, .1, .2]
        self.samples = deque(prior, maxlen=32)
        self.active = {}
        self.events = []

    def base(self, eta, robots):
        return np.asarray(eta) / np.clip(self.speed.rho[robots], .25, 1)

    def predict(self, eta, robots):
        base = self.base(eta, robots)
        n = len(self.samples)
        rank = min(n, math.ceil((n + 1) * (1 - self.alpha)))
        quantile = max(0., sorted(self.samples)[rank - 1])
        return base + quantile * (np.maximum(.5, base) if self.score == "mult" else 1.)

    def bind(self, key, team, etas, start, window):
        if key in self.active:
            raise ValueError("duplicate contract")
        self.active[key] = Contract(dict(zip(team, self.base(etas, list(team)), strict=True)), window, start,
                                    predictions=dict(zip(team,self.predict(etas,list(team)),strict=True)))

    def arrive(self, key, robot, at):
        c = self.active[key]
        if robot not in c.base or at < c.start:
            raise ValueError("invalid arrival")
        c.arrivals.setdefault(robot, at - c.start)

    def close(self, key, reason, at=None):
        c = self.active.pop(key)
        event = dict(reason=reason, task=getattr(key,"u",key), start=c.start, end=at,
                     team=len(c.base), arrived=len(c.arrivals), alpha_before=self.alpha,
                     members=[dict(robot=int(i),base=float(base),prediction=float(c.predictions[i]),
                                   arrival=c.arrivals.get(i),lower=(at-c.start if at is not None and i not in c.arrivals else None))
                              for i,base in c.base.items()])
        timeout = reason in ("assembly_timeout", "presence_interruption_timeout", "fence_timeout")
        if reason == "completed" or timeout:
            if not timeout and c.base.keys() != c.arrivals.keys():
                raise ValueError("completed contract missing arrival")
            observed = [t - c.base[i] for i, t in c.arrivals.items()]
            relative = [res / max(.5, c.base[i]) for i, res in zip(c.arrivals, observed)]
            if timeout:
                largest = max(c.base.values())
                lower = c.window - largest
                observed.append(lower)
                relative.append(lower / max(.5, largest))
                event["lower_bound_s"] = lower
            score = max(observed if self.score == "add" else relative)
            self.samples.append(float(score))
            self.alpha = float(np.clip(self.alpha + self.gamma * (self.target - timeout), *self.bounds))
            event["score"] = float(score)
        event["alpha_after"] = self.alpha
        self.events.append(event)
        return event


class ClosedLoopTC(DecoupledTeamCens):
    actor_health = True


class StaticGate(DecoupledTeamCens):
    """Static clearance applied to nominal ETA, without online adaptation."""
    def __init__(self, n, buffer=.5):
        super().__init__(n, phases=())
        self.buffer = buffer

    def predict(self, eta, robots):
        return np.asarray(eta) + self.buffer

    def close(self, key, reason, at=None):
        self.active.pop(key)
        self.events.append(dict(reason=reason))


class GateOnly(DecoupledTeamCens):
    """Nominal actor and per-member adaptive feedback at first arrival or closure."""
    def __init__(self, n, **kwargs):
        super().__init__(n, **kwargs)
        if self.score == "mult":
            self.samples = deque([1.,1.05,1.1,1.2], maxlen=32)

    def predict(self, eta, robots):
        base = self.base(eta, robots)
        n = len(self.samples)
        q = sorted(self.samples)[min(n,math.ceil((n+1)*(1-self.alpha)))-1]
        return base + max(0.,q) if self.score == "add" else base * max(1.,q)

    def update_alpha(self, missed):
        self.alpha = float(np.clip(self.alpha + self.gamma*(self.target-int(missed)), *self.bounds))

    def arrive(self, key, robot, at):
        c = self.active[key]
        if robot in c.arrivals:
            return
        super().arrive(key, robot, at)
        elapsed = c.arrivals[robot]
        base = c.base[robot]
        score = elapsed-base if self.score == "add" else elapsed/max(.5,base)
        self.samples.append(float(score))
        self.update_alpha(elapsed > c.predictions[robot] + 1e-9)

    def close(self, key, reason, at=None):
        if at is None:
            raise ValueError("member-level censoring needs the actual closing time")
        c = self.active.pop(key)
        lower = at - c.start
        missing = c.base.keys() - c.arrivals.keys()
        for robot in sorted(missing):
            if lower > c.predictions[robot] + 1e-9:
                self.update_alpha(True)
        event = dict(reason=reason, members=len(c.base), arrived=len(c.arrivals),
                     censored=len(missing), alpha_after=self.alpha)
        self.events.append(event)
        return event

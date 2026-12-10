"""Matched eager/quorum-first event schedules with node-local absolute fences."""
from collections import Counter
from dataclasses import dataclass
import heapq
import math
import numpy as np

from .lease import Attempt, Proposal, Radio2PC, coalition
from .wireless import WirelessEnv
from .register import SiteWord
from ..env.mrta_env import RHO
from .channel import Channel, SharedRadio


@dataclass(frozen=True)
class FencedProposal(Proposal):
    f_robot: int


class P2PRadio(SharedRadio, Radio2PC):
    pass


class MatchedRadio(SharedRadio, Radio2PC):
    def __init__(self, host, rng, eager):
        super().__init__(host, 200, 2, .5, rng)
        self.sites = [SiteWord() for _ in host.sites]
        self.max_decision = 7 * self.h
        self.acquiring = set()
        self.closed, self.grants, self.finished_at, self.last_peer_copy = {}, {}, {}, {}
        self.site_marks, self.acquire_seen, self.ok_seen, self.denied = set(), set(), set(), set()
        self.eager = eager
        self.approved = set()
        self.usable_ok = set()  # coordinator-local, latched until the ACK deadline

    def piggy_time(self,decision):
        return ((decision+2*self.h+999)//1000)*1000

    def inside(self, i, u):
        return math.dist(self.host.pos[i], self.host.sites[u]) <= self.host.cfg.comm_radius

    def close(self, p, reason):
        key = p.c, p.epoch
        self.pending.pop(key)
        self.acquiring.discard(key)
        if self.lease[p.c] == p:
            self.lease[p.c] = None
        self.closed[p] = reason

    def on_beacons(self, t, beacons, heard):
        Radio2PC.on_beacons(self, t, beacons, heard)

    def elect(self, t, c, inbox):
        own = inbox[c]
        if own.phase != 'FREE' or own.task < 0 or own.eta > self.host.cfg.window - self.delta + 1e-9:
            return
        group = [b for b in inbox.values() if b.phase == 'FREE' and b.task == own.task
                 and b.eta <= self.host.cfg.window - self.delta + 1e-9]
        if c != min(b.robot for b in group):
            return
        u = own.task
        team = coalition(group, c, self.host.req[u], self.host.q[u], self.host.K[u])
        if not team:
            return
        self.epochs[c] += 1
        duration = math.ceil(1000 * (self.host.cfg.window + self.host.service[u]))
        local_start = t + self.host.robot_offsets[c]
        bound = ((local_start + self.max_decision + duration + 500 + 249) // 250) * 250
        p = FencedProposal(u, c, self.epochs[c], team, t, t + 2600, int(bound))
        key = c, p.epoch
        self.lease[c] = p
        self.pending[key] = {c}
        self.audit[key] = Attempt(p)
        self.transmit(t, 'propose', c, team, p)
        self.arm(t + 2*self.h, 'quorum_deadline', p)
        if self.eager:
            self.send_pair(t, p)

    def start_acquire(self, t, p):
        key = p.c, p.epoch
        if self.pending[key] != set(p.team):
            self.close(p, 'missing_peer_ack')
            return
        if not self.inside(p.c, p.u):
            self.close(p, 'stage2_range')
            return
        if not self.host.eligible(p.c, p.u, self.delta):
            self.close(p, 'stage2_eta')
            return
        self.approved.add(key)
        self.arm(p.start + self.max_decision, 'decision_deadline', p)
        if not self.eager:
            self.send_pair(t, p)
        self.try_commit(t, p)

    def send_pair(self, t, p):
        self.acquiring.add((p.c, p.epoch))
        self.count['stage2_started'] += 1
        self.site_send(t, 'acquire', p)
        self.arm(t + self.h, 'acquire_retry', p)

    def reply(self, t, p):
        key = p.c, p.epoch
        self.ok_seen.add(p)
        if key in self.acquiring and self.lease[p.c] == p:
            self.usable_ok.add(key)
            self.try_commit(t, p)

    def try_commit(self, t, p):
        key = p.c, p.epoch
        if key not in self.approved or key not in self.usable_ok or key not in self.pending:
            return
        last = self.piggy_time(t) + self.h
        if (t > p.start + self.max_decision or last >= p.expiry
                or last + self.host.robot_offsets[p.c] >= p.f_robot):
            return
        assert self.pending[key] == set(p.team)
        self.pending.pop(key)
        self.acquiring.remove(key)
        self.audit[key].decision = t
        self.last_peer_copy[p] = last
        self.bind(t, p.c, p)
        self.site_send(t, 'site_commit', p)
        self.transmit(t, 'commit', p.c, p.team, p)
        for n in (1, 2):
            self.arm(t + n*self.h, 'robot_retry', p, n)
        self.arm(t + self.h, 'site_retry', p)
        self.arm(self.piggy_time(t), 'site_retry', p)
        self.piggy.setdefault(self.piggy_time(t), []).append(p)

    def site_rx(self, t, kind, p):
        if kind == 'cas_ok':
            self.reply(t, p)
        elif kind == 'acquire':
            self.acquire_seen.add(p)
            word = self.sites[p.u]
            result = word.request(t + self.host.site_offsets[p.u], p, p.f_robot + self.host.guard_ms)
            if result == 'denied':
                self.denied.add(p)
                self.count['site_busy_denials'] += 1
                return
            self.site_send(t, 'cas_ok', p)
            if result == 'duplicate':
                self.count['idempotent_echoes'] += 1
                return
            self.grants[p] = t
            # Diagnostic only. A new site word can coexist with a still-bound
            # earlier robot even before the new coordinator receives CAS_OK.
            active = [old for old in self.host.contracts if old.u == p.u and old != p]
            if active:
                self.count['regrants_with_old_bound_team'] += 1
            for n in (1, 2):
                self.arm(t + n*self.h, 'ok_retry', p)
        elif self.sites[p.u].commit(t + self.host.site_offsets[p.u], p):
            self.site_marks.add(p)
        else:
            self.count['site_stale_commit_frames'] += 1

    def process(self, t):
        self.expire(t)
        deadlines = []
        while self.queue and self.queue[0][0] == t:
            _, _, kind, args = heapq.heappop(self.queue)
            if kind in ('quorum_deadline', 'decision_deadline'):
                deadlines.append((kind, args[0]))
            elif kind == 'site_rx':
                self.site_rx(t, *args)
            elif kind == 'acquire_retry':
                p, = args
                if (p.c, p.epoch) in self.acquiring:
                    self.count['acquire_retries'] += 1
                    self.site_send(t, 'acquire', p)
            elif kind in ('ok_retry', 'site_retry'):
                self.site_send(t, 'cas_ok' if kind == 'ok_retry' else 'site_commit', args[0])
            elif kind == 'robot_retry':
                p, n = args
                self.transmit(t, 'repeat_commit', p.c, p.team, p, copy=n)
            else:
                sender, i, p, _ = args
                key = p.c, p.epoch
                if kind == 'propose':
                    if (self.lease[i] is None and self.bound[i] is None and t < p.expiry
                            and self.host.eligible(i, p.u, self.delta)):
                        self.lease[i] = p
                        self.transmit(t, 'ack', i, (p.c,), p)
                    else:
                        self.count['nack_silent'] += 1
                elif kind == 'ack':
                    if self.lease[i] == p and key in self.pending and t <= p.start + 2*self.h:
                        self.pending[key].add(sender)
                elif kind in ('commit', 'repeat_commit', 'piggy'):
                    if self.bound[i] != p and t + self.host.robot_offsets[i] < p.f_robot:
                        self.bind(t, i, p)
                else:
                    raise ValueError(kind)
        # Deliver ACK/OK packets at the deadline inclusively, regardless of
        # queue insertion order. All generated packet arrivals are in the future.
        for kind, p in deadlines:
            if (p.c, p.epoch) not in self.pending:
                continue
            if kind == 'quorum_deadline':
                self.start_acquire(t, p)
            else:
                self.close(p, 'no_usable_ok')

    def stats(self, end):
        out = Counter(self.count)
        for a in self.audit.values():
            p = a.proposal
            out['attempts'] += 1
            if a.decision is None:
                if p in self.closed:
                    out['aborts'] += 1
                    out['abort_' + self.closed[p]] += 1
                else:
                    out['pending_prepare'] += 1
                continue
            out['local_commits'] += 1
            out['local_ms'] += a.decision - p.start
            if len(a.received) == len(p.team):
                out['full'] += 1
                out['full_ms'] += max(a.received.values()) - p.start
            else:
                out['partial' if end >= self.last_peer_copy[p] else 'pending_commit'] += 1
            if end >= self.last_peer_copy[p] and p not in self.site_marks:
                out['decision_unmarked'] += 1
        for p, start in self.grants.items():
            out['site_grants'] += 1
            if self.audit[p.c, p.epoch].decision is None:
                out['grants_without_decision'] += 1
                stop = min(end, self.finished_at.get(p.u, end), p.f_robot + self.host.guard_ms - self.host.site_offsets[p.u])
                out['orphan_hold_ms'] += max(0, stop - start)
                if self.closed.get(p) == 'missing_peer_ack':
                    out['zombies_missing_peer_ack'] += 1
        out['site_marks'] = len(self.site_marks)
        assert out['attempts'] == out['aborts'] + out['pending_prepare'] + out['local_commits']
        assert out['local_commits'] == out['full'] + out['partial'] + out['pending_commit']
        assert out['site_grants'] == out['local_commits'] + out['grants_without_decision']
        assert out['tx_acquire'] == out['stage2_started'] + out['acquire_retries']
        assert self.eager or out['zombies_missing_peer_ack'] == 0
        return dict(out)




class StressEnv(WirelessEnv):
    def __init__(self, cfg, seed, data, variant="qf", collision=0., delta_ms=0, guarded=True, p_wall=0.):
        if variant not in ('p2p', 'half_p2p', 'qf', 'eager') or delta_ms < 0:
            raise ValueError('unknown wireless variant or invalid skew')
        self.half_range = variant == "half_p2p"
        mode = 'p2p' if variant in ('p2p', 'half_p2p') else 'cas'
        self.mode = mode
        super().__init__(cfg, seed, data, .2, 2, .5)
        rng = np.random.default_rng([seed, 847391])
        # Integer ms simulator, uniform discrete offsets via common quantiles.
        offsets = np.floor(rng.random(self.n+self.m)*(2*delta_ms+1)) - delta_ms
        self.robot_offsets = offsets[:self.n].astype(int).tolist()
        self.site_offsets = offsets[self.n:].astype(int).tolist()
        self.guard_ms = 2 * delta_ms if guarded else 0
        self.release_events = []
        self.channel = Channel(self, seed, collision, p_wall)
        if mode == 'cas':
            self.radio = MatchedRadio(self, self.radio.rng, variant == 'eager')
        else:
            self.radio = P2PRadio(self, 200, 2, .5, self.radio.rng)

    def receive_beacons(self):
        return self.channel.beacons(self.ms)

    def join(self, t, i, p):
        super().join(t, i, p)
        if self.mode == 'cas':
            end = p.f_robot - self.robot_offsets[i]
            assert end > t
            heapq.heappush(self.release_events, (end, i, p.c, p.epoch, p))

    def release_expired(self, t):
        while self.release_events and self.release_events[0][0] <= t:
            end, i, _, _, p = heapq.heappop(self.release_events)
            if self.radio.bound[i] != p:
                continue
            assert end == t
            con = self.contracts[p]
            con['members'].remove(i)
            self.radio.bound[i] = None
            self.lock[i] = -1
            self.set_goal(i, None)
            self.audit_count['fenced_member_releases'] += 1
            if not con['members']:
                del self.contracts[p]
                self.record_timeout(p.u)
                self.contract_closed(p, con, 'fence_timeout')
                self.audit_count['hard_fence_releases'] += 1

    def settle_epochs(self):
        before = tuple(self.contracts)
        WirelessEnv.settle_epochs(self)
        if self.mode == 'cas':
            for p in before:
                if p not in self.contracts and self.done[p.u]:
                    self.radio.sites[p.u].finish()
                    self.radio.finished_at[p.u] = self.ms

    def tick(self, policy):
        self.take_actions(policy)
        self.channel.flush(self.ms)
        if self.speed_id is not None:
            self.speed_id.remember(self)
        speeds = self.actual_speeds()
        end = self.ms+1000
        while self.ms < end:
            radio_at = self.radio.queue[0][0] if self.radio.queue else end
            release_at = self.release_events[0][0] if self.release_events else end
            next_at = min(end, radio_at, release_at, (self.ms//250+1)*250)
            self.move_until(next_at, speeds)
            self.release_expired(self.ms)
            self.radio.process(self.ms)
            if self.ms % 250 == 0:
                self.settle_epochs()
            if self.ms < end:
                self.channel.flush(self.ms)


    def results(self):
        row = super().results()
        stats = row['protocol']
        stats['site_tx'] = sum(stats.get('tx_'+k,0) for k in ('acquire','cas_ok','site_commit'))
        stats['physical_tx'] += stats['site_tx']
        return row

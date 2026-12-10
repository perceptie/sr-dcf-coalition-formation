"""Deterministic clocks, packet schedules and shared-channel fixtures."""
from collections import Counter
from types import SimpleNamespace
import numpy as np
from ..env.mrta_env import Config
from ..wireless.lease import Beacon, Radio2PC
from ..wireless.channel import Channel
from ..wireless.stress import StressEnv

def fixture(mode,near=False,two_sites=False):
    cfg=Config(layout='rooms',window=8,m=2 if two_sites else 1,n=4,comm_radius=8,view_radius=8)
    xs=([3.0,3.4,9.4,9.8] if near else [1.2,1.6,11.2,11.6])
    data=dict(starts=[(x,1.2) for x in xs],caps=[[1,1,0,0]]*4,speeds=[.8]*4,
              tasks=[dict(position=(6.4,1.2),requirement=[1,1,0,0],service=2,
                          reward=30,q=2,K=2,release=0)])
    if two_sites:
        data['tasks'].append(dict(data['tasks'][0],position=(6.8,1.2)))
    return SimpleNamespace(cfg=cfg,data=data)


def drive(variant, delta=0, guard=False, lost_ack=False, challenge=False, phase='boundary'):
    old = fixture('cas', near=True)
    h = StressEnv(old.cfg, 11, old.data, variant, 0., delta, guard)
    r = h.radio
    h.pos[:] = [(6.1,1.2),(6.3,1.2),(6.5,1.2),(6.7,1.2)]
    h.deadline[0] = 1  # old work remains assembled, unfinished until its fence
    if phase == 'grid':
        h.service = h.service.astype(float)
        h.service[0] = 1.9  # F=11750 ms for both delta levels
    h.robot_offsets = [-delta, -delta, delta, delta]
    h.site_offsets = [delta]
    heard = np.ones((4, 4), dtype=bool)
    sends, boundary = [], {}
    def peer(t, kind, sender, recipients, p, heard=None, copy=0):
        sends.append((t, kind, p.c))
        if lost_ack and kind == 'ack':
            r.count['tx_ack'] += 1
        else:
            Radio2PC.transmit(r, t, kind, sender, recipients, p, heard, copy)
    def site(t, kind, p):
        sends.append((t, kind, p.c))
        r.count['tx_'+kind] += 1
        r.arm(t+r.h, 'site_rx', kind, p)
    r.transmit, r.site_send = peer, site
    def offer(t, c):
        r.elect(t, c, {i:Beacon(i, 0, 0., (1,1,0,0), 'FREE') for i in (c,c+1)})
    offer(0, 0)
    p = r.audit[0,1].proposal
    second_at = 11000 if phase == 'grid' else p.f_robot - delta - 3*r.h
    for t in range(0, p.f_robot+5001, 50):
        h.ms, h.t = t, t/1000
        old_held = r.bound[0] == p
        h.release_expired(t)
        if old_held and r.bound[0] is None:
            boundary['old_release_ms'] = t
        r.process(t)
        if t % 250 == 0:
            h.settle_epochs()
        if challenge and t == second_at:
            offer(t, 2)
        if challenge and phase == 'grid' and t == 14000 and r.audit[2,1].decision is None:
            assert r.bound[2] is None and r.lease[2] is None
            offer(t, 2)
        if t % 1000 == 0:
            for piggy in r.piggy.pop(t, []):
                r.transmit(t, 'piggy', piggy.c, piggy.team, piggy, heard, copy=2)
        if challenge and (2,1) in r.audit:
            nxt = r.audit[2,r.epochs[2]].proposal
            if nxt in r.grants and 'next_grant_ms' not in boundary:
                boundary['next_grant_ms'] = t
                boundary['old_bound_at_grant'] = int(r.bound[0] == p)
            if nxt == r.bound[2] and 'next_bind_ms' not in boundary:
                boundary['next_bind_ms'] = t
    stats = Counter(r.stats(t))
    row = dict(fixture=phase, delta_ms=delta, guarded=guard, variant=variant, lost_ack=lost_ack,
               grant_guard_ms=h.guard_ms, old_f_robot_ms=p.f_robot, old_f_site_ms=p.f_robot+h.guard_ms,
               old_robot_offset_ms=-delta, old_site_offset_ms=delta,
               old_nominal_expiry_global_ms=p.f_robot+delta,
               earliest_regrant_global_ms=p.f_robot+h.guard_ms-delta,
               challenger_election_ms=second_at if challenge else None,
               double_booking=h.audit_count['double_booking'], task_split_pairs=len(h.split_pairs),
               full_split_pairs=len(h.full_split_pairs), regrants_old_bound=stats['regrants_with_old_bound_team'],
               partial=stats['partial'], full=stats['full'], local_commits=stats['local_commits'],
               orphan_grants=stats['grants_without_decision'], register_bytes=len(r.sites[0].data), **boundary)
    if challenge:
        row['observed_overlap_site_vs_old_robot_ms'] = max(0, row['old_release_ms']-row['next_grant_ms'])
        row['observed_overlap_new_vs_old_robot_ms'] = max(0, row['old_release_ms']-row['next_bind_ms'])
        assert row['old_release_ms'] == p.f_robot+delta
        assert row['next_bind_ms'] == row['next_grant_ms']+200
        expected = 0 if guard else (2*delta if phase == 'boundary' else max(0,delta-50))
        assert row['old_bound_at_grant'] == row['regrants_old_bound'] == int(expected>0)
        assert row['observed_overlap_site_vs_old_robot_ms'] == expected
        assert row['full'] == 2 and row['double_booking'] == row['task_split_pairs'] == 0
    return row, sends


def mac_checks():
    def make(p_loss=0., p_coll=1.):
        arrivals = []
        radio = SimpleNamespace(h=200, count=Counter(), arm=lambda *args: arrivals.append(args))
        host = SimpleNamespace(n=4, m=1, pos=np.array([[0.,0.],[7.,0.],[14.,0.],[30.,0.]]),
                               sites=np.array([[14.,0.]]), radio=radio,
                               cfg=SimpleNamespace(horizon=2, comm_radius=8., packet_loss=p_loss))
        return Channel(host, 17, p_coll), radio.count, arrivals
    cases = {}
    for name, participants, expect_drop in [
            ('hidden_robots', (0,2), True), ('one_sender_two_frames', (0,0), False),
            ('own_receiver_tx_excluded', (0,1), False), ('out_of_range_sender', (0,3), False),
            ('active_site_near_receiver', (0,4), True)]:
        ch, c, arr = make()
        ch.queue(200, 'ack', 0, (1,), (None, 0))
        ch.queue(200, 'ack', participants[1], (3,), (None, 0))
        ch.flush(200)
        seen = any(ev[1:4] == ('ack', 0, 1) for ev in arr)
        assert seen != expect_drop
        cases[name] = dict(received=seen, collisions=c['control_collision_drops'])
    ch, c, arr = make(p_loss=1)
    ch.queue(200, 'ack', 0, (1,), (None, 0))
    ch.queue(200, 'ack', 2, (1,), (None, 0))
    ch.flush(200)
    assert not arr and c['control_independent_drops'] == 2 and c['control_collision_drops'] == 0
    cases['independent_then_additional_mac'] = dict(independent=2, additional=0)
    ch, c, _ = make()
    mask = ch.beacons(0)
    assert not mask[1,0] and mask[0,1] and mask[1,1]
    ch.queue(0, 'ack', 0, (1,), (None, 0))
    ch.flush(0)
    assert c['control_collision_drops'] == 1
    cases['beacon_and_control_share_slot'] = dict(collided_control=1, self_link=True)
    return cases



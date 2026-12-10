"""Slotted directed channel. Only distinct *other* transmitting nodes interfere."""
from collections import Counter
from functools import lru_cache
import hashlib
import math
import struct
from .nlos import WallGrid
import numpy as np


@lru_cache(maxsize=64)
def beacon_fields(seed, horizon, n):
    # Stateless with respect to policy decisions and frame generation.
    rng = np.random.default_rng([seed, 927013])
    return rng.random((horizon + 1, 2, n, n))


class Channel:
    def __init__(self, host, seed, collision, p_wall=0.):
        self.host = host
        self.seed = seed
        self.collision = collision
        if not 0 <= p_wall <= 1 or not 0 <= collision <= 1:
            raise ValueError('invalid channel probability')
        self.p_wall = p_wall
        self.grid = WallGrid(host.map.obstacles) if p_wall else None
        self.frames = []
        self.beacon_senders = ()
        self.fields = beacon_fields(seed, int(host.cfg.horizon), host.n)

    def point(self, node):
        n = self.host.n
        return self.host.pos[node] if node < n else self.host.sites[node-n]

    def near(self, sender, receiver):
        return math.dist(self.point(sender), self.point(receiver)) <= self.host.cfg.comm_radius

    def beacons(self, t):
        h = self.host
        count = h.radio.count
        radius = h.cfg.comm_radius
        nearby = np.linalg.norm(h.pos[:, None]-h.pos, axis=-1) <= radius
        np.fill_diagonal(nearby, False)
        self.beacon_senders = tuple(range(h.n))
        # Elections can add only robot transmitters, all already beaconing.
        # All same-slot site replies were queued by the arrival handlers.
        competitors = nearby.sum(axis=1)
        for site in {s for _, _, s, _, _ in self.frames if s >= h.n}:
            competitors += np.linalg.norm(h.pos-self.point(site), axis=1) <= radius
        independent, collision = self.fields[t//1000]
        contested = nearby & (competitors[:, None] >= 2)
        erased = nearby & (independent < h.cfg.packet_loss)
        wall = np.zeros_like(nearby)
        if self.p_wall:
            rng = np.random.default_rng([self.seed, t, 7819])
            draws = rng.random(nearby.shape)
            for i, j in zip(*np.where(nearby & ~erased)):
                wall[i,j] = draws[i,j] < self.grid.drop_probability(h.pos[i], h.pos[j], self.p_wall)
        count['beacon_wall_drops'] += int(wall.sum())
        lost_mac = contested & ~erased & ~wall & (collision < self.collision)
        count['beacon_inrange_links'] += int(nearby.sum())
        count['beacon_contested_links'] += int(contested.sum())
        count['beacon_independent_drops'] += int(erased.sum())
        count['beacon_collision_drops'] += int(lost_mac.sum())
        heard = nearby & ~erased & ~wall & ~lost_mac
        np.fill_diagonal(heard, True)
        return heard

    def queue(self, t, kind, sender, receivers, payload):
        assert t % self.host.radio.h == 0
        self.frames.append((t, kind, sender, receivers, payload))

    def flush(self, t):
        if self.frames:
            self.deliver(t)
        self.frames.clear()
        self.beacon_senders = ()

    def deliver(self, t):
        radio = self.host.radio
        count = radio.count
        senders = set(self.beacon_senders)
        senders.update(frame[2] for frame in self.frames)
        degree = {}
        sequence = Counter()
        for start, kind, sender, receivers, payload in self.frames:
            assert start == t
            ordinal = sequence[sender, kind]
            sequence[sender, kind] += 1
            for receiver in receivers:
                if receiver == sender:
                    continue
                count['links_'+kind] += 1
                if not self.near(sender, receiver):
                    count['range_'+kind] += 1
                    continue
                if receiver not in degree:
                    degree[receiver] = sum(s != receiver and self.near(s, receiver) for s in senders)
                contested = degree[receiver] >= 2
                count['control_inrange_links'] += 1
                count['control_contested_links'] += contested
                raw = struct.pack('<6I', self.seed, t, sender, receiver, ordinal, len(kind)) + kind.encode()
                u, v = struct.unpack('<QQ', hashlib.blake2b(raw, digest_size=16).digest())
                if u < self.host.cfg.packet_loss * (1 << 64):
                    count['loss_'+kind] += 1
                    count['control_independent_drops'] += 1
                elif self.p_wall and int.from_bytes(hashlib.blake2b(raw+b'wall', digest_size=8).digest(), 'little') < (
                    self.grid.drop_probability(self.point(sender), self.point(receiver), self.p_wall) * (1 << 64)
                ):
                    count['control_wall_drops'] += 1
                elif contested and v < self.collision * (1 << 64):
                    count['collision_'+kind] += 1
                    count['control_collision_drops'] += 1
                elif kind in ('acquire', 'cas_ok', 'site_commit'):
                    radio.arm(t+radio.h, 'site_rx', kind, payload)
                else:
                    proposal, copy = payload
                    radio.arm(t+radio.h, kind, sender, receiver, proposal, copy)


class SharedRadio:
    def transmit(self, t, kind, sender, recipients, p, heard=None, copy=0):
        if heard is not None:
            # Piggyback body inherits exactly the outcome of its beacon.
            return super().transmit(t, kind, sender, recipients, p, heard, copy)
        self.count['tx_'+kind] += 1
        self.host.channel.queue(t, kind, sender, recipients, (p, copy))

    def site_send(self, t, kind, p):
        site = self.host.n + p.u
        sender, receiver = (site, p.c) if kind == 'cas_ok' else (p.c, site)
        self.count['tx_'+kind] += 1
        self.host.channel.queue(t, kind, sender, (receiver,), p)


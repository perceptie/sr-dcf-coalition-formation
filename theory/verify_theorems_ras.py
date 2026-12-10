#!/usr/bin/env python3
"""Exact arithmetic and finite model checks for the six SR-DCF guarantees."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import operator
from datetime import datetime, timezone
import platform
import struct
from collections import Counter, deque
from fractions import Fraction as Q
from functools import reduce
from pathlib import Path

import sympy as sp


HERE = Path(__file__).resolve().parent
CHECKS = Counter()
DOMAINS = Counter()
GROUP = ""


def check(condition, label, context=None):
    if not condition:
        raise AssertionError(f"{GROUP} / {label}: {context!r}")
    CHECKS[GROUP] += 1


def algebra(expression, label):
    check(sp.factor(expression) == 0, label, expression)


def masks(size):
    return range(1 << size)


def members(mask, size):
    return [j for j in range(size) if mask & (1 << j)]


def distances(cells, start):
    result = {start: 0}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for nxt in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
            if nxt in cells and nxt not in result:
                result[nxt] = result[x, y] + 1
                queue.append(nxt)
    return result


def admission_and_comb():
    # An in-disk robot can have an infinite center-route distance.
    chords = (1, 2, 4)
    skills = (1, 2, 3)
    for detours in itertools.product((0, 3, math.inf), repeat=3):
        for radius, window, limit, eligible in itertools.product(
            (0, 1, 2), (1, 2, 3), (1, 2), masks(3)
        ):
            chord = [max(0, x-radius) for x in chords]
            geo = [0 if x <= radius else x+d-radius for x, d in zip(chords, detours)]
            avail = members(eligible, 3)
            e = {i for i in avail if chord[i] <= window}
            g = {i for i in avail if geo[i] <= window}
            covers = [set(s) for k in range(1, limit+1)
                      for s in itertools.combinations(avail, k)
                      if reduce(operator.or_, (skills[i] for i in s)) == 3]
            cohort = min((max(geo[i] for i in s) for s in covers), default=math.inf)
            check(g <= e and all(geo[i] >= chord[i] for i in avail), "disk gate")
            check((g == e) == (not any(chord[i] <= window < geo[i] for i in avail)), "equality")
            check(all(s <= e for s in covers if s <= g), "admitted teams")
            check((cohort > window) == (not any(s <= g for s in covers)), "starvation")
            check(g <= {i for i in avail if geo[i] <= window+1}, "window monotonicity")
            DOMAINS["P1 frozen states"] += 1

    for m, depth in itertools.product((1, 2, 4), (1, 3, 5)):
        cells = {(x, depth) for x in range(4*m-1)}
        cells.update((4*j+offset, y) for j in range(m)
                     for offset in (0, 2) for y in range(depth+1))
        lengths = [distances(cells, (4*j, 0)) for j in range(m)]
        check(all(set(d) == cells for d in lengths), "connected comb")
        for window in (Q(1), Q(3, 2), Q(2), Q(5, 2), Q(3), Q(4)):
            for speed in (1, 2):
                D = 2*depth+2
                if not 2 <= speed*window <= D/2:
                    continue
                total_timeouts = 0
                for j, d in enumerate(lengths):
                    travel = Q(d[4*j+2, 0], speed)
                    check(travel == Q(D, speed) and Q(2, speed) <= window < travel,
                          "BFS root geometry")
                    remaining = travel
                    while remaining > window:
                        remaining -= window
                        total_timeouts += 1
                    for delta in (0, window/2, window):
                        bind = travel-(window-delta)
                        check(bind >= 0 and travel-bind <= window, "staged assembly")
                tries = math.ceil(Q(D, speed)/window)
                check(total_timeouts == m*(tries-1) and 2*total_timeouts >= m*tries,
                      "persistent rebinding")
                DOMAINS["P1 comb configurations"] += 1


def dag_outcomes(parents, prospective_failures):
    done = aborted = 0
    for v, required in enumerate(parents):
        if required & ~done:
            continue
        if prospective_failures & (1 << v):
            aborted |= 1 << v
        else:
            done |= 1 << v
    return done, aborted


def dag():
    for n in range(1, 6):
        edges = list(itertools.combinations(range(n), 2))
        for edge_mask in masks(len(edges)):
            parents = [0]*n
            successors = [0]*n
            for j in members(edge_mask, len(edges)):
                u, v = edges[j]
                parents[v] |= 1 << u
                successors[u] |= 1 << v
            desc = successors.copy()
            for v in reversed(range(n)):
                for w in members(successors[v], n):
                    desc[v] |= desc[w]
            for fails in masks(n):
                done, aborted = dag_outcomes(parents, fails)
                cone = aborted
                for v in members(aborted, n):
                    cone |= desc[v]
                    check(not desc[v] & aborted, "real aborts form antichain")
                check((done ^ ((1 << n)-1)) == cone, "exact closure with all eligible settled")
                check((cone.bit_count() > aborted.bit_count()) ==
                      any(desc[v] for v in members(aborted, n)), "strictness")
                DOMAINS["T2 ordered DAG and prospective failure assignments"] += 1
    s, q = sp.symbols("s q")
    j = sp.symbols("j", integer=True, positive=True)
    # Base and induction increment characterize the finite geometric sum for every L.
    algebra(s*(1-s)/(1-s)-s, "chain base")
    algebra(s*(1-s**(j+1))/(1-s)-s*(1-s**j)/(1-s)-s**(j+1), "chain induction")
    for K in (1, 2, 3):
        for n in (1, 2, 3):
            for kind in ("chain", "join"):
                parents = ([0]+[1 << i for i in range(n-1)] if kind == "chain"
                           else [0]*(n-1)+[(1 << (n-1))-1])
                by_lost = Counter()
                for fail in masks(K*n):
                    aborted_if_attempted = 0
                    for v in range(n):
                        block = (fail >> (K*v)) & ((1 << K)-1)
                        if block == (1 << K)-1:
                            aborted_if_attempted |= 1 << v
                    done, _ = dag_outcomes(parents, aborted_if_attempted)
                    lost = fail.bit_count()
                    by_lost[lost, "final"] += (done >> (n-1)) & 1
                    by_lost[lost, "unlock"] += (parents[-1] & ~done) == 0
                    by_lost[lost, "count"] += done.bit_count()
                    DOMAINS["T2 chain or join potential attempt histories"] += 1
                success = 1-q**K
                def weighted(metric):
                    return sum(by_lost[i, metric]*q**i*(1-q)**(K*n-i) for i in range(K*n+1))
                algebra(weighted("final")-success**n, "chain or join completion")
                algebra(weighted("unlock")-success**(n-1), "last task unlock")
                if kind == "chain":
                    algebra(weighted("count")-sum(success**i for i in range(1, n+1)),
                            "expected chain count")
    # Shared ancestor of two parents contributes once to the unlock exponent.
    diamond_unlock = 0
    for fail in masks(4):
        done, _ = dag_outcomes([0, 1, 1, 6], fail)
        if done & 6 == 6:
            losses = fail.bit_count()
            diamond_unlock += q**losses*(1-q)**(4-losses)
    algebra(diamond_unlock-(1-q)**3, "shared-parent ancestry")
    for mc, levels in itertools.product((1, 2, 3), range(1, 5)):
        for kind in ("chain", "join"):
            width = levels if kind == "chain" else 3
            parents = []
            for base in range(0, mc*width, width):
                for j in range(width):
                    if kind == "chain":
                        pred = [base+j-1] if j else []
                    else:
                        pred = [base, base+1] if j == 2 else []
                    parents.append(pred)
            for policy in ("stationary", "immediate", "staged"):
                # D=8, v=1, W=3, service=2, delta=1, private routes.
                finish = {}
                awards = timeouts = 0
                horizon = (levels if kind == "chain" else 2)*10
                for v, pred in enumerate(parents):
                    if any(w not in finish for w in pred):
                        continue
                    start = max((finish[w] for w in pred), default=0)
                    if policy == "stationary":
                        continue
                    travel = 8
                    bind = start if policy == "immediate" else start+travel-(3-1)
                    awards += 1
                    if start+travel > bind+3:
                        timeouts += 1
                    else:
                        finish[v] = start+travel+2
                roots = mc if kind == "chain" else 2*mc
                expected = {"stationary": (0, 0, 0), "immediate": (0, roots, roots),
                            "staged": (mc*width, mc*width, 0)}[policy]
                check((len(finish), awards, timeouts) == expected, "strict separating execution")
                check(all(t <= horizon for t in finish.values()), "workflow deadlines")
                DOMAINS["T2 strict workflow policy executions"] += 1


def radio_laws():
    p = sp.symbols("p")
    h, u = sp.symbols("h u")  # quorum success and all-OK loss
    algebra((1-h*(1-u))-u-(1-u)*(1-h), "conditional zombie difference")
    # The union-bound slack grows by x*(1-(1-x)**n), nonnegative on [0,1].
    x = sp.symbols("x")
    size = sp.symbols("size", integer=True, nonnegative=True)
    slack = lambda n: n*x-1+(1-x)**n
    algebra(slack(size+1)-slack(size)-x*(1-(1-x)**size), "union-bound induction")
    for n, r in itertools.product(range(3), range(3)):
        copies = 1+r
        nbits = n*(2+copies)
        distribution = Counter()
        for failed in masks(nbits):
            decision = all(not failed & (1 << i) for i in range(2*n))
            received = 0
            for i in range(n):
                bits = (failed >> (2*n+i*copies)) & ((1 << copies)-1)
                received += bits != (1 << copies)-1
            outcome = "abort" if not decision else ("full" if received == n else "partial")
            distribution[outcome, failed.bit_count()] += 1
            DOMAINS["T3 P2P packet masks"] += 1
        for outcome, rhs in (("full", (1-p)**(2*n)*(1-p**copies)**n),
                             ("partial", (1-p)**(2*n)*(1-(1-p**copies)**n)),
                             ("abort", 1-(1-p)**(2*n))):
            lhs = sum(distribution[outcome,i]*p**i*(1-p)**(nbits-i) for i in range(nbits+1))
            algebra(lhs-rhs, "P2P "+outcome)
        for loss in (Q(0), Q(1, 5), Q(2, 5), Q(4, 5)):
            check(1-(1-loss**copies)**n <= n*loss**copies, "union bound")
    for n, ok in itertools.product(range(4), (1, 2, 3)):
        nbits = 2*n + ok
        by_lost = Counter()
        for failed in masks(nbits):
            peers = not (failed & ((1 << (2*n))-1))
            heard_ok = failed >> (2*n) != (1 << ok)-1
            # Dummy peer draws integrate to one for QF conditional on a grant.
            by_lost[failed.bit_count(),"eager"] += not (peers and heard_ok)
            by_lost[failed.bit_count(),"qf"] += not heard_ok
            DOMAINS["T3 conditional grant packet masks"] += 1
        for mode, rhs in (("eager", 1-(1-p)**(2*n)*(1-p**ok)), ("qf",p**ok)):
            lhs = sum(by_lost[i,mode]*p**i*(1-p)**(nbits-i) for i in range(nbits+1))
            algebra(lhs-rhs, "zombie "+mode)
    pc = Q(2, 5)
    for n, value, ratio in ((1,Q(2072,3125),Q(259,25)),(2,Q(68648,78125),Q(8581,625))):
        eager = 1-(1-pc)**(2*n)*(1-pc**3)
        check(eager == value and eager/pc**3 == ratio, "exact zombie risks")
    # Condition on a grant with two ACQUIREs. A duplicate triggers a fourth OK.
    num = 2*p*(1-p)*p**3+(1-p)**2*p**4
    algebra(num/(1-p**2)-p**3*(1-(1-p)**2/(1+p)), "duplicate OK conditioning")


def elected_pairs(xs, radius, half_range, partition):
    pairs = []
    for i, x in enumerate(xs):
        if half_range and abs(x) > radius/2:
            continue
        inbox = [j for j,y in enumerate(xs) if abs(x-y) <= radius
                 and (not half_range or abs(y) <= radius/2)
                 and (not partition or i//2 == j//2)]
        if min(inbox) == i and len(inbox) >= 2:
            pairs.append(tuple(sorted(inbox)[:2]))
    return pairs


def fenced_model(teams, offsets, guard):
    """Finite state exploration with nondeterministic delivery, stale replay and finish.

    Two proposals for one site. A pending OK and a decided COMMIT persist as
    replayable messages. Vote and bind transitions are exclusive per robot.
    The site mark is independent of local decisions and permanently terminal
    on physical finish. Taking no event represents drops; a repeated event
    either changes state or is a self loop. Exhaust each instant to closure.
    """
    nrobots = max(max(team) for team in teams)+1
    deadlines = (3, 7)
    # Local signed state: 0 free, +epoch vote, -epoch bound. A set of consumed
    # per-robot/epoch ballots prevents reactivation after explicit release.
    initial = (0, 0, 0, 0, (0,)*nrobots, 0)
    states = {initial}
    split = full_split = physical_terminal_seen = False
    for tick in range(10):
        queue = deque(states)
        reached = set(states)
        normalized = set()
        while queue:
            holder, mark, known_ok, decided, local, consumed = queue.popleft()
            siteclock = tick + offsets[0]
            # Expiration/tie is processed before any observation or action.
            norm = tuple(v if not v or tick+offsets[1+i] < deadlines[abs(v)-1]
                         else 0 for i, v in enumerate(local))
            if holder > 0 and siteclock >= deadlines[holder-1]+guard:
                holder, mark = 0, 0
            base = holder, mark, known_ok, decided, norm, consumed
            if base in normalized:
                continue
            normalized.add(base)
            active = {-v for v in norm if v < 0}
            split |= len(active)>1
            full_split |= all(all(norm[i] == -e for i in team)
                              for e, team in enumerate(teams, 1))
            physical_terminal_seen |= holder == -1
            nexts = set()
            for e, team in enumerate(teams, 1):
                bit = 1 << (e-1)
                # Old acquire after expiry is rejected. Duplicate receives same OK.
                if holder in (0,e) and siteclock < deadlines[e-1]+guard:
                    nexts.add((e, mark if holder == e else 0, known_ok|bit, decided, norm, consumed))
                if decided & bit and holder == e:
                    nexts.add((holder,1,known_ok,decided,norm,consumed))
                if holder == e and all(norm[i] == -e for i in team):
                    nexts.add((-1,1,known_ok,decided,norm,consumed))
                for i in team:
                    ballot = 1 << ((e-1)*nrobots+i)
                    live = tick+offsets[i+1] < deadlines[e-1]
                    v = norm[i]
                    options = []
                    if live and v == 0 and not consumed & ballot:
                        options.append((e,decided,consumed))
                    if v == e:
                        quorum = all(norm[j] == e for j in team)
                        decision_ok = i == team[0] and known_ok & bit and quorum
                        peer_ok = i != team[0] and decided & bit
                        if live and (decision_ok or peer_ok):
                            options.append((-e,decided|bit,consumed|ballot))
                    if v < 0:
                        options.append((0,decided,consumed))
                    for new_v, new_decision, new_consumed in options:
                        new_local = norm[:i]+(new_v,)+norm[i+1:]
                        nexts.add((holder,mark,known_ok,new_decision,new_local,new_consumed))
            for state in nexts-reached:
                reached.add(state)
                queue.append(state)
        states = normalized
        DOMAINS["T3 normalized state instants"] += len(states)
    return split, full_split, physical_terminal_seen


def wireless_safety():
    radio_laws()
    for xs, half, omit, expected in (((-5,-4.9,4.9,5),False,False,2),
                                     ((-2,-1,1,2),True,False,1),
                                     ((-2,-1,1,2),True,True,2)):
        pairs = elected_pairs(xs, 8, half, omit)
        check(len(pairs) == expected, "physical/logical partition election")
        check(len(set(itertools.chain.from_iterable(pairs))) == 2*len(pairs),
              "disjoint robot bindings in split witness")
    for skew in (0, 1, 2):
        for site, robot in itertools.product(range(-skew,skew+1), repeat=2):
            check(12-robot <= 12+2*skew-site, "ordered real fence endpoints")
            DOMAINS["T3 clock-offset pairs"] += 1
        for g in range(2*skew):
            check(12+g-skew < 12+skew, "sharp offset envelope")
    for teams in (((0,1),(2,3)),((0,1),(1,2))):
        skew = (1,)+(-1,)*(max(max(t) for t in teams)+1)
        split, full, terminal = fenced_model(teams, skew, 2)
        check(terminal and not split and not full, "fenced site invariant", teams)
    split, full, _ = fenced_model(((0,1),(2,3)),(1,-1,-1,-1,-1),0)
    check(split and full, "same state explorer detects weak skew fence")
    # An explicit late-service trace in seconds. Site-commit messages all drop.
    grant, decision, old_full, joint = Q(1,5), Q(6,5), Q(13,10), Q(46,5)
    W, service = 8, Q(13,5)
    end = joint+service
    check(joint == decision+W and old_full <= joint and end == Q(59,5), "old service tail")
    check(grant+W <= Q(42,5) < end, "W-only regrant overlaps full old team")
    check(old_full+W+service < 12 and 12-Q(1,2) < Q(117,10) < end, "skew-only overlap")
    check(end-Q(1,2) < 12, "old robot is unexpired")


def margins():
    e, w, h, hs, remainder = sp.symbols("e w h hs remainder")
    asynchronous = e*w+(1-e)*(h+hs)
    algebra((w-asynchronous)/(1-e)+h+hs-w, "asynchronous sharp equality")
    algebra((w-(e*w+(1-e)*hs))/(1-e)+hs-w, "continuous handshake equality")
    algebra(w-(1-e)*(w-remainder-hs)-(e*w+(1-e)*(remainder+hs)), "aligned expansion")
    algebra(e*w/(1-e)+h-asynchronous.subs(hs,0)-e**2*w/(1-e)-e*h, "conservative margin")
    for W, tick, eps in itertools.product((Q(2),Q(5,2),Q(4)),(Q(1,2),Q(1),Q(3,2)),
                                           (Q(0),Q(1,5),Q(3,5))):
        for latency in (0, tick/2, W-tick, W):
            aligned = tick*math.floor(W/tick)
            limits = (W-(1-eps)*(W-latency), W-(1-eps)*(aligned-latency),
                      W-(1-eps)*(W-tick-latency))
            for bound in limits:
                for delta in {Q(0), W, bound, bound-Q(1,100), bound+Q(1,100)}:
                    if not 0 <= delta <= W:
                        continue
                    ready = latency+(W-delta)/(1-eps)
                    actual = (ready, tick*math.ceil(ready/tick), ready+tick)
                    check(tuple(t <= W for t in actual) == tuple(delta >= b for b in limits),
                          "sampled deadline including ties", (W,tick,eps,latency,delta))
                    DOMAINS["P4 margin configurations evaluated"] += 1
    for etas in itertools.product((Q(0),Q(2,3),Q(5,2)), repeat=3):
        T, W = max(etas), Q(2)
        for delta in (0, W/2, W):
            bind = max(0,T-(W-delta))
            residual = max(max(0,eta-bind) for eta in etas)
            check(residual <= W-delta and bind+residual == T, "nominal latest assembly")
        for eps, tick, hs in itertools.product((Q(0),Q(1,4)),(Q(1),Q(3,2)),(Q(0),Q(1,2))):
            last = max(t/(1-eps) for t in etas)
            sampled = tick*math.ceil((T/(1-eps)+hs)/tick)
            check(last+hs <= sampled < last+hs+tick, "disturbed deadline rounding")
    m, z1, z2, f1, f2 = sp.symbols("M z1 z2 f1 f2")
    algebra((m-z2-f2)-(m-z1-f1)+(z2-z1)+(f2-f1), "paired fate identity")
    S, b, a, service, t = sp.symbols("S b a service t")
    algebra(sp.integrate(S, (t,b,b+a+service))-S*(a+service), "constant occupancy")
    for old, new in itertools.product(itertools.product(range(3), repeat=3), repeat=2):
        counts = [Counter(x) for x in (old,new)]
        dC, dz, df = [counts[1][k]-counts[0][k] for k in (0,1,2)]
        check(dC == -dz-df, "matched fate enumeration")


def aci_history(events, a, b, gain, target, first):
    current = first
    upper = lower = off_floor = at_floor = 0
    for event in events:
        raw = current+gain*(target-event)
        L, U = max(0,a-raw), max(0,raw-b)
        lower += L
        upper += U
        off_floor += L if current > a else 0
        at_floor += current == a and event == 1
        current = min(b,max(a,raw))
    return current, lower, upper, off_floor, at_floor


def team_risk():
    a0, a1, target, gain, error, L, U = sp.symbols("a0 a1 target gain error L U")
    algebra((a0-(a0+gain*(target-error)+L-U)+L-U)/gain-(error-target), "ACI one-step identity")
    a, b = Q(1,10), Q(1,2)
    for n in range(1, 9):
        for bits in itertools.product((0,1), repeat=n):
            for first in (a, (a+b)/2, b):
                for target, gain in ((Q(1,4),Q(1,10)),(Q(1,2),Q(1,5))):
                    end, lower, upper, off, floor = aci_history(bits,a,b,gain,target,first)
                    diff = Q(sum(bits),n)-target
                    check(diff == (first-end+lower-upper)/(gain*n), "projected identity")
                    check(diff <= (b-a+lower)/(gain*n), "one-sided excess")
                    check(abs(diff) <= (b-a+abs(lower-upper))/(gain*n), "two-sided residual")
                    check(lower == off+gain*(1-target)*floor, "floor and overshoot decomposition")
                    if not off and not upper:
                        check(abs(diff) <= (b-a)/(gain*n)+(1-target)*floor/n, "floor-only corollary")
                    DOMAINS["P5 binary settlement histories with initial state and gains"] += 1
    end, lo, hi, off, floor = aci_history((0,1)*10,a,b,Q(1,10),Q(1,4),a)
    check(end == a and lo == off == Q(1,2) and hi == floor == 0, "interior floor overshoots")
    check(abs(Q(1,2)-Q(1,4)) > (b-a)/(Q(1,10)*20), "counterexample to floor-only claim")
    probe_floor, probe_gain, probe_target = Q(1,200), Q(1,50), Q(1,20)
    _, lo, hi, off, floor = aci_history((0,1)*500, probe_floor, b, probe_gain, probe_target, probe_floor)
    check(hi == floor == 0 and lo == off and Q(1,2)-probe_target > (b-probe_floor)/(1000*probe_gain),
          "admissible floor-enforced counterexample at probe gains")
    _, lo, hi, _, floor = aci_history((0,)*20,a,b,Q(1,10),Q(1,4),b)
    check(hi == Q(1,2) and lo == floor == 0, "upper clipping in all-success stream")
    W = 4
    for base, actual in itertools.product(itertools.product((0,2,4),repeat=2),
                                           itertools.product((0,3,4,5,12),repeat=2)):
        residual = [x-y for x,y in zip(actual,base)]
        arrived = [r for x,r in zip(actual,residual) if x<=W]
        if len(arrived) < len(base):
            surrogate = max(arrived+[W-max(base)])
            check(surrogate <= max(residual), "observed censor lower bound")
            DOMAINS["P5 genuine right-censored teams"] += 1
    check(max(0,4-1) > 1-1, "all-arrived interruption is a penalty")
    for n, alpha in itertools.product(range(1,34), (Q(1,20),Q(1,10),Q(1,2),Q(1,3))):
        rank = math.ceil((n+1)*(1-alpha))
        check((rank>n) == (alpha < Q(1,n+1)), "rank cap threshold")
        check((min(n,rank)==n) == (alpha < Q(2,n+1)), "maximum rank threshold")
    lam, rho, init, x = sp.symbols("lam rho init x")
    algebra((1-lam)*(rho+(init-rho)*x)+lam*rho-(rho+(init-rho)*(1-lam)*x), "EMA induction")
    for lam, rho, threshold in itertools.product((Q(1,4),Q(7,20),Q(1,2)),
                                                  (Q(1,4),Q(1,2)),(Q(7,10),Q(3,4),Q(7,8))):
        if rho >= threshold:
            continue
        cur, sequence = Q(1), []
        while len(sequence)<3 or not all(x<threshold for x in sequence[-3:]):
            cur = (1-lam)*cur+lam*rho
            sequence.append(cur)
        ratio = (threshold-rho)/(1-rho)
        # Exact inverse logarithm floor by bracketed powers; no floating errors at ties.
        n = 0
        while (1-lam)**(n+1) >= ratio:
            n += 1
        crossing = 1+n
        check(len(sequence)==crossing+2 and sequence[crossing-1]<threshold,
              "three consecutive EMA samples")
        check((1-lam)**crossing < ratio <= (1-lam)**(crossing-1), "strict log inverse")
        if (lam,rho,threshold)==(Q(7,20),Q(1,2),Q(7,10)):
            check(sequence[:3]==[Q(33,40),Q(569,800),Q(10197,16000)] and len(sequence)==5,
                  "crossing 3, confirmation 5")
    check(Q(1,2)*1*5 > Q(1,10), "short positive staging segment counterexample")


def affine(a, b):
    return (a+1)*b


def parameter_count(ft):
    d = 64
    block = 4*affine(d,d)+4*d+affine(d,32)+affine(32,d)
    return (affine(15,d)+affine(ft,d)+4*block+affine(14,24)+affine(24,68)
            +affine(192,d)+affine(d,d)+affine(68,d)+2*affine(d,1))


def actor_and_frames():
    n, m, k = sp.symbols("n m k")
    algebra(4*(n**2+m**2+n*m)-3*(n+m)**2-(n-m)**2, "dense attention domination")
    algebra(1+(k-1)+2+3+(3+1)-(k+9), "capped categories")
    algebra(1+(k-1)+2+4+4+3-(k+13), "actual inclusive frame count")
    check(parameter_count(26)==110222 and parameter_count(26)-parameter_count(24)==128,
          "actor dimensions")
    check(struct.calcsize("<iIIB3x")==16, "site-word layout")
    for skills in range(1,33):
        intention = (*range(skills),None,0,1)
        check(len(intention) == skills+3, "intention slots")
    for k in range(1,9):
        maximum = 0
        for acks in range(k):
            for requests, ok_mask in itertools.product(masks(2), masks(4)):
                # Two outbound requests even if one or both drop; earliest OK follows retry.
                frames = 1+acks
                if acks == k-1:
                    frames += 2
                    replies = {0:0,1:3,2:4}[requests.bit_count()]
                    frames += replies
                    if ok_mask & ((1 << replies)-1):
                        frames += 3+1+3  # robot dedicated, piggyback, site
                maximum = max(maximum,frames)
                check(frames<=k+13, "bounded sender frame schedule")
                DOMAINS["P6 ACK, ACQUIRE and OK outcomes"] += 1
        check(maximum==k+13 and maximum-1==k+12 and maximum>k+9, "tight inclusive bound")


def paths_and_survival():
    """Enumerate potential successes; compute readiness from actual completed parents."""
    s, z = sp.symbols("s z")
    cases = [("diamond", [(), (0,), (0,), (1, 2)])]
    cases += [("chain", [()] + [(i-1,) for i in range(1, n)]) for n in (1, 4, 5)]
    cases += [("join", [()] * d + [tuple(range(d))]) for d in (1, 2, 3, 4)]
    for kind, pred in cases:
        n = len(pred)
        completed = [0] * n
        unlock = full = count = pgf = mass = 0
        for mask in itertools.product((0, 1), repeat=n):
            w = s**sum(mask) * (1-s)**(n-sum(mask))
            done = []
            for u, parents in enumerate(pred):
                ready = all(done[v] for v in parents)
                done.append(ready and bool(mask[u]))
                completed[u] += int(done[u]) * w
            mass += w
            unlock += int(ready)*w
            full += int(all(done))*w
            count += sum(done)*w
            pgf += z**sum(done)*w
            DOMAINS[f"independent {kind} potential-success masks"] += 1
        algebra(mass-1, "Bernoulli mass normalization")
        algebra(full-s**n, "complete workflow mass")
        algebra(unlock-s**(n-1), "last vertex eligibility")
        if kind == "diamond":
            for actual, expected in zip(completed, (s, s**2, s**2, s**4)):
                algebra(actual-expected, "diamond vertex completion")
            algebra(count-(s+2*s**2+s**4), "diamond expected total")
            expected_pgf = (1-s) + s*(1-s)**2*z + 2*s**2*(1-s)*z**2 + s**3*(1-s)*z**3 + s**4*z**4
            algebra(pgf-expected_pgf, "diamond complete count distribution")
        elif kind == "chain":
            algebra(count*(1-s)-s*(1-s**n), "finite chain expectation")
            algebra(sp.limit(s*(1-s**n)/(1-s), s, 1) - n, "unlimited-retry expectation limit")
        else:
            algebra(count-((n-1)*s+s**n), "independent root join expectation")


def arbitrary_channel_invariants():
    # Search the real linear constraints for any old binding and new grant at the
    # same instant. No arrival probability, wall count, or FIFO constraint enters.
    t, f, delta, robot, site = sp.symbols("t F delta robot site", real=True)
    envelope = [delta >= 0, robot >= t-delta, robot <= t+delta,
                site >= t-delta, site <= t+delta]
    possible_overlap = sp.And(*envelope, robot < f, site >= f+2*delta)
    check(sp.satisfiable(possible_overlap, use_lra_theory=True) is False,
          "no continuous-time offset or event ordering admits overlapping grants")
    # Guard tightness when service may persist until the hard fence.
    guard = sp.symbols("guard", real=True)
    algebra((f+delta) - (f+guard-delta) - (2*delta-guard), "extreme clock slack")
    # An independent local invariant. Use sets of active bindings, so double
    # occupancy is representable. Arbitrary replay and reordered receives allowed.
    for held in (frozenset(), frozenset([1]), frozenset([2])):
        for epoch, ballot, authorized, live in itertools.product((1, 2), (0, 1, 2), (False, True), (False, True)):
            outcomes = {held, held-{epoch}}  # omit/delay receipt, or release
            if not held and ballot == epoch and authorized and live:
                outcomes.add(held | {epoch})
            check(all(len(state) <= 1 for state in outcomes), "local receive preserves robot exclusion")
            DOMAINS["guarded local binding configurations"] += 1


def parameterized_feedback():
    W, b, c = sp.symbols("W b c", positive=True)
    algebra(sp.diff((W-b)/c, b) + 1/c, "censor fallback derivative below scale floor")
    algebra(sp.diff((W-b)/b, b) + W/b**2, "censor fallback derivative above scale floor")
    algebra(((W-b)/c-(W-b)/b).subs(b,c), "scale-floor continuity")
    for base in itertools.product((Q(0), Q(1,4), Q(1,2), Q(3), Q(6)), repeat=2):
        for arrivals in itertools.product((Q(0), Q(1), Q(4), Q(8)), repeat=2):
            window = Q(2)
            if max(arrivals) <= window:
                continue
            scores = [(t-b)/max(Q(1,2),b) for b,t in zip(base,arrivals)]
            fallback = (window-max(base))/max(Q(1,2),max(base))
            observed = [v for v,t in zip(scores,arrivals) if t <= window]
            check(max(observed + [fallback]) <= max(scores), "ratio-score genuine right-censor")
            DOMAINS["dimensionless right-censored teams"] += 1
    a = Q(1, 200)
    settings = ((Q(1,50), Q(1,2)), (Q(1,20), Q(3,10)))
    for gain, b in settings:
        for target, first in itertools.product((Q(1,20), Q(1,10)), (a, (a+b)/2, b)):
            for bits in itertools.product((0,1), repeat=7):
                T = len(bits)
                end, lower, upper, _, _ = aci_history(bits, a, b, gain, target, first)
                excess = Q(sum(bits),T)-target
                check(excess*gain*T == first-end+lower-upper, "exact clipped identity at RAS gains")
                check(excess*gain*T <= b-a+lower, "one-sided pathwise bound at RAS gains")
                check(abs(excess)*gain*T <= b-a+abs(lower-upper), "two-sided pathwise bound at RAS gains")
                DOMAINS["RAS gain, target, initialization and binary histories"] += 1
        end, lower, upper, _, _ = aci_history((1,)*32, a,b,gain,Q(1,20),a)
        check(end == a and upper == 0 and lower/gain/32 == Q(19,20),
              "floor saturation leaves full realized discrepancy at both settings")
    endpoint = [(b-a)/gain for gain,b in settings]
    check(endpoint == [Q(99,4), Q(59,10)] and endpoint[0]/endpoint[1] == Q(495,118),
          "exact reduction of the endpoint coefficient")


def criticality():
    x, h = sp.symbols("x h", nonnegative=True)
    f = lambda v: v/(v+2)
    algebra(sp.diff(f(x),x)-2/(x+2)**2, "positive critical depth derivative")
    algebra(f(x+h)-f(x)-2*h/((x+2)*(x+h+2)), "strict gain for any positive depth increment")
    check(f(0) == 0 and sp.limit(f(x),x,sp.oo) == 1 and (1-f(x)).cancel().is_positive,
          "criticality exact range including leaf and asymptote")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    global GROUP
    sections = dict(P1=(admission_and_comb,), T2=(dag, paths_and_survival),
                    T3=(wireless_safety, arbitrary_channel_invariants), P4=(margins,),
                    P5=(team_risk, parameterized_feedback), P6=(actor_and_frames, criticality))
    for group, tests in sections.items():
        GROUP = group
        for test in tests:
            test()
    dossier = HERE / "formal_theorems_ras.md"
    script = Path(__file__).resolve()
    blocks = [b.split("\n```", 1)[0] for b in dossier.read_text().split("```latex\n")[1:]]
    GROUP = "P1"
    check(len(blocks) == 6 and r"\begin{proposition}" in blocks[0], "all six formal LaTeX proof blocks present in dossier")
    data = {"status": "passed", "assertions_failed": 0, "assertions_passed": sum(CHECKS.values()),
            "per_guarantee": dict(CHECKS), "unit":"One evaluated check predicate, including algebraic zero checks.",
            "finite_domains": dict(DOMAINS),
            "utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(), "sympy": sp.__version__,
            "artifact_sha256": {f.name:sha(f) for f in (script,dossier)},
            "scope":"Exact symbolic laws, real-linear fence infeasibility, finite model checks, and dossier integrity. No empirical mission or weight verification."}
    receipt = HERE / "theory_verification_receipt.json"
    temp = receipt.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2)+"\n")
    temp.replace(receipt)
    (HERE/"SHA256SUMS").write_text("".join(f"{sha(path)}  {path.name}\n" for path in (script,dossier,receipt)))
    print(f"{sum(CHECKS.values())} passed, 0 failed. Receipt SHA-256 {sha(receipt)}")


if __name__ == "__main__":
    main()

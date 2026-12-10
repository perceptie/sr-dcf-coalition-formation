from dataclasses import replace
import unittest

from ..baselines.policies import GreedyStaged
from ..wireless.nlos import WallGrid
from ..wireless.stress import StressEnv
from .wireless_fixtures import drive, fixture, mac_checks


class Wireless(unittest.TestCase):
    def test_matched_retries_and_skew(self):
        for delta in (50,100):
            for guard in (True,False):
                row,_=drive("qf",delta,guard,challenge=True)
                self.assertEqual(row["register_bytes"],16)
                self.assertEqual(row["double_booking"]+row["task_split_pairs"],0)
                self.assertEqual(row["observed_overlap_site_vs_old_robot_ms"],0 if guard else 2*delta)
        for variant in ("qf","eager"):
            ok, trace=drive(variant)
            starts=[t for t,k,_ in trace if k=="acquire"]
            self.assertEqual(starts,[400,600] if variant=="qf" else [0,200])
            fail,_=drive(variant,lost_ack=True)
            self.assertEqual(fail["orphan_grants"],int(variant=="eager"))
            self.assertEqual(ok["full"],1)

    def test_wall_grid_and_mac(self):
        grid=WallGrid([(1,2,.1,1),(2,2,.15,1)])
        for a,b in [((0,2),(3,2)),((3,2),(0,2))]:
            self.assertEqual(grid.crossings(a,b),2)
            self.assertEqual(grid.drop_probability(a,b,.5),.75)
        self.assertEqual(grid.crossings((0,3),(3,3)),0)
        self.assertEqual(grid.crossings((0,1.2),(.5,1.2)),0)
        self.assertEqual(WallGrid([(1,2,.5,1),(1.5,2,.5,1)]).crossings((0,2),(3,2)),1)
        self.assertTrue(mac_checks()["beacon_and_control_share_slot"]["collided_control"])

    def test_lossy_missions(self):
        f=fixture("cas",near=True)
        totals = dict(full=0,attempts=0,beacon_wall_drops=0,control_collision_drops=0,
                      control_independent_drops=0,control_wall_drops=0)
        # Same-site, competing teams on both sides of a wall. Some losses must
        # occur in every channel component and some contracts must still commit.
        for seed in range(18):
            d=dict(f.data,starts=[(4.4,3.2),(4.8,3.2),(6.4,3.2),(6.8,3.2)],
                   tasks=[dict(f.data["tasks"][0],position=(6.8,3.2))])
            cfg=replace(f.cfg,packet_loss=.2,horizon=20)
            e=StressEnv(cfg,seed,d,"qf",.25,50,True,.5)
            while e.t<cfg.horizon and not e.done.all():
                e.tick(GreedyStaged())
            stats=e.results()["protocol"]
            self.assertEqual(stats["double_booking"]+stats["split_pairs"],0)
            for k in totals:
                totals[k]+=stats.get(k,0)
        self.assertTrue(all(totals.values()),totals)

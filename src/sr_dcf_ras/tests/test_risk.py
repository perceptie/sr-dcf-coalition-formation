import unittest
from types import SimpleNamespace

import numpy as np

from ..risk.gate import ClosedLoopTC, DecoupledTeamCens, GateOnly, SpeedID


class Risk(unittest.TestCase):
    def test_censoring_and_alpha(self):
        for score in ("add","mult"):
            for gamma, cap in ((.05,.30),(.02,.50)):
                g=DecoupledTeamCens(2,score=score,gamma_aci=gamma,alpha_max=cap)
                for i,reason in enumerate(("completed","assembly_timeout","assembly_timeout","mission_horizon")):
                    g.bind(i,(0,1),[2.,4.],0,8)
                    if i in (0,1):
                        g.arrive(i,0,5.)
                    if i==0:
                        g.arrive(i,1,6.)
                    event=g.close(i,reason)
                    if i==0:
                        self.assertEqual(event["score"],3 if score=="add" else 1.5)
                    elif i in (1,2):
                        self.assertEqual(event["score"],4 if score=="add" else (1.5 if i==1 else 1))
                        self.assertAlmostEqual(g.alpha,max(.005,event["alpha_before"]-.9*gamma))
                    else:
                        self.assertNotIn("score",event)
                self.assertFalse(g.active)
                self.assertEqual(len(g.samples),7)
                for i in range(400):
                    g.bind(i,(0,),[2.],0,8)
                    g.arrive(i,0,2.)
                    g.close(i,"completed")
                self.assertEqual(len(g.samples),32)
                self.assertEqual(g.alpha,cap)
        self.assertFalse(GateOnly(2).actor_health)
        self.assertTrue(ClosedLoopTC(2).actor_health)
        self.assertFalse(DecoupledTeamCens(2).actor_health)

    def test_ema_both_phases(self):
        env=SimpleNamespace(t=0,pos=np.zeros((2,2)),v=np.ones(2),targets=[(100,0)]*2,
                            stage=np.array([0,-1]),lock=np.array([-1,0]))
        speed=SpeedID(2)
        for _ in range(6):
            speed.remember(env)
            env.pos[:,0]+=.5
            env.t+=1
            speed.observe(env)
        np.testing.assert_allclose(speed.rho,.5+.5*.65**6)
        np.testing.assert_array_equal(speed.updates,[[6,0],[0,6]])
        self.assertTrue(speed.detected.all())
        np.testing.assert_array_equal(speed.first_detection_s,[5,5])

    def test_member_gate_and_static_control(self):
        from ..risk.gate import StaticGate
        g = GateOnly(2, score="add")
        g.bind("a",(0,1),[1.,2.],10.,8.)
        g.arrive("a",0,13.)
        self.assertEqual(g.samples[-1],2.)
        n = len(g.samples)
        g.arrive("a",0,14.)
        self.assertEqual(len(g.samples),n)
        before = g.alpha
        event = g.close("a","assembly_timeout",18.)
        self.assertEqual(event["censored"],1)
        self.assertLess(g.alpha,before)
        self.assertEqual(StaticGate(2,1.5).predict(4.,0),5.5)

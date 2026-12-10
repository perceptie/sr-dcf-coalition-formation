import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from ..baselines.policies import RULES, HeteroMRTAAdapt
from ..env.mrta_env import Config, Env
from ..env.observations import FE, FR, FT, observation, critic_observation
from ..env.workflow import Workflow, parents_for
from ..models.numpy_actor import NumpyActor
from ..models.parity import compare
from ..models.sr_dcf_net import Actor, Critic
from ..risk.gate import SpeedID
from ..train.curriculum import FAMILIES, MAPS, SEEDS, seed_base, training_case, validation_cases
from ..train.mappo import optimize
from ..train.rollout import episode


class Core(unittest.TestCase):
    def test_actor_parity_and_ppo(self):
        torch.manual_seed(36)
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp)/"a.npz"
            for kind in ("SR-DCF","HeteroMRTAAdapt"):
                a = Actor(kind)
                a.export(path)
                self.assertEqual(a.tin.in_features,26)
                self.assertLess(compare(a,path),1e-5)
                if kind=="HeteroMRTAAdapt":
                    self.assertFalse(HeteroMRTAAdapt(NumpyActor(path)).staged)
                else:
                    self.assertEqual(sum(v.numel() for v in a.parameters()),110222)
            cfg = Config(n=6,m=6,topology="join",horizon=5)
            actor, critic = Actor(),Critic()
            actor.export(path)
            rows = [episode((str(path),1,123,cfg,"none",True,i,"sr_dcf",None)) for i in range(4)]
            old = actor.score.weight.detach().clone()
            optimizer = torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=.001)
            losses = optimize(actor,critic,optimizer,rows,np.random.default_rng(13),microbatch=16)
            self.assertTrue(np.isfinite(list(losses.values())).all())
            self.assertFalse(old.equal(actor.score.weight))

    def test_topologies_and_cascade(self):
        for topo, width, max_depth in (("chain",3,2),("join",3,1),("chain4",4,3),
                                       ("chain5",5,4),("diamond",5,3)):
            env = Env(Config(n=6,m=width,topology=topo,max_task_timeouts=1),143)
            env.prepare()
            feats = env.workflow.features
            self.assertAlmostEqual(feats[:,0].max(),max_depth/(max_depth+2))
            if topo=="diamond":
                self.assertAlmostEqual(feats[0,1],4/5)
            parents = parents_for(topo,width)
            for i, group in enumerate(parents):
                self.assertTrue(env.open[i])
                self.assertTrue(all(env.done[j] for j in group))
                env.done[i]=True
                env.t+=1
                env.prepare()
                for j in range(i+1,width):
                    self.assertEqual(env.open[j],all(env.done[k] for k in parents[j]))
            env = Env(Config(n=6,m=width,topology=topo,max_task_timeouts=1),143)
            env.aborted[0]=True
            env.prepare()
            self.assertTrue(env.aborted[-1])
            self.assertFalse(env.open[-1])
        self.assertAlmostEqual(Workflow([(2,),(),(1,)]).features[1,0],.5)
        for invalid in (([1],[0]),([3],[])):
            with self.assertRaises(ValueError):
                Workflow(invalid)

    def test_features_and_families(self):
        self.assertEqual((FR,FT,FE),(15,26,14))
        for topo in ("flat","chain"):
            env = Env(Config(n=8,m=12,topology=topo,scarce=True),651)
            env.prepare()
            ids, obs = observation(env,0)
            _, other = observation(env,0,kind="HeteroMRTAAdapt")
            np.testing.assert_array_equal(obs["t"][:,24:],other["t"][:,24:])
            self.assertEqual(bool(obs["t"][:,24:].any()),topo=="chain")
            self.assertFalse(observation(env,0,"no_dag_feat")[1]["t"][:,24:].any())
            self.assertFalse(observation(env,0,"no_edge")[1]["e"].any())
            self.assertEqual(critic_observation(env)[1].shape[1],26)
            nominal=obs["e"][0,:,0].copy()
            env.actor_health=True
            env.speed_id=SpeedID(env.n)
            env.speed_id.rho[0]=.5
            np.testing.assert_allclose(observation(env,0)[1]["e"][0,:,0],2*nominal)
            env.eta[0,ids[0]]=1
            env.stage[0]=ids[0]
            self.assertAlmostEqual(env.training_action_reward(0,-1,ids,np.ones(len(ids),bool)),-.31)
        for rule in RULES.values():
            e=Env(Config(n=6,m=6,horizon=5),987)
            self.assertTrue(np.isfinite(e.step(rule())))
        self.assertEqual(len(RULES)+1,9)

    def test_curriculum_and_validation(self):
        training = set()
        for seed in SEEDS:
            cases = [training_case(seed,i) for i in range(1080)]
            ids={s for s,_,_ in cases}
            self.assertEqual(min(ids),seed_base(seed))
            self.assertFalse(training & ids)
            training.update(ids)
            self.assertEqual(sum(f is not None for _,_,f in cases),378)
            cfg=[c for _,c,_ in cases]
            self.assertEqual(set(c.layout for c in cfg),set(MAPS))
            self.assertTrue(all(6<=c.n<=14 and 6<=c.window<=16 and .05<=c.congestion<=.25 for c in cfg))
            dag=[c for c in cfg if c.topology!="flat"]
            self.assertEqual(len(dag),378)
            self.assertEqual(sum(c.topology=="chain" for c in dag),189)
            self.assertEqual(sum(c.max_task_timeouts==1 for c in dag),189)
            self.assertEqual(sum(c.mode=="AT" and c.scarce for c in dag),284)
            self.assertEqual(sum(np.isfinite(c.view_radius) for c in cfg),211)
        val=list(validation_cases())
        self.assertEqual(len({s for s,_,_ in val}),36)
        self.assertFalse(training.intersection(s for s,_,_ in val))
        self.assertEqual({c.topology for _,c,_ in val},{"join","chain","flat"})
        self.assertTrue(any(np.isfinite(c.view_radius) for _,c,_ in val))
        self.assertTrue(any(c.arrivals=="dynamic_bernoulli" for _,c,_ in val))
        self.assertEqual(len(FAMILIES),9)

    def test_physical_timeout_cascades_and_no_revision_locks(self):
        from ..baselines.policies import GreedyStaged
        cfg = Config(n=4,m=3,topology="chain",window=1,max_task_timeouts=1)
        env = Env(cfg,239)
        env.prepare()
        env.pos[:]=(1.,1.)
        env.sites[0]=(12.,12.)
        env.bind(0,[0,1])
        env.t=1.
        env.settle()
        env.prepare()
        self.assertTrue(env.aborted.all())
        self.assertEqual(env.task_timeouts.tolist(),[1,0,0])
        self.assertEqual(env.metrics()["assembly_timeouts"],1)
        class Locked(GreedyStaged):
            ablation="no_revision"
            def choose(self,e,i):
                if i==0:
                    raise AssertionError("locked staged robot was asked to rebid")
                return -1
        env=Env(Config(n=6,m=6),1117)
        env.prepare()
        env.stage[0]=np.flatnonzero(env.mask(0))[0]
        previous=env.stage[0]
        env.decide(Locked())
        self.assertEqual(env.stage[0],previous)

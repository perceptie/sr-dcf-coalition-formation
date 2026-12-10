"""60 Hz planar rigid-body executor. All decisions read measured body poses."""
import importlib.metadata

import numpy as np

from ..env.maps import RADIUS


class BulletMotion:
    def __init__(self, env):
        import pybullet as pb
        if importlib.metadata.version("pybullet") != "3.2.7":
            raise RuntimeError("the specified physics runtime requires PyBullet 3.2.7")
        self.pb = pb
        self.client = pb.connect(pb.DIRECT)
        self.steps = 0
        kw = dict(physicsClientId=self.client)
        pb.setTimeStep(1/60, **kw)
        pb.setGravity(0, 0, 0, **kw)
        pb.setPhysicsEngineParameter(numSolverIterations=50, deterministicOverlappingPairs=1, **kw)
        size = env.cfg.size
        walls = [(-.25,size/2,.25,size/2+.5),(size+.25,size/2,.25,size/2+.5),
                 (size/2,-.25,size/2+.5,.25),(size/2,size+.25,size/2+.5,.25)]
        for x, y, hx, hy in [*env.map.obstacles, *walls]:
            shape = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[hx,hy,.5], **kw)
            pb.createMultiBody(0, shape, basePosition=[x,y,.25], **kw)
        shape = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=RADIUS, height=.25, **kw)
        self.bodies = []
        for x, y in env.pos:
            body = pb.createMultiBody(1, shape, basePosition=[x,y,.125], **kw)
            pb.changeDynamics(body, -1, lateralFriction=.4, restitution=0, linearDamping=0,
                              angularDamping=1, localInertiaDiagonal=[0,0,0], **kw)
            self.bodies.append(body)

    def advance(self, env, end_ms, speeds):
        pb, cid = self.pb, self.client
        while (self.steps + 1)*1000 <= end_ms*60:
            before = env.pos.copy()
            for i, body in enumerate(self.bodies):
                route = env.routes[i]
                while route and np.linalg.norm(before[i]-route[0]) < .10:
                    route.pop(0)
                vel = np.zeros(2)
                if route:
                    vector = np.asarray(route[0]) - before[i]
                    vel = vector * min(60., speeds[i]/max(1e-6, np.linalg.norm(vector)))
                    delta = before[i] - before
                    dist = np.linalg.norm(delta, axis=1)
                    near = (dist > .001) & (dist < .85)
                    if near.any():
                        vel += ((.85*(.85-dist[near]) / ((.85-2*RADIUS)*dist[near]))[:,None]*delta[near]).sum(0)
                    vel *= min(1., speeds[i]/max(1e-6, np.linalg.norm(vel)))
                pb.resetBaseVelocity(body, linearVelocity=[*vel,0], angularVelocity=[0,0,0], physicsClientId=cid)
            pb.stepSimulation(physicsClientId=cid)
            self.steps += 1
            env.pos[:] = [pb.getBasePositionAndOrientation(body, physicsClientId=cid)[0][:2]
                          for body in self.bodies]
            travel = np.linalg.norm(env.pos-before, axis=1)
            env.distance += travel.sum()
            env.idle_distance += travel[env.lock<0].sum()
            env.t = self.steps/60
            env.settle_epochs()
        env.reserved += (end_ms-env.ms)/1000 * (env.lock >= 0).sum()
        env.t, env.ms = end_ms/1000, end_ms

    def close(self):
        self.pb.disconnect(self.client)

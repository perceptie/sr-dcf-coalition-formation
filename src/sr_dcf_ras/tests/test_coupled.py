import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch

from ..models.sr_dcf_net import Actor
from .coupled_case import run


class Coupled(unittest.TestCase):
    def test_kinematic_and_pybullet(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path=Path(tmp)/"smoke_actor.npz"
            torch.manual_seed(504)
            actor=Actor()
            with torch.no_grad():
                actor.hold.bias.fill_(-4)
            actor.export(path)
            run(path,False)
            subprocess.run([os.environ["SR_DCF_PHYSICS_PYTHON"],"-m",
                            "sr_dcf_ras.tests.coupled_case",str(path)],check=True)

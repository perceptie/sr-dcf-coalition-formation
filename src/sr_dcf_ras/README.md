# Simulation and training

Run commands from the repository root. [The main guide](../../README.md) explains how to reconstruct every published exhibit from the archived runs. The examples below exercise the simulators or train new weights. Use separate destinations for generated files.

## Simulation entry points

| Component | Entry point | Scope |
|---|---|---|
| Ideal award | [Env.step](env/mrta_env.py) | Local choices and central, instantaneous team selection |
| Radio award | [Wireless protocols](wireless) | Peer acknowledgements, site requests, grant delivery and timeouts |
| Coupled execution | [CoupledStack.run](coupled/stack.py) | Radio events, admission and motion with optional rigid bodies |
| Kinematic design | [t15_design.py](eval/t15_design.py) | Suites, test seeds, methods and task graphs for Tiers 1–5 |
| Transfer and joint design | [t67_common.py](eval/t67_common.py) | Matrix of 7,400 runs including grouped ten-mission streams |
| Rigid-body replay | [replay_figure1.py](../../scripts/replay_figure1.py) | Re-execution of the four policies in the opening example |
| Training cases | [curriculum.py](train/curriculum.py) | Matched scenarios for each family and the shared validation set |

The experimental diamond in Tier 4 uses four nodes per component. The generator in `t15_design.py` sets every release to zero and replaces the default parents with an empty set, two children of the root and their join. The general-purpose `diamond` template in [workflow.py](env/workflow.py) appends a fifth node. Refer to the evaluated design when rebuilding those inputs.

`DecoupledTeamCens` uses the nominal observation for the actor, adjusts the admission time for measured speed and updates a shared history at settlement. `ClosedLoopTC` also changes actor features. `GateOnly` updates on member arrivals. `StaticGate` uses a fixed margin. The protocol names `qf`, `eager`, `p2p` and `half_p2p` distinguish vote-first, site-first and two peer-only mechanisms.

### Running local checks

Use a Unix environment with a C++17 compiler available as `g++`. The route table builder uses file locks. The full tests require CPU PyTorch and PyBullet 3.2.7. The rigid-body test launches an interpreter named by `SR_DCF_PHYSICS_PYTHON`. Set it to a separate Python 3.11 environment with PyBullet if needed.

```bash
export PYTHONPATH="$PWD/src"
export SR_DCF_CACHE="$PWD/outputs/routes"
export SR_DCF_PHYSICS_PYTHON="$(command -v python)"
python -m unittest discover -s src/sr_dcf_ras/tests -t src -v
```

For the two strict rigid-body replays use [the physics environment and build flags](../../README.md#rigid-body-replays).

The full rolling MILP control uses CBC on Linux with `memfd_create` and `/proc/self/fd`. The archived timing and resource measurements concern their original host. The batch drivers preserve their runtime checks and expect a prepared read-only map cache. The original Tiers 7a–7b drivers use Python 3.12, while the PyBullet batches use Python 3.11. The 20 input scenes for 6a, the margin sweep and the risk streams are included by hash in [scenarios.json.gz](../../data/tiers_6_7/scenarios.json.gz). Both [the aggregation script](../../scripts/rebuild_statistics.py) and the small replay restore the relevant inputs in temporary directories.

## A training run

The original environment used Python 3.12.3, NumPy 1.26.4, PyTorch 2.6.0+cu124 and a single visible NVIDIA GeForce RTX 2080 Ti. [fit.py](train/fit.py) checks this GPU and the visible index explicitly. Set up this training environment separately from the pinned artifact analysis.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/src"
export SR_DCF_CACHE="$PWD/outputs/training-routes"
python -m sr_dcf_ras.train.fit sr_dcf 730101 --out outputs/training --workers 16 --microbatch 256
```

The full run uses 180 updates. Six scenarios with four independent samples each yield 24 episodes per update. The logical minibatch size is 512 and the microbatch controls gradient accumulation. Validation runs every 15 updates. A checkpoint can resume at an optimizer boundary only under the matching configuration. [The model guide](../../models/README.md) gives all families, seeds and selection rules.

The training configuration records the source hash at training time. The public tree includes subsequent packaging, portability and analysis changes. The training-only `train.verify` and `train.audit` commands expect optimizer checkpoints and resource logs from a new training campaign. Use [verify_models.py](../../scripts/verify_models.py) for the released inference files. Reporting helpers in `eval` document the original run environment and layout-stratified analysis. Use [seed_blocks.py](../../scripts/seed_blocks.py) for the cross-layout inference in the manuscript.

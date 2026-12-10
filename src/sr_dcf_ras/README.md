# SR-DCF RAS

从包含 `sr_dcf_ras/` 的目录运行 Python 模块。运动学和训练使用 NumPy、PyTorch、PuLP 和 C++17 编译器。物理执行使用另一个装有 PyBullet 3.2.7 和 NumPy 的解释器。地图缓存位于 `SR_DCF_CACHE`。

## 测试和训练

设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`、`CUDA_VISIBLE_DEVICES=0`，并把 `SR_DCF_PHYSICS_PYTHON` 指向物理解释器。以下命令使用运动学和训练环境的 Python。

```sh
python -m unittest discover -s sr_dcf_ras/tests -t . -v
python -m sr_dcf_ras.train.fit sr_dcf 730101 --out models --workers 16 --microbatch 256
```

`fit` 每次从头训练一个模型，已有匹配配置的运行可从优化器边界恢复。每次更新使用 6 个场景和每场 4 个独立策略采样副本。逻辑小批量为 512，`--microbatch` 控制梯度累积。每 15 次更新在固定的 36 个场景上做贪心验证。最佳权重按验证完成率、未塑形任务回报和较早更新依次排序。

完整矩阵的入口为 `python -m sr_dcf_ras.train.benchmark pilot/final` 和 `python -m sr_dcf_ras.train.queue .`。前者比较同一场景流的 10 次更新并保存实测资源记录。后者读取选定并发数，逐模型执行训练和核验。`python -m sr_dcf_ras.train.verify models --seal` 检查 27 个模型并生成 SHA-256 清单。

## 环境入口

常规集中授标的运动学环境通过 `Env.step(policy)` 推进。无线协议通过 `StressEnv.tick(policy)` 推进一个决策周期。Tier 7 的整场入口为 `CoupledStack.run(policy)`，联合运行无线事件、风险门和运动，并在结束时释放物理客户端。

```python
import json
from pathlib import Path
from sr_dcf_ras.baselines.policies import Learned
from sr_dcf_ras.coupled.stack import CoupledStack
from sr_dcf_ras.env.mrta_env import Config
from sr_dcf_ras.models.numpy_actor import NumpyActor
from sr_dcf_ras.risk.gate import DecoupledTeamCens

folder = Path("models/sr_dcf/730101")
cfg = json.loads((folder / "config.json").read_text())
actor = NumpyActor(folder / "best_actor.npz")
policy = Learned(actor, kind=cfg["kind"], ablation=cfg["ablation"])
mission = Config(n=8, m=18, topology="join", mode="AT", scarce=True,
                 max_task_timeouts=1, comm_radius=8, view_radius=8, packet_loss=.2)
gate = DecoupledTeamCens(mission.n, score="mult", gamma_aci=.05,
                         alpha_min=.005, alpha_max=.30)
result = CoupledStack(mission, 1900000, risk=gate, protocol="qf", p_wall=.25,
                      collision=.15, delta_ms=50, fault="NS2", physics=True).run(policy)
```

`ClosedLoopTC` 将健康修正 ETA 传入演员。`DecoupledTeamCens` 保留名义演员输入，用健康估计和团队残差决定准入。`GateOnly` 在成员到达时更新，`StaticGate` 使用固定缓冲。无线协议名为 `qf`、`eager`、`p2p`、`half_p2p`。半径门控要求参与者在任务站的半通信半径内宣布资格。

生成的 DAG 可选 `chain`、`join`、`chain4`、`chain5` 和 `diamond`。四阶段菱形由起点、两个并行节点、汇合节点和终点构成。自定义场景在各任务的 `parents` 中给出父任务索引，索引顺序可以与拓扑顺序不同。严格模式在一次超时后终止该任务，并向后代传播不可完成状态。

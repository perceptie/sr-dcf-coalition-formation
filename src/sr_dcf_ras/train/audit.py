"""Render the audit from verified per-run records and recorded benchmark samples."""
import argparse
import json
from pathlib import Path

from .verify import inspect


def render(models, benchmark, destination):
    rows,manifest=inspect(models,parity=False)
    if (models/"SHA256SUMS").read_text()!=manifest:
        raise ValueError("local manifest mismatch")
    config=json.loads((models/"sr_dcf/730101/config.json").read_text())
    bench=json.loads(benchmark.read_text())
    selected=bench["selected"]
    text=["# SR-DCF RAS 训练审计", "",
          "27 次训练各完成 180 次更新和 4,320 个回合，共 116,640 个训练回合。每个检查点按固定 36 个场景计算平均任务完成率和平均未塑形任务回报。最佳检查点先按完成率、再按回报选取，同分取较早更新。","",
          f"训练使用 {config['gpu']}、Python {config['python']}、PyTorch {config['torch']} 和 NumPy {config['numpy']}。CPU 使用导出的 NumPy 演员，优化器使用 GPU 0。源码 SHA-256 为 `{config['source_sha256']}`。","",
          "三个训练种子的场景编号分别为 1730000–1731079、1750000–1751079 和 1770000–1771079。每个种子使用 702 个平面或动态场景、189 个链和 189 个双亲汇合场景，每个场景配对采样四次。故障训练在其中 378 个场景的两个执行器上注入 50% 永久减速。验证集固定使用 1820000–1820035，地图为 open、rooms、aisles。","",
          "完整性核验覆盖 189 个必需文件，两端逐项校验 SHA-256。导出核验逐张量比对检查点权重，并对掩码图、空图及真实工作流观测比较 PyTorch 与两种 NumPy 前向。训练损失、KL、每轮场景编号、验证结果和终点记录均通过检查。","",
          "## 并发基准","",
          "| 并发作业 | 每作业采样进程 | 更新/小时 | GPU 0 显存峰值 MiB | 主机 CPU 平均使用率 | 最低可用内存 GiB |",
          "|---:|---:|---:|---:|---:|---:|"]
    for r in bench["candidates"]:
        text.append(f"| {r['jobs']} | {r['workers']} | {r['updates_per_hour']:.1f} | {r['peak_gpu_mib']} | {r['cpu_mean_pct']:.1f}% | {r['min_available_gib']:.1f} |")
    text+=["",f"按三秒采样监测资源，在实测配置中选择吞吐量最高且显存低于 8 GiB 的 {selected['jobs']} 作业并发，每作业 {selected['workers']} 个采样进程。每个基准副本独立运行 10 次更新。","",
           "## 逐模型结果","",
           "| 模型 | 种子 | 初始完成率 | 最终完成率 | 最终回报 | 最佳更新 | 最佳完成率 | 最佳回报 | 耗时 h | 最佳 / 最终最大 logit 误差 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        text.append("| {family} | {seed} | {initial:.3f} | {final:.3f} | {final_return:.2f} | {best_update} | {best:.3f} | {best_return:.2f} | {hour:.3f} | {best_error:.2e} / {final_error:.2e} |".format(**r,hour=r["wall_s"]/3600))
    flagged=[r for r in rows if r["final"]<=r["initial"] or r["best_update"]==0 or r["best"]-r["final"]>.03]
    text+=["","## 收敛与异常","",
           f"最终完成率高于初始完成率的模型有 {sum(r['final']>r['initial'] for r in rows)}/27 个。所有模型中最高逐轮平均 KL 为 {max(r['max_kl'] for r in rows):.5f}。下列记录列出最终完成率未超过初始值、最佳出现在初始轮，或终点比最佳低超过 3 个百分点的模型。",""]
    text+=([f"- {r['family']} / {r['seed']}，初始 {r['initial']:.3f}，最佳 {r['best']:.3f}（第 {r['best_update']} 轮），终点 {r['final']:.3f}。" for r in flagged] if flagged else ["全部 27 个模型均未触发上述标记。"])
    destination.write_text("\n".join(text)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("models","benchmark","destination"):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    render(args.models,args.benchmark,args.destination)

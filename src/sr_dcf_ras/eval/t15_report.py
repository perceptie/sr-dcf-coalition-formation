"""Human-readable report derived only from verified raw observations."""
import json
import math
from statistics import median


def fmt(x):
    if x is None:
        return "NA"
    if isinstance(x,int):
        return str(x)
    if not isinstance(x,float):
        return str(x)
    if x==0:
        return "0"
    if abs(x)<.001:
        return f"{x:.3g}"
    return f"{x:.4f}".rstrip("0").rstrip(".")


def md(cols,rows):
    def line(vals):
        return "| "+" | ".join(fmt(v) for v in vals)+" |"
    return [line(cols),line(["---"]*len(cols)),*(line(r) for r in rows),""]


def report(pack,summaries,ci,diffs,receipt):
    control=json.loads((pack/"wireless_controls.json").read_bytes())
    latency=json.loads((pack/"latency.json").read_bytes())
    index={(r["tier"],r["subset"],r["method"]):r for r in summaries}
    ci_idx={(r["tier"],r["subset"],r["method"],r["metric"]):r for r in ci}
    def estimate(t,s,m,k):
        r=ci_idx.get((t,s,m,k))
        return f"{fmt(r['mean'])} [{fmt(r['lo95'])}, {fmt(r['hi95'])}]" if r else "NA"
    def contrasts(t,subset,left,right,metric):
        return next(r for r in diffs if (r["tier"],r["subset"],r["left"],r["right"],r["metric"])==(t,subset,left,right,metric))
    def effect(r):
        return f"{fmt(r['effect'])} [{fmt(r['lo95'])}, {fmt(r['hi95'])}]"
    def core(t,s,labels):
        return md(["设置","独立任务场景","策略运行","C [95% CI]","完成率","TO","N0","Nf","C_occ (机器人·s)","AWT (s)","AWAR","Dist (m)"],
                  ([m,index[t,s,m]["missions"],index[t,s,m]["runs"],estimate(t,s,m,"C"),
                    *(index[t,s,m].get(k) for k in ("rate","TO","N0","Nf","C_occ","AWT","AWAR","Dist"))] for m in labels))
    doc=["# 统一 SR-DCF 模型的 Tier 1–5 评测","",
         f"Completed {sum(r['rows'] for r in receipt['counts'].values()):,} mission-level policy evaluations across all nine model families (three independent training seeds: 730101, 730202, 730303).",
         "",*md(["层","配置与地图、测试种子组合","策略运行次数"],([f"Tier {k}",r["conditions"],r["rows"]] for k,r in receipt["counts"].items())),
         "## 估计量与配对方法","",
         "C 为每场完成数，TO 为组装超时次数，N0 为从未授标任务数，Nf 为已授标但未完成任务数。每行原始记录都满足 C + N0 + Nf = M。C_occ 累加契约占用的机器人秒数。AWT 是已完成任务内成员从首次到达到最后一人到达的平均等待，AWAR 是超额技能供给相对于需求的比例。零完成场景的 AWT、AWAR 无定义。Dist 为全队实际行程。",
         "",
         "先在同一任务场景内取训练种子均值，再在每个测试种子簇内平均该种子对应的地图、窗口或其他重复条件，最后等权平均各簇。95% 区间用 10,000 次簇级百分位 bootstrap。训练种子为固定检查点，区间反映测试场景变异。缺失的条件指标只纳入有观察值的训练种子与任务，配对检验要求两侧均有值。统计表逐行给出分母。无线部分提交比例的合并值为部分提交总次数除以本地决议总次数，风险合并值为 TO 总次数除以契约总数。对这类比率的配对推断另用可定义的任务级比率。",
         "",
         "差值方向为左侧减右侧。双侧精确 Wilcoxon 对绝对差的并列值取平均秩并去零，采用符号排列分布。精确 sign-flip 对同一组非零簇差计算全部符号组合的绝对和尾概率。Holm 分别校正两项检验，族由层、对比类型和指标定义，合并同一层各任务切片与损失档。主比较与核心消融分别校正。风险层另列标定敏感性、系统识别和规划分离比较。簇级符号检验的解释依赖零假设下的符号可交换性。",
         "",
         "## Tier 1　运动学、动态到达与消融","",
         "Suite A 的四张地图与两个窗口、BT/AT、常规 12 项与稀缺 24 项交叉，δ=0.5 s。Suite B 在两张未见地图上使用动态 Bernoulli 到达和释放后 38 s 截止。C1 使用 8 m 视距与通信半径、集中授标、20 项任务。B、C1 的 W=8 s，沿用任务缓冲 1 s。训练地图与未见地图采用同一配置和测试种子配对。"]
    for subset in ("A","A scarce AT","A unseen","A warehouse","A multi_room","A scarce AT unseen","B","B warehouse","B multi_room","C1","C1 p=0.0","C1 p=0.2","C1 p=0.4"):
        doc+=["",f"### {subset}","",*core(1,subset,[k[2] for k in index if k[:2]==(1,subset)])]
    doc+=["### RollingMILP 差距分解","",
          "提前过期仅计截止时刻早于任务终点且未完成的任务。放弃暂存计入已发生移动、随后取消或改投、且未就原目标授标的机器人行程。终点时仍在途的暂存单独保留。表内效应采用 SR-DCF 减 RollingMILP。",
          "",*md(["切片","指标","差值 [95% CI]","Wilcoxon Holm p","sign-flip Holm p"],
                 ([s,k,effect(r),r["wilcoxon_holm"],r["signflip_holm"]]
                 for s in ("A scarce AT","B") for k in ("C","N0","Nf","early_expirations","expired_never_awarded","expired_after_award","abandoned_trips")
                 for r in [contrasts(1,s,"sr_dcf","RollingMILP",k)]))]
    for s in ("A scarce AT","B"):
        a,b=index[1,s,"sr_dcf"],index[1,s,"RollingMILP"]
        gap=b["C"]-a["C"]
        frac=(a["N0"]-b["N0"])/gap if abs(gap)>1e-9 else None
        doc+=[f"{s} 中，RollingMILP 减 SR-DCF 的完成数差为 {fmt(gap)}，相应的 N0 差额占比为 {fmt(100*frac) if frac is not None else 'NA'}%。该比例为工作量恒等式的分解。",""]
    doc+=["## Tier 2　无线协议、遮挡与时钟偏差","",
          "C1-extended 每个损失档有 40 个配对场景，6 m 复测保持 8 m 视距。qf1 和 qf 分别发送一次和至多两次 ACQUIRE。eager-base 使用一次 ACQUIRE、两份独立机器人 COMMIT 加一份信标携带副本，决策上限 0.8 s。matched、MAC 和 NLOS 中的 eager 与 qf 共享 2 次 ACQUIRE、3+1 机器人 COMMIT、站点截止 F 和 1.4 s 决策上限。half_p2p 的入口半径为 R_comm/2。损失和碰撞采用逐接收端的有向信道抽样。NLOS 对实体墙做线段求交，连续的交叠墙段合并为一次穿越。",
          "",
          *md(["切片","策略/协议","场景数","C [95% CI]","TO","空占站点秒/场","部分/本地决议","部分比例","双绑总数","任务分裂总数","墙致丢包总数"],
              ([s,m,r["missions"],estimate(2,s,m,"C"),r["TO"],r.get("zombie_s"),
                 f"{r['total_partial']}/{r['total_decisions']}" if "total_partial" in r else "NA",r.get("pooled_partial_fraction"),
                 r.get("total_double_bookings"),r.get("total_task_splits"),r.get("total_wall_drops")]
               for (t,s,m),r in index.items() if t==2))]
    nlos=[r for (t,s,m),r in index.items() if t==2 and s.startswith("NLOS ") and m=="sr_dcf/qf"]
    doc+=[f"QF-CAS 在 NLOS 的 {sum(r['runs'] for r in nlos)} 次运行中，机器人双绑总数为 {sum(r['total_double_bookings'] for r in nlos)}，任务分裂总数为 {sum(r['total_task_splits'] for r in nlos)}。",
          "","### 匹配重传与偏差守卫","",
          *md(["切片","左 − 右","指标","效应 [95% CI]","Wilcoxon Holm p","sign-flip Holm p"],
              ([r["subset"],r["left"]+" − "+r["right"],r["metric"],effect(r),r["wilcoxon_holm"],r["signflip_holm"]]
               for r in diffs if r["tier"]==2 and r["subset"].startswith(("matched ","clock ")) and r["metric"] in ("C","zombie_s","partial_fraction"))),
          *md(["受控相位","偏差 ms","守卫","旧机器人与新站点持有重叠 ms","新旧机器人重叠 ms","双绑","分裂"],
              ([x["fixture"],x["delta_ms"],x["guarded"],x["observed_overlap_site_vs_old_robot_ms"],x["observed_overlap_new_vs_old_robot_ms"],
                x["double_booking"],x["task_split_pairs"]] for x in control["fixtures"]["clock"]))]
    pos=control["fixtures"]["observer_positive_control"]
    doc+=[f"重复授标、错误 epoch、终端状态、MAC 和重传顺序检查详见 wireless_controls.json。独立合成的观测器正控记录 {pos['double_booking']} 次双绑、{pos['split_pairs']} 对任务分裂。8 组时钟夹具分别记录站点提前重授和机器人绑定区间的重叠。未设站点互斥的 P2P 自然运行中，实际分裂次数见各协议行。",
          "","### 受控握手","",
          f"在 72 个 (k,p,r) 条件中分配 {control['total']:,} 次独立握手，每格 3333 或 3334 次。完整提交概率相对定理 3(a) 的最大绝对误差为 {control['max_abs_full']:.6f}。决议、完整、部分三类概率合计 216 次比较的同时 Hoeffding 界检查结果为 {control['all_cells_in_joint_bound']}。受控试验独立抽取有向 PROPOSE、ACK 和每份 COMMIT，逐次接收位图保存在 controlled_handshakes.csv.gz。",
          "",*md(["k","p","额外重传 r","次数","本地决议","完整","部分","理论完整率","完整率误差"],
             ([x["k"],x["p"],x["retries"],x["trials"],x["decision"],x["full"],x["partial"],x["full_theory"],x["full_error"]] for x in control["cells"]))]
    doc+=["## Tier 3　在线辨识与团队风险门","",
          "每场重置门控状态。静态门分别使用 0.5、1.5、3.5 s。member 按成员首次到达的未删失残差反馈。closed 将在线速度比用于演员输入。team 以名义 ETA 选择暂存目标，并将速度估计与右删失团队残差用于授标。tight 使用 γ=0.05、αmax=0.30，legacy 使用 γ=0.02、αmax=0.50，两者 αmin 均为 0.005。NS-1 在 50 s 后以 40% 的概率触发半速。NS-2 在 30 s 时为两台随机机器人施加持续半速。Strict 任务在首次超时后终止。",
          "",*md(["工况","演员/部署","场景数","C [95% CI]","TO","N0","契约数","合并风险","终点未解契约"],
              ([s,m,r["missions"],estimate(3,s,m,"C"),r["TO"],r["N0"],r["total_contracts"],r.get("pooled_risk"),r["total_horizon_contracts"]]
               for (t,s,m),r in index.items() if t==3)),
          "### NS-2-Strict 系统辨识与分离比较","",
          *md(["观测阶段","C","TO","合并契约风险","检出/故障","检出率","契约前检出","检出延时中位 s","健康误报/健康机器人"],
              ([m,r["C"],r["TO"],r.get("pooled_risk"),f"{r['total_detected']}/{r['total_faults']}",r.get("pooled_recall"),r["total_precontract"],
                r.get("pooled_median_latency_s"),f"{r['total_FP']}/{r['total_healthy']}"] for m in ("sr_dcf/phase1","sr_dcf/phase2","sr_dcf/team-add-0.10-tight")
               for r in [index[3,"NS-2-Strict",m]])),
          "诊断分母为故障或健康机器人暴露。延时统计只含故障后首次达到三次连续低速度比的已检出机器人。契约前检出要求故障发生至检出期间该机器人未参与任何合同。不同演员可能对同一测试机器人产生不同观测。",
          "",*md(["工况","权重","解耦减闭环 C [95% CI]","Wilcoxon Holm p","sign-flip Holm p"],
              ([r["subset"],r["left"].split("/")[0],effect(r),r["wilcoxon_holm"],r["signflip_holm"]] for r in diffs
               if r["tier"]==3 and r["family"]=="separation" and r["metric"]=="C" and r["left"].endswith("/team-add-0.10-tight") and r["right"].endswith("/closed")))]
    doc+=["## Tier 4　工作流与未见 DAG","",
          "每种工作流与重试模式均含 rooms 和 warehouse 各 20 场。chain3、forkjoin 每场 6 组、18 项，chain4、chain5、diamond 每场 4 组，分别为 16、20、16 项。四节点 diamond 使用根节点分叉至两条平行支路，再汇合到同一汇点。永久锁定后代计入因上游失败而无法释放的任务。Soft 保留重试，Strict 在一次超时后终止该任务。",
          "",*md(["拓扑与模式","策略","C [95% CI]","完成组","TO","永久锁定后代"],
              ([s,m,estimate(4,s,m,"C"),r["groups"],r["TO"],r["locked_desc"]] for (t,s,m),r in index.items() if t==4))]
    doc+=["## Tier 5　机器人规模与冻结图时延","",
          "非稀缺 BT 的 (N,M,地图米数,H 秒) 依次为 (8,12,16,120)、(16,24,32,140)、(32,50,32,140)、(64,100,48,160)、(128,200,64,180)。稀缺 AT 的 S2–S4 任务量为 2N，每个规模和重试模式均使用 20 场。四分之一机器人携带稀缺技能，75% 的任务显式要求该技能。各规模通信和视距均为 16 m。",
          "",*md(["规模与模式","策略","场景数","C [95% CI]","完成率","TO","C_occ","Dist","MILP 决策截止次数"],
                 ([s,m,r["missions"],estimate(5,s,m,"C"),r["rate"],r["TO"],r["C_occ"],r["Dist"],r.get("total_MILP_deadline_ticks")] for (t,s,m),r in index.items() if t==5)),
          "### 决策时延","",
          "每张冻结图先预热 6 对，再交替执行 200 对计时。三份相同架构权重轮转 67、67、66 次，各含 110,222 个参数。演员测单机器人本地图前向，RollingMILP 测整队一次决策，含建模及 CBC。使用单线程序列，服务器同期负载、CPU 亲和性、每次测量和前向等价核验见 latency.json。",
          "",*md(["机器人×任务","演员中位/P95/最大 ms","MILP 中位/P95/最大 ms","三权重最大 logit 误差"],
              ([f"{g['n']}×{g['m']}",*[" / ".join(fmt(g["stats"][k][q]) for q in ("median","p95","max")) for k in ("actor_ms","milp_ms")],
                max(c["logit_error"] for c in g["checkpoints"])] for g in latency["graphs"]))]
    doc+=["## 统计明细与复核入口","",
          "raw/tier1.jsonl.gz 至 raw/tier5.jsonl.gz 保存所有策略运行及适用的契约、截止与信道计数。per_training_seed.csv 按权重列示结果，summary.csv 保存合并指标、计数及分母。summary_ci.csv 给出各方法的逐指标 95% 区间。paired.csv 给出全部预定比较的原始和 Holm 调整 p 值、效应、区间、有效配对与检验族大小。verification.json 记录核心、评估脚本、模型和依赖摘要。SHA256SUMS 覆盖交付包内每个数据文件和本报告。",
          "",f"汇总共有 {len(summaries)} 行，逐组区间 {len(ci)} 行，配对推断 {len(diffs)} 行。paired_per_training_seed.csv 另列 {receipt['per_seed_paired_rows']} 个分训练种子的配对结果，各种子内分别进行 Holm 校正。表中 NA 表示指标无定义或不适用。每个已注册学习方法均有全部三份权重的任务级结果。",
          "","<details><summary>全部配对比较及双侧精确 p 值</summary>","",
          *md(["层","切片","指标","左","右","差值 [95% CI]","配对场景/簇","Wilcoxon p / Holm p","sign-flip p / Holm p"],
              ([r["tier"],r["subset"],r["metric"],r["left"],r["right"],effect(r),f"{r['paired_missions']}/{r['clusters']}",
                fmt(r["wilcoxon_p"])+" / "+fmt(r["wilcoxon_holm"]),fmt(r["signflip_p"])+" / "+fmt(r["signflip_holm"])] for r in diffs)),
          "</details>",""]
    slot=doc.index("## 统计明细与复核入口")
    extra=["### 冻结图的配对时延差","",
           "正值表示 MILP 的单次决策耗时较长。每个区间在同一张图的 200 对交替测量上重采样，Holm 族覆盖四张图。该区间刻画当前主机在本次负载下的重复计时变异。",
           "",*md(["机器人×任务","MILP 减演员均值 ms [95% CI]","精确 Wilcoxon Holm p","精确 sign-flip Holm p"],
                 ([f"{r['n']}×{r['m']}",f"{fmt(r['milp_minus_actor_ms'])} [{fmt(r['lo95'])}, {fmt(r['hi95'])}]",
                   r["wilcoxon_holm"],r["signflip_holm"]] for r in receipt["latency_pairs"])),
           "RollingMILP 为每次决策设置候选枚举和求解预算。候选枚举在约 0.30 s 截止，外层计时器在 0.94 s 截止，求解受限时可返回已找到的可行解。因此冻结图时延与求解质量须结合规模任务表阅读。","",
           "## 结果边界与异常",""]
    tight=[r for r in summaries if r["tier"]==3 and r["method"].startswith("sr_dcf/team-") and r["method"].endswith("-tight")]
    missed=[r for r in tight if r["pooled_risk"]>float(r["method"].split("-")[-2])]
    extra+=[f"在加法/乘法与双风险目标的 {len(tight)} 个紧校准工况中，{len(missed)} 个工况的合并合同超时率高于目标。任务在仿真终点仍未结束的合同计入风险分母。summary.csv 同时给出将所有未解合同计为超时的保守上界。",
            "",*md(["超标工况","部署","合并风险","目标"],
                   ([r["subset"],r["method"],r["pooled_risk"],float(r["method"].split("-")[-2])] for r in missed))]
    extra+=["零样本 DAG 完成数对照如下。区间跨零或校正后 p 值较大时，样本无法区分新增 DAG 特征与独立训练产生的变动。","",
            *md(["拓扑和重试模式","SR-DCF 减 no_dag_feat [95% CI]","Wilcoxon Holm p","sign-flip Holm p"],
                ([r["subset"],effect(r),r["wilcoxon_holm"],r["signflip_holm"]] for r in diffs
                 if r["tier"]==4 and r["right"]=="no_dag_feat" and r["metric"]=="C"))]
    extra+=["检查故障感知训练是否改变部署差异时，对同一任务先计算解耦减闭环，再对两种训练权重的差值进行配对。","",
            *md(["工况","故障感知训练减常规训练的部署差值 [95% CI]","Wilcoxon Holm p","sign-flip Holm p"],
                ([r["subset"],effect(r),r["wilcoxon_holm"],r["signflip_holm"]] for r in diffs
                 if r["tier"]==3 and r["left"]=="fault_aware (decoupled - closed)" and r["metric"]=="C"))]
    scale=index[5,"S5 soft","sr_dcf"]
    pcfa=index[5,"S5 soft","PCFARev"]
    milp=index[5,"S5 soft","RollingMILP"]
    hard=contrasts(5,"S4-AT strict","sr_dcf","no_dag_feat","C")
    extra+=[f"在 S5 的每场 200 项任务上，SR-DCF、PCFARev、RollingMILP 分别完成 {fmt(scale['C'])}、{fmt(pcfa['C'])}、{fmt(milp['C'])} 项。在 S4-AT 严格模式，SR-DCF 减 no_dag_feat 的完成数差为 {effect(hard)}，Wilcoxon Holm p={fmt(hard['wilcoxon_holm'])}。这些平坦任务上的差异也包含独立权重训练的变异。",""]
    doc[slot:slot]=extra
    place=doc.index("## Tier 4　工作流与未见 DAG")
    calibration=["### ACI 参数敏感性","",
                 "下表配对改变步长和上界，估计两项参数联合变化的效应。括号为簇级 95% 区间。","",
                 *md(["工况","计分与目标","紧校准减旧校准 C","TO 差","合同风险差","C 的 Wilcoxon Holm p"],
                     ([r["subset"],r["left"],effect(r),
                       effect(contrasts(3,r["subset"],r["left"],r["right"],"TO")),
                       effect(contrasts(3,r["subset"],r["left"],r["right"],"contract_risk")),r["wilcoxon_holm"]]
                      for r in diffs if r["tier"]==3 and r["family"]=="calibration" and r["metric"]=="C"
                      and r["left"].endswith("-tight") and r["right"]==r["left"].replace("-tight","-legacy")))]
    doc[place:place]=calibration
    place=doc.index("## Tier 3　在线辨识与团队风险门")
    errors=[max(abs(r[k+"_error"]) for r in control["cells"]) for k in ("decision","full","partial")]
    doc[place:place]=[f"按本地决议、完整交付、部分交付分别计算，最大绝对误差为 {errors[0]:.6f}、{errors[1]:.6f}、{errors[2]:.6f}。",""]
    place=doc.index("### 匹配重传与偏差守卫")
    fenced=json.loads((pack/"fenced_checks.json").read_bytes())["lifecycle"]
    doc[place:place]=[f"fenced_checks.json 保存 {len(fenced)} 组带守卫的生命周期测试及统一无线模块的测试回执。这些夹具合计 {sum(r['stats']['double_booking'] for r in fenced)} 次双绑、{sum(r['stats']['split_pairs'] for r in fenced)} 对分裂。汇总 C1 扩展套件 8 m 与 6 m 场景的 P2P 策略运行，未设站点互斥时共观察到 {receipt['wireless_invariants']['unfenced_p2p_ext_suite_observed_splits']} 对任务分裂。",""]
    place=doc.index("## 估计量与配对方法")
    doc[place:place]=["套件 A、B、C1 的测试种子分别为 4001–4020、5001–5030、6001–6020。故障测试使用 7001–7020（NS 工况使用前 15 个），DAG 使用 98001–98020，规模测试使用 8001–8010。每个种子在指定地图上重复出现。表中 sr_dcf 为完整统一演员，hetero_mrta 为 HeteroMRTAAdapt，no_* 为同一训练课程上的独立消融，fault_aware 为故障感知训练权重。",""]
    (pack/"tiers_1_5_report.md").write_text("\n".join(doc))


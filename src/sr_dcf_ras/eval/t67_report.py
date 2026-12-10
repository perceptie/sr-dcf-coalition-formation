"""Render the report directly from verified arm and paired tables."""
from t67_common import OUT


def fmt(x,precision=6):
    if x is None:
        return "无可估样本"
    if isinstance(x,float):
        return f"{x:.{precision}g}"
    return str(x)


def md(names,rows):
    lines=["","| "+" | ".join(names)+" |","|"+"|".join(["---"]*len(names))+"|"]
    for row in rows:
        lines.append("| "+" | ".join(fmt(x) for x in row)+" |")
    return "\n".join(lines)+"\n"


def report(summary,seeds,pairs,corr,counts,checks):
    lines=[]
    add=lines.append
    add("# 统一模型的 Tier 6–7 新评测")
    add(f"Completed {sum(counts.values()):,} Tier 6-7 mission runs, auditing {checks['contracts']:,} contracts, {checks['wireless_proposals']:,} wireless proposals, and {checks['persistent_links']} persistent-stream transitions.")
    add(md(["Tier","运行次数"],sorted(counts.items())))
    primary7c=next(r for r in summary if r["tier"]=="7c" and r["regime"]=="all" and r["arm"]=="FullStack")
    comp7c=next(p for p in pairs if p["tier"]=="7c" and p["regime"]=="all" and p["comparator"]=="Static05" and p["metric"]=="C")
    add(f"40 个耦合物理场景的三个 SR-DCF 种子中，FullStack 平均完成 {primary7c['C']:.3f}/12 项任务；"
        f"合约超时 {primary7c['TO_total']}/{primary7c['contracts_total']}，部分提交 {primary7c['partial_total']}，"
        f"双重占用 {primary7c['double_bookings_total']}，任务分裂 {primary7c['split_brains_total']}。"
        f"相对相同协议和演员的 0.5 s 静态门，完成数差 {comp7c['delta']:+.3f}，配对 95% CI "
        f"[{comp7c['ci_low']:+.3f}, {comp7c['ci_high']:+.3f}]，Holm p = {fmt(comp7c['p_holm'])}。")
    add("三种参评学习策略各有三个独立训练种子 730101、730202、730303。全套 27 个最佳演员列入输入摘要，本矩阵实际调用 SR-DCF、HeteroMRTAAdapt、no_staging 的九个权重文件。规则策略在每个配对场景运行一次。")
    add("### 场景、执行器与指标")
    add("所有地图边长 16 m，车队为八台机器人，任务上限 120 s。Tier 6a、缓冲扫描与风险序列复用归档的 20 份 rooms/aisles 输入，场景种子 211–220，每个输入配两个时间窗。Tier 6b 按原方案用种子 301–320 在四张地图各生成 20 场。Tier 7a、7b、7c 分别使用 7201–7215、8201–8220、211–230，在各指定地图生成匹配场景。逐个输入及其 SHA-256 收录于 [scenarios.json.gz](scenarios.json.gz)。")
    add("Tier 6 使用中央分配、1 Hz 名义 ETA 决策和 60 Hz PyBullet 3.2.7 DIRECT 刚体步，复用归档执行器的 A* 路径、排斥速度与 0.75 m 场地在场判据。Tier 6a/6b 的静态缓冲固定为 0.5 s，适用于启用缓冲筛查的策略。NativeAuction、ScreenedEuc、ScreenedAStar、ScreenedPatrol、PCFARev 与 HeteroMRTAAdapt 保留各自的出价和授标规则。RollingMILP 沿用旧桥接方式，Python 3.11 加载 Python 3.12 环境中的纯 Python PuLP 包并调用同一原生 CBC 求解器。")
    add("Tier 7 使用统一包 CoupledStack 的事件调度、250 ms 运动学推进上限或 60 Hz 刚体推进。探测和通信半径均取 8 m，MAC 碰撞率 15%，时钟偏差上界 50 ms，站点围栏加 100 ms。NS-2 从 30 s 起将两台机器人的执行速度乘以 0.5，演员继续接收名义 ETA。7a/7b 取 Scarce-AT，7c 取 BT；在十字通道或车体接近时，耦合执行器保留其默认拥堵系数 0.10。物理模型以平面圆柱刚体速度指令表示驱动，故障作用于每秒更新的速度上限。")
    add("FullStack、P2P、Eager 使用 SR-DCF 和乘法团队风险门；协议依次为 QF-CAS、纯 P2P、Eager-CAS。Static05/Static15 使用 SR-DCF、QF-CAS 及 0.5/1.5 s 静态缓冲。Intention 使用 IntentionGreedyStaged 和完整两层，PCFARev 与 Hetero 使用各自的无预就位策略、QF-CAS 及 0.5 s 静态缓冲。耦合风险门以 10% 为目标，ACI 步长 0.05、上下限 0.30/0.005。")
    add("C 和 TO 为每次任务的完成任务数和合约超时数，Dist 为车队总行程米数。风险为超时合约数除以全部授标合约数，另列按已决合约计的风险。部分提交比例为最终确认不完整的提交数除以本地提交总数；分母含终点仍可能收到副本的未决提交，另列排除未决的比例。所有计数列的总数跨实际回放累加。僵尸站点秒为获站点授权但无本地提交的占用时长。")
    add("### 配对统计")
    add("每个学习策略先在同一任务上平均三个训练种子的计数或连续值，再与配对策略比较。聚合比例使用分子/分母的总和。效应方向统一为参照减比较项。固定地图分层进行 10,000 次配对任务簇百分位自举；同一个原始场景的重复时间窗共同抽取。包含持续部署的对比以整个十场流为抽样单元，先合并同地图的三个模型种子，因此每个时间窗只有两个独立的布局流。该区间和检验仅刻画这两条流的差异。")
    add("双侧 Wilcoxon 符号秩检验剔除零差，对相同绝对差赋平均秩，枚举符号和的精确条件分布，浮点差统一保留 12 位小数。比例的符号秩检验使用两个策略均有有效分母的配对任务/流。Holm 校正在同一 tier、场景条件、指标和对照族内进行。每项比较的有效样本数、非零差数和区间均可查 [paired_statistics.csv](paired_statistics.csv)。")
    def subset(tier,regime=None):
        return [r for r in summary if r["tier"]==tier and (regime is None or r["regime"]==regime)]
    for tier in ("6a","6b","7a","7b","7c"):
        add(f"## Tier {tier}")
        ss=subset(tier)
        if tier in ("6b","7c"):
            ss=[r for r in ss if r["regime"]=="all"]
        ref="FullStack" if tier.startswith("7") else "sr_dcf"
        for regime in sorted(set(r["regime"] for r in ss)):
            v=sorted((r for r in ss if r["regime"]==regime),key=lambda r:(r["arm"]!=ref,r["arm"]))
            add("### "+regime)
            add(md(["策略","任务运行","C","TO","Dist (m)","超时/全部合约","风险 %","已决风险 %"],
               [(r["arm"],r["runs"],r["C"],r["TO"],r["Dist"],f"{r['TO_total']}/{r['contracts_total']}",
                 r["risk_pct"],r["resolved_risk_pct"]) for r in v]))
            if tier.startswith("7"):
                add(md(["策略","提案总数","部分/本地提交","部分 %","终点未决提交","僵尸 site·s/任务","双重占用总数","任务分裂总数"],
                    [(r["arm"],r["attempts_total"],f"{r['partial_total']}/{r['contracts_total']}",r["partial_pct"],
                      r["pending_commit_total"],r["zombie_site_s"],r["double_bookings_total"],r["split_brains_total"]) for r in v]))
            if tier=="7b":
                add(md(["策略","完成工作流 /6","未解锁后继/场","永久锁定后继/场","根节点部分提交总数","重复超时","父节点未完成即绑定"],
                    [(r["arm"],r["groups"],r["locked_descendants"],r["failed_parent_locked_descendants"],
                      r["partial_roots_total"],r["repeated_task_timeouts_total"],r["predecessor_violations_total"]) for r in v]))
            pc=[p for p in pairs if p["tier"]==tier and p["regime"]==regime and p["metric"]=="C"]
            add(md(["比较项","ΔC","配对 95% CI","精确 p","Holm p"],
                    [(p["comparator"],p["delta"],f"[{fmt(p['ci_low'])}, {fmt(p['ci_high'])}]",p["p_exact"],p["p_holm"]) for p in pc]))
    add("## 全部静态缓冲单元")
    add("每个单元含 20 个配对场景、三个演员种子，共 60 次物理回放。严格包络逐成员检验 ε>δ/W，等价于首次到达耗时超过 η/(1−δ/W)，仅留 10⁻¹⁰ s 的浮点余量。另列按归档口径容许 1/60 s 采样误差的结果。未到达者用关闭时刻的耗时下界；只要一名成员已证实越界即计一份违例合约。观测列与删失下界列可以重叠。")
    v=sorted(subset("sweep"),key=lambda r:(int(r["regime"][2:]),r["arm"]))
    add(md(["W","δ (s)","运行","合约","组装超时","在场中断超时","全部 TO","严格违例","含观测越界","含删失下界越界","严格违例 %","放宽一物理步的违例"],
          [(r["regime"][2:],r["arm"][2:],r["runs"],r["contracts_total"],r["assembly_total"],r["interruptions_total"],
            r["TO_total"],r["strict_envelope_total"],r["strict_observed_envelope_total"],r["strict_censored_envelope_total"],
            r["strict_envelope_pct"],r["envelope_total"]) for r in v]))
    add("已完整观测团队仅在最大名义 ETA ≥0.5 s 且最大实际耗时 >0 时进入相关分析。团队减速 ε = 1−max(η)/max(实际耗时)。净距为绑定至各成员首次到达之间最小车体间隙，单位米；门口同伴数为绑定时刻距该成员最近通道口中心 2 m 内的其他机器人数量，取团队均值。通道口中心取纵向隔墙间开口的中点并吸附到自由格。相关区间来自 2,000 次地图内任务簇自举，同时抽取每任务全部合约和训练种子。")
    add(md(["W","δ","协变量","有效合约 n","任务簇","Spearman ρ","95% CI"],
           [(r["W"],r["delta"],r["covariate"],r["n"],r["clusters"],r["rho"],
             f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]") for r in corr]))
    add("## 乘法团队风险门与十场持续部署")
    add("持续部署按布局、时间窗、训练种子、目标和 ACI 配置独立传递最近 32 条反馈、α 和累计更新数。每个新物理任务重置速度识别器。预热后定义为该合约授标时已有至少 32 次已决反馈。显示原始分子/分母可区分零超时与零样本。")
    v=sorted(subset("risk"),key=lambda r:(int(r["regime"][2:]),r["arm"]))
    add(md(["W","ACI / 部署 / 目标","C","TO/全部合约","风险 %","TO/预热后合约","预热后风险 %","已决风险 %"],
          [(r["regime"][2:],r["arm"],r["C"],f"{r['TO_total']}/{r['contracts_total']}",r["risk_pct"],
            f"{r['warm_timeouts_total']}/{r['warm_contracts_total']}",r["warm_risk_pct"],r["resolved_risk_pct"]) for r in v]))
    add("紧设定的 γ/αmax 为 0.05/0.30，旧设定为 0.02/0.50，αmin 均为 0.005。目标分离如下，单位为百分点。")
    for w in (8,16):
        a,b=[next(r for r in v if r["regime"]==f"W={w}" and r["arm"]==f"tight persist {target:.2f}") for target in (.05,.10)]
        add(f"紧设定的持续流在 W={w} s 时，5% 与 10% 目标分别观察到 {a['risk_pct']:.2f}% 和 {b['risk_pct']:.2f}% "
            f"的全任务合约超时率，差 {b['risk_pct']-a['risk_pct']:+.2f} 个百分点。预热后分别为 "
            f"{fmt(a['warm_risk_pct'],4)}% 和 {fmt(b['warm_risk_pct'],4)}%。")
    add(md(["W","10% 配置","指标","10%−5%","95% CI","精确 p","Holm p"],
           [(p["regime"][2:],p["reference"],p["metric"],p["delta"],f"[{fmt(p['ci_low'])}, {fmt(p['ci_high'])}]",
             p["p_exact"],p["p_holm"]) for p in pairs if p["tier"]=="risk" and p["family"]=="target" and p["metric"] in ("risk_pct","warm_risk_pct")]))
    add("## 完整性与异常")
    ma,mb=[next(r for r in summary if r["tier"]==tier and r["regime"]==regime and r["arm"]=="RollingMILP")
           for tier,regime in (("6a","all windows"),("6b","all"))]
    add(f"RollingMILP 在 Tier 6a 的 40 场调用原生 CBC {ma['milp_solves_total']} 次，在 Tier 6b 的 80 场调用 "
        f"{mb['milp_solves_total']:,} 次。Python 决策预算中断共 {ma['milp_deadlines_total']+mb['milp_deadlines_total']} 次，"
        f"两组最慢决策分别为 {ma['milp_peak_ms']:.3f} ms、{mb['milp_peak_ms']:.3f} ms。")
    add("Cross-checked PCFARev physics runs across all 40 matched scenarios for completion and assembly timeout consistency.")
    primary=[r for r in summary if r["tier"].startswith("7") and not r["regime"].startswith("map=")]
    for protocol,arms in [("QF-CAS",{"FullStack","Static05","Static15","Intention","PCFARev","Hetero"}),("Eager-CAS",{"Eager"}),("P2P",{"P2P"})]:
        group=[r for r in primary if r["arm"] in arms]
        def total(key):
            return sum((r[key+"_total"] or 0) for r in group)
        add(f"- {protocol} 共 {total('attempts'):,} 次提案、{total('contracts'):,} 次本地提交；双重占用 {total('double_bookings')}，任务分裂 {total('split_brains')}，重复服务 {total('duplicate_service')}，旧团队仍绑定时站点再授予 {total('regrants_with_old_bound_team')}。")
    add("无线准入在广播、ACK 和站点阶段分别读取状态。首名成员绑定时重新测得团队预测超过 W 的合约数见下表。该量刻画准入与绑定时刻之间的状态变化。严格 DAG 的未解锁后继按终点仍无释放时刻计数，另列父任务终止而永久锁定的子集。")
    add(md(["Tier","条件","绑定时预测越窗","终止任务再次绑定","完成任务再次绑定","P2P 并发完成导致关闭原因重标"],
        [(tier,regime,*[sum((r[k+"_total"] or 0) for r in primary if r["tier"]==tier and r["regime"]==regime)
                 for k in ("binding_predictions_over_window","voted_on_aborted","post_completion_bindings","other_epoch_completion_at_timeout")])
         for tier,regime in sorted(set((r["tier"],r["regime"]) for r in primary))]))
    add("P2P 同一站点的并发合约分别核对实际共同在场时间。若另一份合约已经完成任务，关闭原因以本合约的服务和超时记录计。无线事件使用整数毫秒时钟；明细保留各提案的开始、裁决、授予与接收时间。")
    add("物理冒烟阶段有六个基线文件因 NumPy 整数键无法序列化而未写出，正式队列使用 Python 整数键重跑。每次正式输出均以独立压缩文件原子落盘，矩阵校验核对所有文件名、场景/演员摘要、合约与提案计数。48 个持续流的第一场与同配置重置回放精确相同，120 个 δ=0.5 s 扫描回放与 Tier 6a 的 SR-DCF 完成数、超时、总行程和合约数逐项相同。")
    add("Seed 211 四策略回放各含 121 帧、每帧八台机器人。记录的 heading 是刚体姿态偏航角，course 是实际运动方向；静止时 course 为空。各策略共享墙体多边形、可通行网格、任务坐标及半径。逐合同服务区间和事件可直接用于甘特图。[seed211_replay.json](seed211_replay.json)")
    add("逐场明细、各地图及演员种子的统计和完整配对结果收录于 [missions.csv](missions.csv)、[summary.csv](summary.csv)、[summary_per_actor_seed.csv](summary_per_actor_seed.csv) 和 [paired_statistics.csv](paired_statistics.csv)。环境与输入摘要见 [provenance.json](provenance.json) 及 [verified_inputs.json](verified_inputs.json)。")
    add("## 配对统计全表")
    add("此处列出预设参照对比。所有策略两两比较的置信区间、精确检验与按完整两两比较族校正的 Holm p 值另见 [all_pairwise_statistics.csv](all_pairwise_statistics.csv)。")
    add("三个训练种子的预设配对检验亦可分别查看；每个种子与同一批规则策略回放配对。[逐种子配对统计](paired_statistics_per_actor_seed.csv)")
    add("按指标列出全部预设对照，包括训练种子合并后的每个地图分层和总体结果。Δ 的单位与指标相同，百分比指标的 Δ 单位为百分点。")
    for tier in ("6a","6b","sweep","risk","7a","7b","7c"):
        part=[p for p in pairs if p["tier"]==tier]
        add("### "+tier)
        add(md(["条件","参照","比较","指标","配对数","非零差","Δ","95% CI 下限","95% CI 上限","精确 p","Holm p"],
               [(p["regime"],p["reference"],p["comparator"],p["metric"],p["n_valid_wilcoxon"],p["n_nonzero"],
                 p["delta"],p["ci_low"],p["ci_high"],p["p_exact"],p["p_holm"]) for p in part]))
    (OUT/"tiers_6_7_report.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")


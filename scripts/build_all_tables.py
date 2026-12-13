"""Rebuild all seven main tables and five supplementary tables from released records."""
from decimal import Decimal, ROUND_HALF_UP
from records import OUTPUT, LOCAL, a, b, frame, ROOT
import pandas as pd

dest = OUTPUT / ("source/tables" if LOCAL else "tables")
dest.mkdir(parents=True, exist_ok=True)
def fmt(x, n=2):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP))

def store(name, caption, cols, rows, note="", supp=False, single=False):
    env = "table" if supp or single else "table*"
    width = r"\linewidth"
    text = [r"\begin{"+env+("}[!ht]" if supp else "}[!t]"),r"\centering",r"\caption{"+caption+r"}\label{tab:"+name+"}",
            r"\footnotesize\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{1.09}",
            r"\begin{tabular*}{"+width+r"}{@{\extracolsep{\fill}}"+cols+r"@{}}",r"\toprule"]
    for row in rows:
        text.append(row if isinstance(row,str) and row.startswith("\\") else " & ".join(row)+r" \\")
    text.extend([r"\bottomrule",r"\end{tabular*}"])
    if note:
        text.append(r"\par\smallskip\begin{minipage}{\linewidth}\footnotesize "+note+r"\end{minipage}")
    text.append(r"\end{"+env+"}")
    (dest/(name+".tex")).write_text("\n".join(text)+"\n",encoding="utf8")

sep = r"\midrule"
store("design",r"Experimental design and units of comparison. Tier identifiers link each contrast to the mission archive.", "lllrll",[
 ["Tier","Principal variation","Motion and award",r"$W$ (s)","Jobs per mission","Paired units"],sep,
 ["1A","Staging, workload, skill demand","Kinematic, ideal","8, 16","12 or 24","20 seeds"],
 ["1B, 1C1","Dynamic arrivals, local information","Kinematic, ideal","8","24, 20","30, 20 seeds"],
 ["2","Message order, loss and clock offset","Kinematic, radio","8","20","20 seeds"],
 ["3","Speed faults and feedback","Kinematic, ideal","8","20","15 or 20 seeds"],
 ["4","Precedence and retry limit","Kinematic, ideal","8","16, 18 or 20","20 seeds"],
 ["5","Fleet, map and horizon","Kinematic, ideal","8","12 to 200","10 seeds"],sep,
 ["6a, 6b","Contact and route geometry","Rigid body, ideal","8 or 16, 8","12, 16","10, 20 seeds"],
 ["6, sweep","Static margin","Rigid body, ideal","8, 16","12","10 seeds"],
 ["6, streams","Reset or retain gate state","Rigid body, ideal","8, 16",r"$12$ per mission","2 layouts"],
 ["7a, 7b","Joint faults and loss, flat or ordered","Kinematic, radio","8","20, 18","15, 20 seeds"],
 ["7c","Joint faults, loss and contact","Rigid body, radio","8","12","20 seeds"]],
 "Ideal awards bind all members simultaneously. Each seed block keeps all layouts together. One scene is a layout--seed pair. The stream experiment follows ten missions per layout and checkpoint. Counts apply within a condition and exclude checkpoint replication.")
methods = [("ScreenedAStar","Route screen"),("ScreenedEuc","Straight-line screen"),("ScreenedPatrol","Patrol"),
           ("NativeAuction","Immediate auction"),("PCFARev","PCFARev"),("hetero_mrta","HeteroMRTA adaptation"),
           ("RollingMILP","Rolling MILP"),("GreedyStaged","Greedy staging"),("IntentionGreedyStaged","Intention heuristic"),
           ("sr_dcf",r"\textbf{SR-DCF}"),("no_staging","Masked approach"),("no_gate","No arrival gate"),
           ("no_intention","No intentions"),("no_revision","No revision"),("no_edge","No edge features")]
suites = ["A","A scarce AT","B","C1"]
rows = [[r"Policy",*[r"\multicolumn{3}{c}{"+n+"}" for n in ["A (640)","Scarce AT (160)","B (60)","C1 (120)"]]],
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
        [""]+["$C$","TO","m"]*4,sep]
for k,title in methods:
    row=[title]
    if k in ["GreedyStaged","no_staging"]: rows.append(sep)
    for suite in suites:
        if (1,suite,k) not in a.index:
            assert (suite,k)==("C1","RollingMILP")
            row+=["---"]*3
        else:
            r=a.loc[1,suite,k]
            assert abs(r.C+r.N0+r.Nf-{"A":18,"A scarce AT":24,"B":24,"C1":20}[suite])<1e-6
            # Recover the exact integer numerators before rounding a mean count.
            runs=int(r.runs)
            total_c=round(r.C*runs)
            assert abs(r.C*runs-total_c)<1e-7 and abs(r.TO*runs-r.total_TO)<1e-7
            row += [fmt(Decimal(total_c)/runs),fmt(Decimal(int(r.total_TO))/runs),fmt(r.Dist,1)]
    rows.append(row)
store("kinematic",r"Kinematic results per mission. Each block reports completions ($C$), assembly timeouts (TO) and total fleet travel (m). Parentheses give condition counts before checkpoint replication. Scarce AT is a subset of A.","l"+"rrr"*4,rows,
 "A averages 18 jobs, scarce AT and B have 24, and C1 has 20. The last five rows are separately trained variants. A dash marks an unevaluated combination.")
rows=[["Source of displacement","Detected","Before binding","False alarms","Median delay (s)","$C$","TO"],sep]
for key,title in [("phase1","Staging only"),("phase2","Bound only"),("team-add-0.10-tight","Both")]:
    r=a.loc[3,"NS-2-Strict","sr_dcf/"+key]
    rows.append([title,*[fmt(r[c],0)+"/"+fmt(r[d],0) for c,d in (("total_detected","total_faults"),("total_precontract","total_faults"),("total_FP","total_healthy"))],fmt(r.pooled_median_latency_s,0),fmt(r.C),fmt(r.TO)])
store("speed",r"Speed detection with one attempt and $W=8$\,s (NS-2-Strict). At 30\,s two robots slow to half speed. Each robot counts once per run across 30 scenes and three checkpoints. Before binding means no time spent bound between onset and detection. Delay refers to detected faults. The additive gate targets 10\%.","lrrrrrr",rows)
rows=[["Policy"]+[r"\multicolumn{3}{c}{"+s+"}" for s in [r"6a, 8\,s (12 tasks)",r"6a, 16\,s (12 tasks)",r"6b, 8\,s (16 tasks)"]],
      r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",[""]+[r"$C$",r"Risk (\%)","m"]*3,sep]
for k,title in methods:
    if ("6a","W=8",k) not in b.index: continue
    row=[title]
    for tier,reg in [("6a","W=8"),("6a","W=16"),("6b","all")]:
        if (tier,reg,k) not in b.index:
            row+=["---"]*3
        else:
            r=b.loc[tier,reg,k]
            row += [fmt(r.C),fmt(r.risk_pct),fmt(r.Dist,1)]
    rows.append(row)
store("contact",r"Transfer to rigid-body simulation without retraining. The two windows in 6a use the same scenarios. Risk pools timeouts over contracts. Distance is total fleet travel per mission in metres. Dashes indicate unevaluated conditions.","l"+"rrr"*3,rows)
rows=[["Policy",r"\multicolumn{2}{c}{7a, 40\% loss}",r"\multicolumn{2}{c}{7b, join}",r"\multicolumn{5}{c}{7c, rigid body}"],
      r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-10}",
      ["",r"$C$","Risk",r"$C$","Unopened at $H$",r"$C$","TO / contracts","Risk","Partial","Splits"],sep]
for arm,title in [("FullStack",r"\textbf{Full system}"),("Eager","Site first"),("P2P","Peer only"),("Static05","Fixed 0.5 s"),("Static15","Fixed 1.5 s"),("Intention","Intention heuristic"),("Hetero","Hetero + fixed"),("PCFARev","PCFARev + fixed")]:
    row=[title]
    r=b.loc["7a","loss=0.4",arm]
    row.extend([fmt(r.C),fmt(r.risk_pct)])
    if arm!="Static15":
        r=b.loc["7b","join",arm]
        row.extend([fmt(r.C),fmt(r.locked_descendants)])
    else: row+=["---"]*2
    if arm!="PCFARev":
        r=b.loc["7c","all",arm]
        row.extend([fmt(r.C),f"{r.TO_total:.0f} / {r.contracts_total:.0f}",fmt(r.risk_pct),fmt(r.partial_total,0),fmt(r.split_brains_total,0)])
    else: row+=["---"]*5
    rows.append(row)
store("combined",r"Joint disturbances. Risk is the percentage of contracts that time out. Unopened counts descendants still locked at the horizon, including those with unfinished parents. Partial deliveries and conflicting task claims (splits) are arm totals.","l"+"r"*9,rows,
 r"The 7c totals cover 120 runs per learned arm and 40 for the intention heuristic. Fixed gates use nominal travel and a constant margin. The HeteroMRTA and PCFARev adaptations use 0.5\,s. The full system uses the relative score with a 10\% target.")

audit = frame(OUTPUT / "analysis/binding.csv" if LOCAL else ROOT / "data/tiers_6_7/binding.csv")
assert len(audit)==1375 and audit.timeout.sum()==62 and audit.truncated.sum()==8
outliers = audit[audit.over_window == 1]
assert len(outliers)==8 and outliers.timeout.sum()==1
rows=[["Layout","Scene","Actor","Task","Proposal","Bind","Prediction","End","Outcome"],sep]
for r in outliers.itertuples():
    rows.append([r.layout,str(r.seed),str(r.actor_seed),str(r.task),fmt(r.proposal_s,1),fmt(r.bind_s,1),
                 fmt(r.max_prediction_s),fmt(r.end_s),"Timeout" if r.timeout else "Completed"])
store("binding",r"All eight first-binding predictions above the 8\,s window for the full system in 7c. Time columns are in seconds. Prediction is the maximum predicted duration over members. Proposal, bind and end are mission timestamps.","lrrrrrrrl",rows,supp=True)

folder=OUTPUT/"analysis"
def signed(v,places=2):
    text=fmt(v,places)
    if Decimal(text)==0:
        return "$"+text.lstrip("-")+"$"
    return "$"+("+" if v>0 else "")+text+"$"

def interval(r,places=2):
    return signed(r.estimate,places)[:-1]+r"\;["+fmt(r.lo,places)+", "+fmt(r.hi,places)+r"]$"

results=frame(folder/"approach.csv").set_index(["window","contrast","outcome"]).sort_index()
rows=[["Outcome per mission",r"$W=8$\,s",r"$W=16$\,s","Difference across windows"],sep]
for label,key,n in [("Completed","C",2),("Never awarded","N0",2),("Awarded, unfinished","Nf",3),
                    ("Timeouts","TO",2),("Unbound travel (m)","free",1),("Bound travel (m)","bound",1),
                    ("Total travel (m)","D",1),("Reserved time (robot-s)","occupied",1)]:
    if key=="free": rows.append(sep)
    rows.append([label]+[interval(results.loc[w,contrast,key],n) for w,contrast in
                         (("8","gain"),("16","gain"),("8-16","difference"))])
store("decomposition",r"Effect of allowing an approach before admission in A. Each entry is SR-DCF minus the masked policy with a paired 95\% interval. The final column subtracts the long-window contrast from the short-window contrast. The comparisons by window are exploratory.","lrrr",rows)

outcomes=["first","recovered","unfinished","unbound"]
labels=["First","Retry",r"$N_f$",r"$N_0$"]
task=frame(folder/"paired_tasks.csv")
assert len(task)==1440 and not task.duplicated(["layout","seed","actor_seed","task"]).any()
mat=pd.crosstab(task.Static05,task.FullStack).loc[outcomes,outcomes]
rows=[[r"\multicolumn{1}{l}{Fixed}",r"\multicolumn{4}{c}{Adaptive admission}",""],r"\cmidrule(lr){2-5}",
      [r"0.5\,s",*labels,"Total"],sep]
for title,(_,line) in zip(labels,mat.iterrows()):
    rows.append([title,*map(str,line),str(line.sum())])
rows+=[sep,["Total",*map(str,mat.sum()),str(mat.sum().sum())]]
store("flow",r"Matched jobs in 7c. First and Retry indicate completion on the first or a later contract. $N_f$ counts jobs unfinished after binding and $N_0$ jobs never awarded. Each job appears once per checkpoint.","lrrrrr",rows,single=True)

rows=[["Demand","Jobs",r"$W$ (s)",r"$\Delta C$ [95\% CI]",r"$\Delta N_0$",r"$\Delta N_f$",r"$\Delta$ TO",r"$\Delta D$ (m)",r"$\Delta D_{\mathrm{free}}$ (m)"],sep]
for count in [12,24]:
    for mode in ["BT","AT"]:
        for w in ["8","16"]:
            cell=results.loc[(w,mode+str(count)),:]
            rows.append([mode,str(count),w,interval(cell.loc["C"])]+
                        [signed(cell.loc[k].estimate,1 if k in ("free","D") else 2) for k in ["N0","Nf","TO","D","free"]])
    if count==12: rows.append(sep)
store("loads",r"Suite A by skill demand, load and window. Differences subtract the masked policy from SR-DCF. Each row averages four maps and three checkpoints within each of 20 test seeds. The 24-job conditions also change skill availability. $D_{\mathrm{free}}$ is distance travelled while unbound.","lrrlrrrrr",rows,supp=True)

access=frame(folder/"access.csv")
first=access[access.feasible>=0]
assert len(access)==2880 and len(first)==960
rows=[[r"$W$ (s)","Pass at release","Jobs","Policy","Instances","Awarded","First","Retry","Completed"],sep]
for w in [8,16]:
    if w==16: rows.append(sep)
    for test in [0,1]:
        for arm,title in [("no_staging","Masked"),("sr_dcf","SR-DCF")]:
            sel=first[(first.W==w)&(first.feasible==test)&(first.arm==arm)]
            distinct=len(sel.drop_duplicates(["layout","seed","task"]))
            assert distinct*3==len(sel)
            f=sel["first"].sum()
            c=sel.completed.sum()
            rows.append([str(w),["No","Yes"][test],str(distinct),title,str(len(sel)),str(sel.awarded.sum()),str(f),str(c-f),str(c)])
wide=access.pivot(index=["layout","seed","actor_seed","task"],columns=["arm","W"],values=["awarded","completed","first"])
lost=wide[wide["awarded","no_staging",8]==0]
hist=pd.crosstab(lost["completed","sr_dcf",8],lost["completed","no_staging",16])
assert len(lost)==hist.to_numpy().sum()
note=(r"Across all waves the masked policy leaves "+str(len(lost))+r" of "+str(len(wide))+r" instances unawarded at 8\,s. Of these, "+
      str(hist.loc[1,1])+r" finish both under SR-DCF at 8\,s and under the masked policy at 16\,s, "+
      str(hist.loc[1,0])+r" only under the former, "+str(hist.loc[0,1])+r" only under the latter and "+
      str(hist.loc[0,0])+r" under neither. Under SR-DCF at 8\,s, "+str(int(lost["first","sr_dcf",8].sum()))+r" finish on the first contract.")
store("access",r"Initial route feasibility and subsequent service in 6a. Among all teams satisfying skill and size requirements, at least one must fit within $W-0.5$\,s to pass. Each of the 80 first-wave jobs contributes three checkpoint instances per policy and window. Retry counts jobs completed after a failed attempt.","rcrlrrrrr",rows,note,supp=True)

log=frame(folder/"projection.csv")
assert len(log)==480
rows=[["Target",r"$W$ (s)","Update","TO / all","Settled","Clips (low/high)","Endpoint","Projection","Settled risk"],sep]
for (target,w,cal),g in log.groupby(["target","W","calibration"]):
    assert len(g)==60
    m=g.sum(numeric_only=True)
    n=int(m.settled)
    assert abs(m.timeouts/n-target-(m.endpoint+m.projection)/n)<1e-10
    rows.append([fmt(100*target,0)+r"\%",str(w),cal,f"{int(m.timeouts)} / {int(m.contracts)}",str(n),
                 f"{int(m.lower_hits)} / {int(m.upper_hits)}",signed(100*m.endpoint/n,3),signed(100*m.projection/n,3),
                 fmt(100*m.timeouts/n,3)+r"\%"])
store("streams",r"Accounting for the deviation from the target over six persistent streams per row. Legacy (L) and tight (T) use $(\gamma,\alpha_{\max})=(0.02,0.50)$ and $(0.05,0.30)$. Clips count projections at the two bounds. Endpoint and projection contributions are percentage points per settled contract. Horizon cuts enter all contracts but leave the update unchanged.","lrlrrrrrr",rows,supp=True)

totals=frame(folder/"fates.csv").groupby("arm").sum(numeric_only=True)
assert totals.loc["FullStack",outcomes].tolist()==mat.sum().tolist()
assert totals.loc["Static05",outcomes].tolist()==mat.sum(axis=1).tolist()
effects=frame(folder/"fate_intervals.csv").set_index(["comparator","outcome"])
rows=[["Outcome","Adaptive",r"0.5\,s",r"1.5\,s",r"vs.\ 0.5\,s [95\% CI]",r"vs.\ 1.5\,s [95\% CI]"],sep]
for key,label in zip(outcomes+["C","timeouts","contracts"],["First contract","After a retry","Awarded, unfinished","Never awarded","All completions","Timeouts","Contracts"]):
    if key=="C": rows.append(sep)
    rows.append([label]+[str(int(totals.loc[arm,key])) for arm in ("FullStack","Static05","Static15")]+
                [interval(effects.loc[arm,key]) for arm in ("Static05","Static15")])
rows.append(sep)
for key,label in [("bound_s","Bound time (robot-s)"),("timeout_s","On timeouts (robot-s)"),("Dist","Fleet travel (m)")]:
    rows.append([label]+[fmt(totals.loc[arm,key]/120) for arm in ("FullStack","Static05","Static15")]+
                [interval(effects.loc[arm,key]) for arm in ("Static05","Static15")])
store("fates",r"Outcomes and use of the fleet in 7c. The first three numeric columns give totals over 120 missions per policy for the counts and per-mission means for the last three rows. The final columns give differences per mission, adaptive minus fixed. Intervals resample 20 seeds, keeping both layouts and all three checkpoints together.","lrrrrr",rows,supp=True)
print("Wrote seven main tables and five supplements to",dest)

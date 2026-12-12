"""Rebuild the five main tables and the first-binding audit from released data."""
from decimal import Decimal, ROUND_HALF_UP
from records import OUTPUT, LOCAL, a, b, frame, ROOT
import pandas as pd

dest = OUTPUT / ("source/tables" if LOCAL else "tables")
dest.mkdir(parents=True, exist_ok=True)
def fmt(x, n=2):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP))

def store(name, caption, cols, rows, note="", supp=False):
    env = "table" if supp else "table*"
    width = r"\linewidth"
    text = [r"\begin{"+env+"}[!t]",r"\centering",r"\caption{"+caption+r"}\label{tab:"+name+"}",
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
store("design",r"Which part of the decision changes? The tier numbers locate the records in the data archive. A cluster is the unit resampled for a paired comparison.", "lllll",[
 ["Tier","Question","Motion and award","Tasks per mission","Clusters"],sep,
 ["1","Can travel precede an award?","Kinematic, ideal","12 or 24 (A), 24 (B), 20 (C1)","20, 30, 20"],
 ["2","When to reserve the site?","Kinematic, radio","20","20"],
 ["3","Where should speed estimates enter?","Kinematic, ideal","20","15 or 20"],
 ["4","What does a failed attempt cost?","Kinematic, ideal","16, 18 or 20","20"],
 ["5","Does the policy transfer to larger fleets?","Kinematic, ideal","12 to 200","10"],
 ["6a, 6b","How do contact and detours affect arrival?","Rigid body, ideal","12, 16","20, 80"],
 ["6, streams","Does calibration persist?","Rigid body, ideal",r"$10\times12$","2 layouts"],
 ["7a, 7b","What if losses coincide with faults?","Kinematic, radio","20 flat, 18 with precedence","30, 40"],
 ["7c","What if robots also make contact?","Rigid body, radio","12 flat","40"]],
 "Counts apply within each condition. Ideal awards bind all selected members together. The immediate and screened auctions use greedy cover. Both actors in the staging comparison use minimum-cardinality cover. C1 restricts observations. The scale series varies map size and horizon as well as team size.")
methods = [("ScreenedAStar","Route screen"),("ScreenedEuc","Straight-line screen"),("ScreenedPatrol","Patrol"),
           ("NativeAuction","Immediate auction"),("PCFARev","PCFARev"),("hetero_mrta","HeteroMRTA adaptation"),
           ("RollingMILP","Rolling MILP"),("GreedyStaged","Greedy staging"),("IntentionGreedyStaged","Intention heuristic"),
           ("sr_dcf",r"\textbf{SR-DCF}"),("no_staging","Without staging"),("no_gate","Without gate"),
           ("no_intention","Without intentions"),("no_revision","Without revision"),("no_edge","Without route edges")]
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
store("kinematic",r"Completed tasks, assembly timeouts and fleet distance in metres per mission. Parentheses give scenario counts. The scarce AT condition is a subset of A. The five variants below SR-DCF were trained separately.","l"+"rrr"*4,rows,
 "A averages 18 tasks per mission. Scarce AT and B have 24, C1 has 20. The dash indicates an unevaluated condition. The policy label in bold identifies the reference throughout.")
rows=[["Source of displacement","Detected","Before binding","False alarms","Median delay (s)","$C$","TO"],sep]
for key,title in [("phase1","Staging only"),("phase2","Bound only"),("team-add-0.10-tight","Both")]:
    r=a.loc[3,"NS-2-Strict","sr_dcf/"+key]
    rows.append([title,*[fmt(r[c],0)+"/"+fmt(r[d],0) for c,d in (("total_detected","total_faults"),("total_precontract","total_faults"),("total_FP","total_healthy"))],fmt(r.pooled_median_latency_s,0),fmt(r.C),fmt(r.TO)])
store("speed",r"Two robots slow to half speed at 30\,s. The source of speed samples changes while the additive controller and 10\% target stay fixed. Delay is measured among detections. Counts pool 30 scenarios and three checkpoints (NS-2-Strict).","lrrrrrr",rows)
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
store("combined",r"Coupled tests. Risk is a percentage. Unopened counts descendants still locked at the horizon, including those with unfinished parents. Figure 6c counts only those blocked by ancestor failure. Partial deliveries and conflicting task claims (splits) are totals over each arm.","l"+"r"*9,rows,
 "The 7c totals cover 120 executions per learned arm and 40 for the deterministic intention heuristic. Fixed gates use nominal travel and a constant margin. Hetero and PCFARev use the 0.5 s margin. The full system uses the relative score with a 10\\% target.")
print("Wrote five main tables to",dest)

audit = frame(OUTPUT / "analysis/binding.csv" if LOCAL else ROOT / "data/tiers_6_7/binding.csv")
assert len(audit)==1375 and audit.timeout.sum()==62 and audit.truncated.sum()==8
outliers = audit[audit.over_window == 1]
assert len(outliers)==8 and outliers.timeout.sum()==1
rows=[["Layout","Scene","Actor","Task","Proposal","Bind","Prediction","End","Outcome"],sep]
for r in outliers.itertuples():
    rows.append([r.layout,str(r.seed),str(r.actor_seed),str(r.task),fmt(r.proposal_s,1),fmt(r.bind_s,1),
                 fmt(r.max_prediction_s),fmt(r.end_s),"Timeout" if r.timeout else "Completed"])
store("binding",r"All eight first-binding predictions above the 8\,s window in the coupled rigid-body test. Time columns are in seconds. Prediction is the maximum predicted duration over members. Proposal, bind and end are mission timestamps.","lrrrrrrrl",rows,supp=True)

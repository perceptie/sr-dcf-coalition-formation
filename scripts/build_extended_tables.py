"""Rebuild the eight template-based tables. s1–s8 are source names, independent of table numbers."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import pandas as pd
import json
from records import ROOT, LOCAL, OUTPUT, frame, load

templates = Path(__file__).parent / "templates"
dest = OUTPUT / ("source/tables" if LOCAL else "tables")
dest.mkdir(parents=True, exist_ok=True)
EV = ROOT / "data"

POLICIES = dict(sr_dcf="SR-DCF", hetero_mrta="HeteroMRTA", no_staging="Masked", no_gate="No arrival test",
                no_edge="No edge features", no_intention="No intentions", no_revision="No revision",
                no_dag_feat="No DAG features", fault_aware="Fault-aware")
ARMS = dict(Eager="Site first",Static05="Fixed 0.5 s",Static15="Fixed 1.5 s",P2P="Peer only",
            Intention="Intention",PCFARev="PCFARev",Hetero="Hetero")
PROTOCOLS = {"qf":"Quorum first","eager":"Site first","p2p":"Peer only",
             "qf/guard":"With guard","qf/unguarded":"No guard"}


def pct(x):
    return str(int(round(float(x)*100))) + r"\%"


def radio_label(sub):
    name, *_, level = sub.split()
    v = level.split("=")[1]
    if name == "clock":
        return f"Offset {v} ms"
    return {"matched":"Loss ", "MAC":"Collision setting ", "NLOS":"Wall loss "}[name] + pct(v)


def compact(x):
    mantissa, exponent = f"{x:.2e}".split("e")
    if int(exponent) >= -2 or x == 0:
        return f"{x:.3f}"
    return rf"\({mantissa}\times10^{{{int(exponent)}}}\)"

def write(name, rows, count):
    if len(rows) != count:
        raise ValueError(f"{name} expected {count} rows, found {len(rows)}")
    template = (templates / (name + ".in")).read_text(encoding="utf8")
    starts = {"s2": range(3, 27, 3), "s3": (2, 6, 8), "s4": (8, 14, 20),
              "s5": (5,), "s6": (2, 4, 6, 8), "s7": (8,), "s8": (7, 14, 21, 27, 33)}
    for idx in starts.get(name, ()):
        rows[idx] = r"\addlinespace[3pt]" + "\n" + rows[idx]
    text = template.replace("%ROWS%", "\n".join(rows))
    (dest / (name + ".tex")).write_text(text, encoding="utf8")

def fnum(val, nd=2, sign=False):
    d = Decimal(f"{float(val):.10f}").quantize(Decimal("1" if nd == 0 else "0." + "0" * nd), rounding=ROUND_HALF_UP)
    return f"{d:+.{nd}f}" if sign else f"{d:.{nd}f}"


sf = frame(EV / "tiers_1_5/summary.csv")
ps = frame(EV / "tiers_1_5/per_training_seed.csv")
pf = frame(EV / "tiers_1_5/paired.csv")
s67 = frame(EV / "tiers_6_7/summary.csv")
p67 = frame(OUTPUT / "analysis/seed_comparisons.csv")


write("s1", [], 0)
s2_rows = []
families = ("sr_dcf","hetero_mrta","no_staging","no_gate","no_edge",
            "no_intention","no_revision","no_dag_feat","fault_aware")
for family in families:
    for seed in (730101,730202,730303):
        model = ROOT / "models" / family / str(seed)
        info = load(model / "finished.json")
        history = [json.loads(line) for line in (model / "validation.jsonl").read_text().splitlines()]
        assert [item["update"] for item in history] == list(range(0,181,15))
        best = max(history, key=lambda x:(x["rate"], x["mean_return"], -x["update"]))
        assert best["update"] == info["best_update"]
        row = [POLICIES[family], str(seed),
               fnum(history[0]['rate'],3), fnum(history[-1]['rate'],3),
               fnum(history[-1]['mean_return'],2), str(info["best_update"]), fnum(best['rate'],3),
               fnum(info['wall_s']/3600,3), f"{compact(info['best_parity'])} / {compact(info['final_parity'])}"]
        s2_rows.append(" & ".join(row) + r" \\")
# Table S3: Per-seed Tier 1 unseen-map and core suite breakdown
s3_rows = []
for sub in ["A", "A warehouse", "A multi_room", "A scarce AT", "B", "C1"]:
    for meth in ["sr_dcf", "hetero_mrta"]:
        r_all = sf[(sf["tier"] == 1) & (sf["subset"] == sub) & (sf["method"] == meth)].iloc[0]
        vals = []
        for sd in [730101, 730202, 730303]:
            rs = ps[(ps["tier"] == 1) & (ps["subset"] == sub) & (ps["method"] == meth) & (ps["training_seed"] == sd)].iloc[0]
            vals.append(f"{fnum(rs['C'],2)} ({fnum(100*rs['rate'],1)}\\%)")
        label = {"A warehouse":"A, warehouse", "A multi_room":"A, multi-room", "A scarce AT":"A, scarce AT"}.get(sub,sub)
        s3_rows.append(
            f"{label} & {POLICIES[meth]} & {vals[0]} & {vals[1]} & {vals[2]} & {fnum(r_all['C'],2)} & {fnum(r_all['TO'],2)} \\\\"
        )

# Source s4: Full Tier 2 Wireless (MAC, Wall-NLOS, Clock-Skew)
s4_rows = []
t2 = sf[sf["tier"] == 2]
for sub in [
    "matched R=8 p=0.0", "matched R=8 p=0.2", "matched R=8 p=0.4", "matched R=8 p=0.6",
    "MAC R=8 p=0.4 coll=0.15", "MAC R=8 p=0.4 coll=0.30",
    "NLOS R=8 p=0.4 wall=0.25", "NLOS R=8 p=0.4 wall=0.50",
    "clock R=8 p=0.4 skew=50", "clock R=8 p=0.4 skew=100",
]:
    sub_df = t2[(t2["subset"] == sub) & (t2["method"].str.startswith("sr_dcf/"))]
    for _, r in sub_df.iterrows():
        z = fnum(r["zombie_s"], 1) if pd.notna(r["zombie_s"]) else "---"
        wd = f"{int(r['total_wall_drops']):,}" if pd.notna(r["total_wall_drops"]) else "---"
        s4_rows.append(
            f"{radio_label(sub)} & {PROTOCOLS[r['method'].removeprefix('sr_dcf/')]} & {fnum(r['C'],2)} & {fnum(r['TO'],2)} & {z} & {int(r['total_double_bookings'])} / {int(r['total_task_splits'])} & {wd} \\\\"
        )

# Source s5: Complete 28-cell Tier 3 calibration matrix + 3-seed separation p-values
s5_rows = []
t3 = sf[sf["tier"] == 3]
for reg in ["C2-0", "C2-15", "C2-30", "NS-1", "NS-2", "NS-2-Strict", "Strict-30"]:
    vals = []
    for mk, a in [("sr_dcf/team-add-0.05-tight", 5.0), ("sr_dcf/team-add-0.10-tight", 10.0),
                  ("sr_dcf/team-mult-0.05-tight", 5.0), ("sr_dcf/team-mult-0.10-tight", 10.0)]:
        r = t3[(t3["subset"] == reg) & (t3["method"] == mk)].iloc[0]
        vals.append(f"{fnum(100*r['pooled_risk'],2)}\\%")
    p_sr = pf[(pf["tier"]==3)&(pf["subset"]==reg)&(pf["family"]=="separation")&(pf["metric"]=="C")&(pf["left"]=="sr_dcf/team-add-0.10-tight")&(pf["right"]=="sr_dcf/closed")].iloc[0]
    p_fa = pf[(pf["tier"]==3)&(pf["subset"]==reg)&(pf["family"]=="separation")&(pf["metric"]=="C")&(pf["left"]=="fault_aware/team-add-0.10-tight")&(pf["right"]=="fault_aware/closed")].iloc[0]
    s5_rows.append(
        f"{reg} & {vals[0]} & {vals[1]} & {vals[2]} & {vals[3]} & {fnum(p_sr['effect'],2,True)} ({fnum(p_sr['wilcoxon_holm'],3)}) & {fnum(p_fa['effect'],2,True)} ({fnum(p_fa['wilcoxon_holm'],4)}) \\\\"
    )

# Source s6: Complete Tier 4 Soft & Strict DAG + no_dag_feat paired contrasts
s6_rows = []
t4 = sf[sf["tier"] == 4]
for topo in ["chain3", "forkjoin", "chain4", "chain5", "diamond"]:
    for mode in ["soft", "strict"]:
        sub = f"{topo} {mode}"
        sr = t4[(t4["subset"]==sub)&(t4["method"]=="sr_dcf")].iloc[0]
        nd = t4[(t4["subset"]==sub)&(t4["method"]=="no_dag_feat")].iloc[0]
        pr = pf[(pf["tier"]==4)&(pf["subset"]==sub)&(pf["metric"]=="C")&(pf["left"]=="sr_dcf")&(pf["right"]=="no_dag_feat")].iloc[0]
        pc = t4[(t4["subset"]==sub)&(t4["method"]=="PCFARev")].iloc[0]
        ht = t4[(t4["subset"]==sub)&(t4["method"]=="hetero_mrta")].iloc[0]
        graph_name = {"chain3":"Chain 3","chain4":"Chain 4","chain5":"Chain 5","forkjoin":"Join","diamond":"Diamond"}[topo]
        rule = 'retries' if mode == 'soft' else 'one'
        s6_rows.append(
            f"{graph_name}, {rule} & {fnum(sr['C'],2)} ({fnum(100*sr['rate'],1)}\\%) & {fnum(nd['C'],2)} & $ {fnum(pr['effect'],2,True)}\\;[{fnum(pr['lo95'],2,True)}, {fnum(pr['hi95'],2,True)}] $ ({fnum(pr['wilcoxon_holm'],3)}) & {fnum(pc['C'],2)} & {fnum(ht['C'],2)} \\\\"
        )

# Source s7: Complete 16-cell Tier 6 Static Sweep
s7_rows = []
sw = s67[s67["tier"] == "sweep"]
for w in ["W=8", "W=16"]:
    for d in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
        r = sw[(sw["regime"] == w) & (sw["arm"] == f"d={d:.1f}")].iloc[0]
        s7_rows.append(
            f"{w[2:]} & {d:.1f} & {fnum(r['C'],2)} & {fnum(r['TO'],2)} & {fnum(r['risk_pct'],2)}\\% & {fnum(r['strict_envelope_pct'],2)}\\% & {fnum(r['Dist'],1)} \\\\"
        )

# Source s8: Paired contrasts in the joint tests
s8_rows = []
for tier, reg in [("7a", "loss=0.0"), ("7a", "loss=0.2"), ("7a", "loss=0.4"), ("7b", "chain"), ("7b", "join"), ("7c", "all")]:
    for comp in ["Eager", "Static05", "Static15", "P2P", "Intention", "PCFARev", "Hetero"]:
        rc = p67[(p67["tier"]==tier)&(p67["regime"]==reg)&(p67["reference"]=="FullStack")&(p67["comparator"]==comp)&(p67["metric"]=="C")]
        rr = p67[(p67["tier"]==tier)&(p67["regime"]==reg)&(p67["reference"]=="FullStack")&(p67["comparator"]==comp)&(p67["metric"]=="risk_pct")]
        if len(rc) and len(rr):
            rc, rr = rc.iloc[0], rr.iloc[0]
            label = pct(reg.split("=")[1]) if tier=="7a" else (reg if tier=="7b" else "contact")
            s8_rows.append(
                f"{tier}, {label} & {ARMS[comp]} & ${fnum(rc['delta'],2,True)}\\;[{fnum(rc['ci_low'],2,True)}, {fnum(rc['ci_high'],2,True)}]$ & {compact(rc['p_holm'])} & ${fnum(rr['delta'],2,True)}\\;[{fnum(rr['ci_low'],2,True)}, {fnum(rr['ci_high'],2,True)}]$ & {compact(rr['p_holm'])} \\\\"
            )

write("s2", s2_rows, 27)
write("s3", s3_rows, 12)
write("s4", s4_rows, 24)
write("s5", s5_rows, 7)
write("s6", s6_rows, 10)
write("s7", s7_rows, 16)
write("s8", s8_rows, 39)

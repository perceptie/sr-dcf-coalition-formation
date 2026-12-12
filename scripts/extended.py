"""Supplementary visual diagnostics for the same fixed comparisons."""
from plots import *
import pandas as pd
def generalize():
    f=canvas(69,161)
    seeds=[730101,730202,730303]
    families=["sr_dcf","hetero_mrta"]
    rates=defaultdict(list)
    with gzip.open(A/"raw/tier1.jsonl.gz","rt") as fp:
        for l in fp:
            d=json.loads(l)
            c,m=d["case"],d["method"]
            if c["suite"]=="A" and m["family"] in families:
                rates[m["family"],m["seed"],c["layout"]].append(d["metrics"]["completion_rate"]*100)
    assert len(rates)==24 and all(len(x)==160 for x in rates.values())
    ax=panel(f,.102,.198,.411,.614,"a   Validation (%)")
    ay=panel(f,.660,.198,.31,.614,"b   Test completion (%)","x")
    for j,method in enumerate(families):
        curves=[]
        for seed in seeds:
            cur=pd.read_json(ROOT/"models"/method/str(seed)/"validation.jsonl",lines=True)
            curves.append(100*cur.rate)
            ax.plot(cur["update"],curves[-1],color=cols[j],lw=.74,alpha=.40)
        line(ax,cur["update"],np.mean(curves,axis=0),j)
        for i,layout in enumerate(["rooms","aisles","warehouse","multi_room"]):
            z=[np.mean(rates[method,s,layout]) for s in seeds]
            y=i+.14*(j*2-1)
            ay.plot([min(z),max(z)],[y,y],c=cols[j],lw=.8)
            ay.plot(z,[y]*3,marks[j],mfc="white",ms=4.1,mec=cols[j])
            ay.plot(np.mean(z),y,marks[j],ms=3.2,color=cols[j])
    ax.set(xlabel="Training update",xticks=[0,45,90,135,180])
    ay.set(xticks=[80,85,90,95],ylim=(3.5,-.5),xlabel="Mean over missions")
    ay.set_yticks(range(4),["Rooms","Aisles","Warehouse","Multi-room"])
    ay.axhline(1.5,color=G,lw=.7,ls="--")
    header(f,[(0,"SR-DCF"),(1,"HeteroMRTA adaptation")])
    finish(f,"generalization",True)

def controls():
    f=canvas(77,161)
    df=load(A/"wireless_controls.json")["cells"]
    assert len(df)==72 and sum(d["trials"] for d in df)==240000
    for k in (2,3,4):
        x=.093+(k-2)*.314
        ax=panel(f,x,.547,.26,.252,f"{'abc'[k-2]}   {k} robots")
        ay=panel(f,x,.165,.26,.243)
        for j in range(4):
            s=sorted([r for r in df if r["k"]==k and r["retries"]==j],key=lambda v:v["p"])
            p=np.array([r["p"] for r in s])
            z=np.array([r["full"]/r["trials"] for r in s])
            theory=(1-p)**(2*(k-1))*(1-p**(1+j))**(k-1)
            assert np.allclose(theory,[r["full_theory"] for r in s])
            ax.plot(p,theory,c=cols[j],ls=dashes[j],lw=1)
            ax.plot(p,z,marks[j],c=cols[j],mfc="none",ms=4,mew=.8)
            ay.plot(p+(j-1.5)*.012,100*(z-theory),marks[j],color=cols[j],ms=3.4)
            if j==0:
                for sign in [-1,1]: ay.plot(p,[sign*r["tolerance"]*100 for r in s],ls=":",c=G,lw=.9)
        for q in [ax,ay]: q.set(xticks=[0,.1,.2,.3,.4,.5],xlim=(-.04,.54))
        ax.set(ylim=(-.08,1.08))
        ay.set(ylim=(-4.4,4.4),yticks=[-4,0,4],xlabel="Packet loss")
        if k==2: ax.set_ylabel("Full delivery"); ay.set_ylabel("Error (pp)")
    header(f,[(j,f"{j} retries" if j!=1 else "1 retry") for j in range(4)])
    finish(f,"handshakes",True)
def ablation():
    f=canvas(59,161)
    per=frame(A/"paired_per_training_seed.csv")
    for j,mode in enumerate(["soft","strict"]):
        ax=panel(f,.13+.46*j,.205,.39,.656,["a   Retries allowed","b   One attempt"][j],"x")
        forest(ax,5,tn if j==0 else [])
        ax.set(xticks=range(-3,3),xlim=(-3.2,2.25),xlabel="Full minus ablated (tasks)")
        for i,key in enumerate(topos):
            s=key+" "+mode
            row=pa.loc[4,s,"ablation","C","sr_dcf","no_dag_feat"]
            vals=per.query("tier==4 and subset==@s and family=='ablation' and metric=='C' and left=='sr_dcf' and right=='no_dag_feat'")
            assert len(vals)==3
            interval(ax,i-.09,row,j)
            assert vals.effect.between(-3.2,2.25).all()
            ax.plot(vals.effect,[i+.18]*3,"o",mec=G,mfc="white",ms=3.25,mew=.7)
    finish(f,"ablation",True)
def scale():
    f=canvas(69,161)
    rates=frame(A/"summary_ci.csv").query("tier==5 and metric=='rate'").set_index(["subset","method"])
    for j in range(2):
        ax=panel(f,.072+.335*j,.192,.26,.558,["a   Retry suite (%)","b   Strict scarcity (%)"][j])
        x=range(3 if j else 5)
        for i,name in enumerate(["sr_dcf","IntentionGreedyStaged","PCFARev","hetero_mrta","RollingMILP","no_dag_feat"]):
            if (i==4 and j) or (i==5 and not j): continue
            data=[rates.loc[f"S{t+2}-AT strict" if j else f"S{t+1} soft",name] for t in x]
            shifted=np.array(x)+(min(i,4)-2)*(.094 if j else .16)
            line(ax,shifted,[100*d["mean"] for d in data],i,ms=3.05,lw=.92)
            for t,d in zip(shifted,data): ax.vlines(t,100*d.lo95,100*d.hi95,color=cols[i],lw=.95)
        ax.set(ylim=(-5,106),xticks=x,xticklabels=[16,32,64] if j else [8,16,32,64,128],xlabel="Robots")
    ax=panel(f,.735,.192,.242,.558,"c   Decision time (ms)")
    g=load(A/"latency.json")["graphs"]
    for j,k in [(0,"actor_ms"),(4,"milp_ms")]:
        y=[r["stats"][k]["median"] for r in g]
        line(ax,range(4),y,j)
        ax.vlines(range(4),y,[r["stats"][k]["p95"] for r in g],lw=1.3,color=cols[j])
        ax.text(3.1,y[-1]*1.46,f"{y[-1]:.2f} / {g[-1]['stats'][k]['p95']:.2f}",
                color=cols[j],size=7.35,ha="right",va="bottom",weight="bold")
    ax.set(yscale="log",xticks=range(4),xticklabels=[8,16,32,64],xlabel="Robots",ylim=(2,1200))
    header(f,list(enumerate(["SR-DCF","Intention","PCFARev","Hetero","MILP","No DAG features"])))
    finish(f,"scale",True)
def sweep():
    f=canvas(75,161)
    for j,metric in enumerate(["strict_envelope_pct","risk_pct"]):
        ax=panel(f,.077,.592-.446*j,.323,.255,["a   Envelope violations (%)","b   Timeouts (%)"][j])
        x=np.arange(0,4,.5)
        for i,w in enumerate([8,16]):
            line(ax,x,[b.loc["sweep",f"W={w}",f"d={t}"][metric] for t in x],i)
        ax.set(xticks=x)
        if j: ax.set_xlabel("Static buffer (s)")
        else: ax.legend(["8 s","16 s"],loc="upper right",handlelength=1.4)
    df=frame(B/"slowdown_contracts.csv")
    ax=panel(f,.505,.16,.353,.686,"c   Contracts by minimum clearance")
    cmap=LinearSegmentedColormap.from_list("contacts",["#E2EBEF","#67AEA9","#006D66","#12344A"])
    bins=ax.hexbin(df.clearance,df.epsilon,gridsize=(35,27),mincnt=1,cmap=cmap,norm=mpl.colors.LogNorm())
    assert sum(bins.get_array())==len(df)==11342
    f.colorbar(bins,ticks=[1,10,100],cax=f.add_axes([.881,.16,.019,.686]),label="Contracts per bin")
    ax.set(xlabel="Minimum clearance (m)",ylabel="Slowdown",xticks=[0,.25,.5,.75,1])
    finish(f,"sweep",True)
def mixed():
    f=canvas(67,161)
    names=["Eager","P2P","Static05","Static15","Intention","PCFARev","Hetero"]
    cm=LinearSegmentedColormap.from_list("effect",[O,"#F4F6F7",T])
    for j,(tier,regimes) in enumerate([("7a",["loss=0.0","loss=0.2","loss=0.4"]),("7b",["chain","join"])]):
        ax=panel(f,[.192,.688][j],.16,[.443,.29][j],.704,["a   Flat tasks by packet loss","b   Strict workflows"][j],None)
        delta=np.array([[pb.loc[tier,r,"reference","FullStack",k,"C"].delta
                  if not (j and k=="Static15") else np.nan for r in regimes] for k in names])
        grid(ax,delta,[["0%","20%","40%"],["Chain","Join"]][j],
             ["Site first","Peer only","Fixed 0.5 s","Fixed 1.5 s","Intention","PCFARev + fixed","Hetero + fixed"] if not j else [],cm,-12,12,True)
    finish(f,"mixed",True)
if __name__=="__main__":
    for fun in [generalize,controls,ablation,scale,sweep,mixed]: fun()

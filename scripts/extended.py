"""Figures S1–S7. Separate fitted checkpoints, layouts and event denominators."""
import argparse
from collections import defaultdict
import json
import gzip
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from records import frame,load,A,B as PHYS,OUTPUT,ROOT,a,b,pa,seed_statistics
from style import (Chart,fmt,blend,key,ci,forest,tiles,colorbar,sequential,
                   B,T,TE,O,G,I,W,P,PALE,L,colors,markers,lines)
from plots import TOPO
SEEDS=(730101,730202,730303)

def generalization():
    c=Chart(64,161)
    c.head(.9,3.4,"a","Validation completion (%)")
    c.head(83,3.4,"b","Test completion (%)")
    policies=["sr_dcf","hetero_mrta"]
    rates=defaultdict(list)
    with gzip.open(A/"raw/tier1.jsonl.gz","rt") as src:
        for r in map(json.loads,src):
            job,model=r["case"],r["method"]
            if job["suite"]=="A" and model["family"] in policies:
                rates[model["family"],model["seed"],job["layout"]].append(r["metrics"]["completion_rate"]*100)
    assert len(rates)==24 and all(len(row)==160 for row in rates.values())
    ax=c.axes(9.6,13.6,64.1,37.9)
    ay=c.axes(101,13.6,57.6,37.9,"x")
    for i,policy in enumerate(policies):
        co=[B,O][i]
        curves=[]
        for seed in SEEDS:
            d=ROOT/"models"/policy/str(seed)
            log=[json.loads(line) for line in (d/"validation.jsonl").read_text().splitlines()]
            xs=[r["update"] for r in log]
            ys=[100*r["rate"] for r in log]
            sel=xs.index(load(d/"finished.json")["best_update"])
            assert ys[sel]==max(ys)
            curves.append(ys)
            ax.plot(xs,ys,lw=.72,color=blend(co,.52))
            ax.plot(xs[sel],ys[sel],marker=markers[i],mfc=W,mec=co,ms=5.1,mew=.9,zorder=5)
        ax.plot(xs,np.mean(curves,axis=0),color=co,lw=1.55,ls=lines[i])
        for j,layout in enumerate(["rooms","aisles","warehouse","multi_room"]):
            z=[np.mean(rates[policy,seed,layout]) for seed in SEEDS]
            v=j+(.175 if i else -.175)
            ay.plot([min(z),max(z)],[v,v],color=blend(co,.4),lw=1.3)
            ay.plot(z,[v]*3,ls="none",mfc=W,mec=co,ms=4.2,mew=.83,marker=markers[i])
            ay.plot(np.mean(z),v,"|",ms=8,color=co,mew=1.41)
    ax.set(xticks=[0,45,90,135,180],xlim=(-3,185),xlabel="Training update")
    ay.axhspan(1.5,3.5,color=PALE,zorder=-2)
    ay.set(ylim=(3.5,-.5),xlabel="Mean over 160 missions",xticks=[75,80,85,90,95,100])
    ay.set_yticks(range(4),["Rooms","Aisles","Warehouse","Multi-room"])
    ay.tick_params(axis="y",length=0,pad=4)
    ay.spines["left"].set_visible(False)
    c.legend([("SR-DCF",key(0,True)),("HeteroMRTA adaptation",key(1,True,c=O))],80.5,9.2)
    c.save("generalization",True)

def controls():
    c=Chart(75,161)
    data=load(A/"wireless_controls.json")["cells"]
    assert sum(z["trials"] for z in data)==240000 and len(data)==72
    c.legend([(f"{j} "+("retry" if j==1 else "retries"),key(j,True)) for j in range(4)],83,3.5)
    for i,k in enumerate((2,3,4)):
        x=13.4+i*50
        c.head(x-1.0,10.5,"abc"[i],str(k)+" robots")
        hi=c.axes(x,15.7,44.5,26.1)
        lo=c.axes(x,46.2,44.5,16.5)
        for j in reversed(range(4)):
            sub=sorted((r for r in data if r["k"]==k and r["retries"]==j),key=lambda z:z["p"])
            p=np.array([r["p"] for r in sub])
            observed=np.array([r["full"]/r["trials"] for r in sub])
            formula=lambda x:(1-x)**(2*(k-1))*(1-x**(1+j))**(k-1)
            q=formula(p)
            assert np.allclose(q,[r["full_theory"] for r in sub])
            limit=np.array([100*r["tolerance"] for r in sub])
            assert np.all(100*abs(q-observed)<=limit)
            smooth=np.linspace(0,.5,201)
            hi.plot(smooth,formula(smooth),ls=lines[j],color=colors[j],lw=1.06)
            hi.plot(p,observed,ls="none",marker=markers[j],ms=3.85,mec=colors[j],mfc="none",mew=.8)
            lo.plot(p+.012*(j-1.5),100*(observed-q),ls="none",marker=markers[j],
                    ms=3.72,mfc=colors[j],mec=W,mew=.32)
            if not j:
                for sign in (-1,1): lo.plot(p,sign*limit,color=G,lw=.7,ls=(0,(2.4,2.1)))
        for ax in (hi,lo):
            ax.set(xticks=np.arange(6)/10,xlim=(-.033,.533))
        hi.set(ylim=(-.06,1.07),yticks=[0,.5,1])
        hi.tick_params(labelbottom=False)
        lo.set(ylim=(-4.27,4.27),yticks=[-4,0,4],xlabel="Packet loss")
        lo.axhline(0,c=G,lw=.5)
        if i==0:
            hi.set_ylabel("Full delivery")
            lo.set_ylabel("Error (pp)")
        else:
            for panel in [hi,lo]:
                panel.tick_params(labelleft=False)
    c.save("delivery",True)

def workflow():
    c=Chart(57,161)
    points=frame(A/"paired_per_training_seed.csv")
    for j,rules in enumerate(["soft","strict"]):
        x=19.2+73.2*j
        c.head(x-6.3,3.2,"ab"[j],["Retries allowed","One attempt"][j])
        ax=c.axes(x,8.4,65.8,36.2,"x")
        forest(ax,5,["Chain 3","Chain 4","Chain 5","Join","Diamond"] if j==0 else None)
        ax.set(xlim=(-3.15,2.22),xticks=range(-3,3),xlabel="Contribution of graph features (tasks)")
        for i,top in enumerate(TOPO):
            sub=top+" "+rules
            r=pa.loc[4,sub,"ablation","C","sr_dcf","no_dag_feat"]
            v=points.query("tier==4 & subset==@sub & family=='ablation' & metric=='C' & left=='sr_dcf' & right=='no_dag_feat'").sort_values("training_seed")
            assert len(v)==3 and abs(v.effect.mean()-r.effect)<1e-9 and v.effect.between(-3.15,2.22).all()
            if i==1: ax.axhspan(.55,1.46,color=PALE,zorder=-2)
            ci(ax,i-.115,r.effect,r.lo95,r.hi95,[B,T][j],markers[j],False,4.99)
            # Preserve effect sizes. Separate only markers that would touch
            # at the printed width, moving the later symbol down within its row.
            pt_per_unit=65.8*72/25.4/(2.22+3.15)
            placed=[]
            for k,effect in enumerate(v.effect):
                y=i+.205
                if any(abs(effect-prev)*pt_per_unit<4.65 for prev in placed):
                    y+=.24
                ax.plot(effect,y,marker=markers[k],ms=3.75,mec=G,mfc=W,mew=.75)
                placed.append(effect)
    c.save("workflow_features",True)

def scale():
    c=Chart(65,161)
    names=["SR-DCF","Intention","PCFARev","Hetero","MILP","No graph features"]
    c.legend([(name,key(j,j in (1,3))) for j,name in enumerate(names)],80.5,3.5,1.15,7.55)
    cells=frame(A/"summary_ci.csv").query("tier==5 and metric=='rate'").set_index(["subset","method"])
    for j in range(2):
        x=9.6+52*j
        c.head(x-6.05,10.55,"ab"[j],["Retry suite (%)","Strict scarcity (%)"][j])
        ax=c.axes(x,15.95,40.6,36.2)
        ticks=np.arange(3 if j else 5)
        for i,arm in enumerate(["sr_dcf","IntentionGreedyStaged","PCFARev","hetero_mrta","RollingMILP","no_dag_feat"]):
            if (i==4 and j) or (i==5 and not j): continue
            data=[cells.loc[f"S{t+2}-AT strict" if j else f"S{t+1} soft",arm] for t in ticks]
            offset=ticks+(min(i,4)-2)*(.080 if j else .122)
            ax.plot(offset,[100*u["mean"] for u in data],**dict(key(i,i in (1,3)),ms=3.45,lw=1.02))
            ax.vlines(offset,[100*u.lo95 for u in data],[100*u.hi95 for u in data],
                      color=colors[i],lw=.92,zorder=3)
        ax.set_ylim(-4,105.8)
        ax.set_yticks([0,25,50,75,100])
        ax.set_xticks(ticks,[16,32,64] if j else [8,16,32,64,128])
        ax.set_xlabel("Robots")
    c.head(108.4,10.55,"c","Decision time (ms)")
    ax=c.axes(118.85,15.95,39.9,36.2)
    graphs=load(A/"latency.json")["graphs"]
    for j,k in [(0,"actor_ms"),(4,"milp_ms")]:
        y=[g["stats"][k]["median"] for g in graphs]
        hi=[g["stats"][k]["p95"] for g in graphs]
        assert np.all(np.array(hi)>=np.array(y))
        ax.plot(range(4),y,**dict(key(j),lw=1.28,ms=3.8))
        ax.vlines(range(4),y,hi,color=colors[j],lw=.95)
        ax.plot(range(4),hi,marker="_",ms=5.2,lw=0,color=colors[j],mew=.8)
    ax.set_yscale("log")
    ax.set_yticks([2,10,100,1000],["2","10","100","1000"])
    ax.set_xticks(range(4),[8,16,32,64])
    ax.set(xlabel="Robots",ylim=(2,1100))
    c.save("scale",True)

def clearance():
    c=Chart(75,161)
    for j,k in enumerate(["strict_envelope_pct","risk_pct"]):
        y=10+32.2*j
        c.head(1.6,y-6.7,"ab"[j],["Envelope violations (%)","Timeouts (%)"][j])
        ax=c.axes(9.5,y,51.4,20.2 if j==0 else 20.6)
        for i,w in enumerate([8,16]):
            x=np.arange(0,4,.5)
            ax.plot(x,[b.loc["sweep",f"W={w}",f"d={d}"][k] for d in x],**key(i,i==1,c=[B,O][i]))
        ax.set_xticks(x)
        if j:
            ax.set_xlabel("Fixed margin (s)")
        else:
            ax.tick_params(labelbottom=False)
            ax.legend(["8 s","16 s"],handlelength=1.35,fontsize=7.8,loc="upper right",borderaxespad=.1)
    c.head(70.7,3.3,"c","Slowdown and minimum clearance")
    ax=c.axes(79.5,10,64.7,52.8,None)
    rows=frame(PHYS/"slowdown_contracts.csv")
    cmap=LinearSegmentedColormap.from_list("density",["#DBE8F0","#86BBD3",B,"#162948"])
    cells=ax.hexbin(rows.clearance,rows.epsilon,gridsize=(36,27),mincnt=1,cmap=cmap,norm=LogNorm(),lw=.0)
    assert sum(cells.get_array())==len(rows)==11342
    ax.axhline(0,color=G,ls="--",lw=.72)
    ax.set(ylabel="Slowdown",xlabel="Minimum clearance (m)",xticks=[0,.25,.5,.75,1],
           xlim=(-.035,1.025),ylim=(-.59,1.01))
    bar=colorbar(c,cells,146.8,10,2.16,52.8,[1,10,100],True)
    bar.set_ticks([1,10,100],labels=["1","10","100"])
    c.note(150.0,5.75,"Count",7.8,G,False,"center")
    c.save("clearance",True)

def joint():
    pb=seed_statistics()
    c=Chart(71,161)
    arms=["Eager","P2P","Static05","Static15","Intention","PCFARev","Hetero"]
    names=["Site first","Peer only","Fixed 0.5 s","Fixed 1.5 s","Intention","PCFARev","Hetero"]
    pairs=[("7a",f"loss={p:.1f}") for p in (0,.2,.4)]+[("7b","chain"),("7b","join")]
    for j,metric in enumerate(["C","risk_pct"]):
        x=22.8+70.95*j
        c.head(x-.55,3.25,"ab"[j],["Completed jobs","Timeout risk (pp)"][j])
        z=np.full((7,5),np.nan)
        for i,arm in enumerate(arms):
            for k,(tier,reg) in enumerate(pairs):
                if tier=="7b" and arm=="Static15": continue
                z[i,k]=pb.loc[tier,reg,"reference","FullStack",arm,metric].delta
        assert np.isfinite(z).sum()==33
        ax=c.axes(x,15,65,43.8,None)
        vmax=21 if j else 12
        cm=LinearSegmentedColormap.from_list("signed",[O,PALE,B])
        cm.set_bad("#E0E4E8")
        im=tiles(ax,z,cm,-vmax,vmax,["0%","20%","40%","Chain","Join"],names if not j else None,
                 lambda i,k,v:("+" if v>=.005 else "")+fmt(v,2))
        ax.axvline(2.5,color=W,lw=3.55)
        colorbar(c,im,x+6.5,61.8,52,1.93,[-vmax,0,vmax])
    c.save("coupled_kinematics",True)

def streams():
    c=Chart(89,161)
    df=frame(OUTPUT/"analysis/projection.csv")
    assert len(df)==480
    opts=[(8,"legacy"),(8,"tight"),(16,"legacy"),(16,"tight")]
    c.legend([("Aisles",dict(color=B,lw=.95)),("Rooms",dict(color=T,ls="--",lw=.95)),
              ("Pooled",dict(color=I,lw=1.8)),("Target",dict(color=O,lw=1.1,ls=":"))],83,3.4,1.52)
    rates=[]
    for j,(w,cal) in enumerate(opts):
        x=12.8+j*37.2
        c.head(x-2.3,10.3,"abcd"[j],f"{w} s, {cal}")
        for i,target in enumerate([.05,.10]):
            sample=df[(df.W==w)&(df.calibration==cal)&(df.target==target)]
            ax=c.axes(x,15.6+i*33.9,33.3,26.7)
            for (layout,model),d in sample.groupby(["layout","actor_seed"]):
                z=d.sort_values("seed")
                assert z.seed.tolist()==list(range(211,221))
                r=100*z.timeouts.cumsum()/z.contracts.cumsum()
                rates.append((ax,r.max()))
                k=0 if layout=="aisles" else 1
                ax.plot(range(1,11),r,c=blend(colors[k],.34),lw=.7,ls=lines[k],
                        marker=markers[SEEDS.index(model)],ms=3.,
                        markevery=[j0+SEEDS.index(model) for j0 in (1,4,7)],mew=.3)
            totals=sample.groupby("seed")[["contracts","timeouts"]].sum().cumsum()
            y=100*totals.timeouts/totals.contracts
            assert np.isclose(y.iloc[-1],b.loc["risk",f"W={w}",f"{cal} persist {target:.2f}"].risk_pct)
            ax.axhline(100*target,color=O,lw=1,ls=(0,(2,1.5)))
            ax.plot(range(1,11),y,color=I,lw=1.45,zorder=4)
            ax.set(xlim=(.75,10.32),xticks=[1,4,7,10])
            if i: ax.set_xlabel("Mission")
            else: ax.tick_params(labelbottom=False)
            if not j: ax.set_ylabel("Timeouts (%)")
            else: ax.tick_params(labelleft=False)
            ax.text(.95,.9,fmt(y.iloc[-1],2)+"%",weight="bold",ha="right",va="center",
                    color=I,transform=ax.transAxes,size=7.75)
    top=max(15.,np.ceil(max(z for _,z in rates)/5)*5)
    for ax in set(q for q,_ in rates):
        ax.set_ylim(-.7,top+.8)
        ax.set_yticks(np.arange(0,top+.1,5))
    c.save("stream_paths",True)

if __name__=="__main__":
    functions=[generalization,controls,workflow,scale,clearance,joint,streams]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only",type=int,nargs="+",choices=range(1,8))
    for n in parser.parse_args().only or range(1,8):
        functions[n-1]()

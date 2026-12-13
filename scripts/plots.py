"""Paper figures, regenerated directly from paired comparisons and mission logs."""
import argparse
from records import OUTPUT,frame,a,b,pa,seed_statistics
from style import (Chart,fmt,blend,key,ci,forest,tiles,colorbar,sequential,
                   B,T,TE,O,G,I,W,P,PALE,L,colors,markers,np)
analysis=OUTPUT/"analysis"
TOPO=("chain3","chain4","chain5","forkjoin","diamond")
JOB_COUNTS=(18,16,20,18,16)

def windows():
    c=Chart(65)
    raw=frame(analysis/"approach_units.csv")
    t=raw.pivot(index="seed",columns=["window","actor"],values="C")
    pair=t.xs("sr_dcf",level=1,axis=1)-t.xs("no_staging",level=1,axis=1)
    other=frame(analysis/"windows.csv")
    sub=frame(analysis/"approach.csv").query("outcome=='C'").set_index(["window","contrast"])
    cols=[B,O]
    for j,(x,title) in enumerate([(10.6,"Suite A"),(70,"Rigid body"),(133.6,"Suite A by load")]):
        ax=c.axes(x,11.3,46 if j<2 else 43.7,41.55,"x")
        c.head(x-7.2,3.3,"abc"[j],title)
        ax.set(xlim=(-1,9.7),xticks=[0,2,4,6,8],xlabel="Completion gain (tasks)")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0,labelcolor=G,pad=3)
        ax.axvline(0,lw=.69,color=G,ls=(0,(2.5,2)))
        if j<2:
            v=pair[[8,16]].to_numpy() if not j else other[["gain_8","gain_16"]].to_numpy()
            assert len(v)==20 and (v[:,0]>v[:,1]).all()
            y=np.arange(20)
            ax.set_ylim(19.7,-.8)
            ax.hlines(y,v[:,1],v[:,0],colors="#98ABBB",lw=.85)
            ax.plot(v[:,1],y,**dict(key(1,True,False,c=O),ms=3.4,mew=.89))
            ax.plot(v[:,0],y,**dict(key(0,False,False,c=B),ms=3.88,mew=.4))
            if not j:
                ax.set_yticks([0,4,9,14,19],["01","05","10","15","20"])
            else:
                ax.set_yticks([0,9,10,19],["A01","","R01","R10"])
                ax.axhline(9.5,color=L,lw=.58)
        else:
            labels=["BT12","AT12","BT24","AT24"]
            ax.set_ylim(3.67,-.68)
            ax.set_yticks(range(4),["BT 12","AT 12","BT 24","AT 24"])
            ax.axhline(1.5,color=L,lw=.7)
            for row,g in enumerate(labels):
                for i,win in enumerate(["8","16"]):
                    r=sub.loc[win,g]
                    ci(ax,row+(-.186 if i==0 else .186),r.estimate,r.lo,r.hi,cols[i],markers[i],bool(i),4.2)
                    if i==1:
                        ax.text(9.52,row+.186,f"{fmt(r.estimate,2)} [{fmt(r.lo,2)}, {fmt(r.hi,2)}]",
                                ha="right",va="center",color=O,fontsize=7.55,
                                bbox=dict(facecolor=W,edgecolor="none",pad=.2))
    c.legend([("8 s",key(0,False,False)),("16 s",key(1,True,False,c=O))],94,7.9,2,7.85)
    c.save("window_gain")

def graph_icons(ax):
    for j in range(5):
        if j<=2:
            n=j+3
            pts=[(j+(k-(n-1)/2)*.162,-1.17) for k in range(n)]
            edges=[(k,k+1) for k in range(n-1)]
        elif j==3:
            pts=[(j-.20,-1.36),(j-.20,-.98),(j+.21,-1.17)]
            edges=[(0,2),(1,2)]
        else:
            pts=[(j-.31,-1.17),(j,-1.41),(j,-.93),(j+.31,-1.17)]
            edges=[(0,1),(0,2),(1,3),(2,3)]
        for u,v in edges:
            ax.plot([pts[u][0],pts[v][0]],[pts[u][1],pts[v][1]],color=G,lw=.68,clip_on=False)
        ax.scatter(*zip(*pts),s=7.6,facecolor=[W]*(len(pts)-1)+[I],lw=.56,edgecolor=I,zorder=4,clip_on=False)

def retries():
    c=Chart(52.5)
    meth=["sr_dcf","IntentionGreedyStaged","PCFARev","hetero_mrta"]
    names=["SR-DCF","Intention","PCFARev","Hetero"]
    for j,title in enumerate(["Completed, retries (%)","Completed, one try (%)","Blocked by failure (%)"]):
        x=18+54.8*j
        ax=c.axes(x,17.8,50.8,24.5,None)
        c.head(x-.6,3.25,"abc"[j],title)
        z=np.array([[a.loc[4,s+(" soft" if j==0 else " strict"),m].rate if j<2 else
                     a.loc[4,s+" strict",m].locked_desc/n for s,n in zip(TOPO,JOB_COUNTS)] for m in meth])
        assert np.all((z>=0)&(z<=1))
        labels=["C3","C4","C5","Join","Dia."]
        im=tiles(ax,100*z,sequential(B if j<2 else O),0,100,labels,names if j==0 else None,
                 lambda i,k,v:fmt(v,1) if k==2 or i==0 else "")
        ax.tick_params(axis="x",pad=17.1)
        graph_icons(ax)
        ax.set(xlim=(-.5,4.5),ylim=(3.5,-.5))
        if j==1:
            colorbar(c,im,37.2,45.05,66.4,1.65,[0,25,50,75,100])
        elif j==2:
            colorbar(c,im,131.5,45.05,43,1.65,[0,50,100])
    c.save("retry_limit")

def feedback():
    c=Chart(67.5,87.5)
    ax=c.axes(23.4,9.1,61.8,46,"x")
    forest(ax,7,["C2-0","C2-15","C2-30","NS-1","NS-2","NS-2-Strict","Strict-30"])
    ax.axhline(4.5,color=L,lw=.7)
    ax.set(xlim=(-.77,2.14),xticks=np.arange(-.5,2.1,.5),xlabel="Gate only − gate and actor (tasks)")
    for j,fam in enumerate(["sr_dcf","fault_aware"]):
        co=[B,O][j]
        for i,s in enumerate(["C2-0","C2-15","C2-30","NS-1","NS-2","NS-2-Strict","Strict-30"]):
            r=pa.loc[3,s,"separation","C",fam+"/team-add-0.10-tight",fam+"/closed"]
            ci(ax,i+(-.162 if not j else .162),r.effect,r.lo95,r.hi95,co,markers[j],r.wilcoxon_holm>=.05,4.6,1.19)
    for j,(name,x,co) in enumerate([("Standard",12.5,B),("Fault-aware",50.3,O)]):
        m=c.axes(x,1.4,6.5,4.,None)
        m.set_axis_off()
        for i in (0,1):
            m.plot([.25+.5*i],[.5],transform=m.transAxes,**key(j,not i,False,c=co))
        c.note(x+7.4,3.4,name,8.1,I)
    c.save("speed_feedback")

def order():
    c=Chart(51.6,87.5)
    for j,metric in enumerate(["zombie_s","C"]):
        x=8.65 if not j else 53.1
        ax=c.axes(x,13.6,31.6,25.5,"y")
        c.head(x-6.6,3.15,"ab"[j],["Idle grants (site·s)","Completed jobs"][j])
        xs=np.arange(0,61,20)
        for k,arm in enumerate(["qf","eager"]):
            y=[a.loc[2,f"matched R=8 p={t/100:.1f}","sr_dcf/"+arm][metric] for t in xs]
            if k==0: ref=y
            else:
                for t,f,v in zip(xs,ref,y):
                    r=pa.loc[2,f"matched R=8 p={t/100:.1f}","primary",metric,"sr_dcf/qf","sr_dcf/eager"]
                    assert np.isclose(f-v,r.effect)
            ax.plot(xs,y,**key(k,bool(k),True,c=[B,O][k]))
        ax.set(xlim=(-4.5,64.5),xticks=xs,ylim=(-12,265) if not j else (-.5,21.2),
               yticks=[0,100,200] if not j else [0,5,10,15,20],xlabel="Packet loss (%)")
    c.legend([("Quorum first",key(0)),("Site first",key(1,True,True,c=O))],44,8.9,2.1)
    c.save("request_order")

def accounting():
    c=Chart(56.5)
    c.head(1.7,3.2,"a","Fixed margin of 0.5 s")
    c.head(68.5,3.2,"b","Persistent feedback at a 5% target")
    ax=c.axes(12.6,14.2,46.5,33.2)
    ax.set(xlim=(-.58,1.58),ylim=(0,45),xticks=[0,1],xticklabels=["8 s","16 s"],yticks=[0,10,20,30,40],
           ylabel="Contracts (%)")
    for i,w in enumerate([8,16]):
        r=b.loc["sweep",f"W={w}","d=0.5"]
        for j,v in enumerate([r.strict_envelope_pct,r.risk_pct]):
            ax.bar(i+(.165 if j else -.165),v,width=.292,color=O if j else B,edgecolor="none")
    c.legend([("Violations",dict(marker="s",color=B,ls="none",ms=6)),("Timeout",dict(marker="s",color=O,ls="none",ms=6))],34,9.15,1.2,7.9)
    data=frame(analysis/"projection.csv").query("target==0.05")
    ax=c.axes(80.8,14.2,96.3,33.2)
    ax.set(xlim=(-.61,3.61),ylim=(-1.16,.76),yticks=[-1,-.5,0,.5],xticks=[0,1,2,3],
           xticklabels=["8 s  L","8 s  T","16 s  L","16 s  T"],ylabel="Departure (pp)")
    ax.axhline(0,c=I,lw=.65)
    ax.axvline(1.5,c=L,lw=.54)
    for j,((w,cal),df) in enumerate(data.groupby(["W","calibration"])):
        n=df.settled.sum()
        ep=df.endpoint.sum()*100/n
        proj=df.projection.sum()*100/n
        delta=df.timeouts.sum()*100/n-5
        assert np.isclose(ep+proj,delta,atol=1e-10)
        for v,col in [(ep,B),(proj,O)]:
            ax.bar(j-.08,v,width=.49,color=col,edgecolor="none")
        if proj>0:
            ax.text(j-.08,proj+.112,"+"+fmt(proj,2),ha="center",va="center",size=7.7,color=O)
        ax.plot(j+.24,delta,"D",color=I,mec=W,mew=.5,ms=5.8)
    c.legend([("Endpoint",dict(marker="s",color=B,ls="none",ms=6)),
              ("Projection",dict(marker="s",color=O,ls="none",ms=6)),
              ("Sum",dict(marker="D",color=I,ls="none",ms=4.8))],129,9.15,1.2,7.9)
    c.save("calibration")

def joint():
    c=Chart(60.5)
    c.head(1.0,3.0,"a","Completion by attempt")
    c.head(66.2,3.0,"b","Completed jobs")
    c.head(129.5,3.0,"c","Timeout risk")
    pb=seed_statistics()
    effects=frame(analysis/"fate_intervals.csv").set_index(["comparator","outcome"])
    ax=c.axes(21.8,10.3,37.7,37.5,"x")
    forest(ax,2,["Fixed 0.5 s","Fixed 1.5 s"])
    ax.set(xlim=(-2.55,2.55),xticks=[-2,-1,0,1,2],xlabel="Change (tasks)")
    for j,arm in enumerate(["Static05","Static15"]):
        for k,job in enumerate(["first","recovered"]):
            r=effects.loc[arm,job]
            ci(ax,j+(-.19 if not k else .19),r.estimate,r.lo,r.hi,[B,O][k],markers[k],bool(k),5.45,1.45)
            ax.text(r.estimate,j+(-.35 if not k else .35),("+" if r.estimate>0 else "")+fmt(r.estimate,2),
                    ha="center",va="center",color=[B,O][k],size=7.5)
    c.legend([("First",key(0,False,False)),("Retry",key(1,True,False,c=O))],36.7,7.44,1.1,7.75)
    names=["Fixed 0.5 s","Fixed 1.5 s","Site first","Peer only","Intention","Hetero + fixed"]
    for j,metric in enumerate(["C","risk_pct"]):
        ax=c.axes(88.5 if not j else 129.6,10.3,35.6 if not j else 47.4,37.5,"x")
        forest(ax,6,names if not j else None)
        ax.axhspan(-.58,1.5,color=PALE,zorder=-3)
        ax.set(xlim=(-1.25,7.9) if not j else (-34.5,4.1),
               xticks=[0,2,4,6] if not j else [-30,-20,-10,0],xlabel=["Change (tasks)","Change (pp)"][j])
        for i,arm in enumerate(["Static05","Static15","Eager","P2P","Intention","Hetero"]):
            r=pb.loc["7c","all","reference","FullStack",arm,metric]
            ci(ax,i,r.delta,r.ci_low,r.ci_high,[B,T][j],["o","D"][j],False,4.5,1.35)
            if not j and i<2:
                ax.text(7.72,i,f"{fmt(r.delta,2)} [{fmt(r.ci_low,2)}, {fmt(r.ci_high,2)}]",
                        ha="right",va="center",size=7.65,color=B,bbox=dict(facecolor=PALE,edgecolor="none",pad=.2))
    c.save("joint_outcomes")

if __name__=="__main__":
    choices=[windows,retries,feedback,order,accounting,joint]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only",type=int,nargs="+",choices=range(5,11))
    for i in parser.parse_args().only or range(5,11):
        choices[i-5]()

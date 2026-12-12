"""Data figures. All panels are built directly from released observations or paired estimates."""
import gzip, json
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from records import A,B,ROOT,OUTPUT,a,b,pa,pb,missions,replay,load,frame

T="#00736B"; U="#285987"; O="#BD4B19"; I="#172E40"; G="#607384"; P="#73568D"
lite="#DFE7EB"
cols=(T,U,O,P,G,I)
marks="os^DPX"
dashes=["-","--","-.",":",(0,(4,1,1,1)),(0,(1,1))]
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
    "font.size":8,"pdf.fonttype":42,"axes.labelcolor":I,"xtick.color":I,"ytick.color":I,
    "text.color":I,"axes.edgecolor":G,"axes.spines.top":False,"axes.spines.right":False,
    "axes.linewidth":.6,"xtick.major.size":2.5,"ytick.major.size":2.5,"xtick.major.width":.6,
    "ytick.major.width":.6,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"legend.frameon":False,
    "axes.titlesize":8.6,"axes.titleweight":"bold","axes.titlepad":6,"legend.fontsize":7.5,
    "lines.markersize":4.2,"lines.linewidth":1.35,"axes.axisbelow":True})
def canvas(height,width=180):
    return plt.figure(figsize=(width/25.4,height/25.4))
def panel(f,x,y,w,h,title="",grid="y"):
    ax=f.add_axes([x,y,w,h])
    if title: ax.set_title(title,loc="left")
    if grid: ax.grid(axis=grid,color=lite,lw=.5)
    return ax
def finish(f,name,supp=False):
    path=OUTPUT/"figures"/("supp" if supp else "data")
    path.mkdir(exist_ok=True,parents=True)
    f.canvas.draw()
    # Visible labels must fit on the physical artboard, including the numeric columns.
    for obj in f.findobj(mpl.text.Text):
        if not obj.get_visible() or not obj.get_text(): continue
        bb=obj.get_window_extent(f.canvas.get_renderer())
        if bb.x0 < -1 or bb.x1>f.bbox.x1+1 or bb.y0 < -1 or bb.y1>f.bbox.y1+1:
            print("Check bounds",name,obj.get_text(),[round(v) for v in bb.extents])
    f.savefig(path/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None},dpi=450)
    plt.close(f)
def line(ax,x,y,j,label=None,**kw):
    ax.plot(x,y,marker=marks[j],c=cols[j],ls=dashes[j],label=label,**kw)
def header(f,items,y=.99):
    f.legend(handles=[Line2D([],[],color=cols[i],marker=marks[i],ls=dashes[i],label=t)
                      for i,t in items],loc="upper center",ncol=len(items),bbox_to_anchor=(.5,y),
             borderaxespad=0,columnspacing=1.4,handletextpad=.4)
def interval(ax,y,row,j=0):
    d,l,h=(row.effect,row.lo95,row.hi95) if "effect" in row else (row.delta,row.ci_low,row.ci_high)
    left,right=ax.get_xlim()
    assert left < l <= d <= h < right, (l,d,h,left,right)
    ax.plot([l,h],[y,y],color=cols[j],lw=1.1,marker="|",mew=.72,ms=5,zorder=3)
    # A tick preserves the ends of an interval narrower than a normal point.
    if (h-l)*ax.get_position().width*ax.figure.get_figwidth()*72/(right-left)<8:
        ax.plot(d,y,"|",mew=1.25,ms=7,color=cols[j],zorder=4)
    else:
        ax.plot(d,y,marks[j],mec="white",mew=.32,ms=4.35,color=cols[j],zorder=4)
    return d,l,h
def forest(ax,n,labels=None):
    ax.set_yticks(range(n),labels or [""]*n)
    ax.set_ylim(n-.48,-.52)
    ax.tick_params(axis="y",length=0,pad=5)
    ax.spines["left"].set_visible(False)
    ax.axvline(0,color=G,ls="--",lw=.8)
def ink(ax,y,txt,x=1.04,**kw):
    ax.text(x,y,txt,transform=ax.get_yaxis_transform(),va="center",fontsize=7.55,**kw)
def rounded(d,n=2):
    return Decimal(f"{d:.10f}").quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP)
def signed(d):
    return f"{rounded(d):+.2f}".replace("-","−")
def tabletext(d,l,h):
    return f"{signed(d)}   [{rounded(l):.2f}, {rounded(h):.2f}]".replace("-","−")
topos=["chain3","forkjoin","chain4","chain5","diamond"]
tn=["Chain 3","Join","Chain 4","Chain 5","Diamond"]
def case():
    f=canvas(70)
    ax=panel(f,.055,.185,.273,.702,"a   Approach to task 3",None)
    ax.set_aspect("equal")
    ax.set(xlim=(0,16),ylim=(0,16),xticks=[0,4,8,12,16],yticks=[0,4,8,12,16],xlabel="Position (m)",ylabel="Position (m)")
    for side in ("top","right"): ax.spines[side].set_visible(True)
    ar=replay["arena"]
    for x,y,w,h in ar["wall_boxes_cx_cy_hx_hy"][:3]:
        ax.add_patch(Rectangle((x-w,y-h),2*w,2*h,color="#B5C4CB",lw=0))
    site=ar["tasks"][3]["position"]
    ax.add_patch(Circle(site,.75,fc="#CDEAE4",ec=T,lw=1))
    fr=replay["policies"]["sr_dcf"]["frames"]
    for rid,start,m in [(2,0,"o"),(4,7,"s")]:
        xy=np.array([[z["robots"][rid][v] for v in ["x","y"]] for z in fr[:19]])
        assert all(z["robots"][rid]["intention"]==3 for z in fr[start:11])
        for q,c,ls in [(xy[start:12],U,"--"),(xy[11:],T,"-")]:
            ax.plot(*q.T,c=c,ls=ls,marker=m,ms=2.6,lw=1.15)
        ax.plot(*xy[11],marker=m,ms=5.6,mew=1.1,mfc="white",mec=T)
        ax.annotate(f"R{rid}",xy[start],xytext=(-18,-4 if rid==2 else 4),textcoords="offset points",color=U,weight="bold")
    ax.annotate("Site",site,xytext=(12.3,2.4),color=T,arrowprops=dict(arrowstyle="-",color=T,lw=.65))
    g=panel(f,.516,.185,.463,.702,"b   Contracts for the same job","x")
    g.set(xlim=(0,26),ylim=(-.64,3.94),xticks=range(0,26,5),xlabel="Mission time (s)")
    g.set_yticks([3,2,1,0],["Route screen","Immediate auction","Patrol","SR-DCF"])
    g.tick_params(axis="y",length=0,pad=6)
    g.spines["left"].set_visible(False)
    for y,k in zip([3,2,1,0],["ScreenedAStar","NativeAuction","ScreenedPatrol","sr_dcf"]):
        cs=[c for c in replay["policies"][k]["contracts"] if c["task"]==3]
        if not cs: g.text(.4,y,"No award in 120 s",va="center",color=G,style="italic")
        for c in cs:
            x,e,j=c["start"],c["end"],c["first_joint"]
            fail=c["reason"]=="assembly_timeout"
            g.barh(y,(e if fail else j)-x,left=x,height=.30,ec=O if fail else U,fc="#F9EADF" if fail else "#DCE8F4",lw=.9)
            if fail: g.plot(e,y,"x",color=O,mew=1.5,ms=6,zorder=4)
            else:
                g.barh(y,e-j,left=j,height=.30,color=T)
                g.text(e,y+.255,f"{e:.2f} s",ha="right",va="bottom",fontsize=7.3,color=T)
    g.plot([11,11,19,19],[-.24,-.45,-.45,-.24],c=I,lw=.7)
    g.text(15,-.42,"8 s",ha="center",va="center",size=7,bbox=dict(fc="white",ec="none",pad=.3))
    g.legend(handles=[Line2D([],[],lw=4,color=U,label="Assembly"),Line2D([],[],lw=4,color=T,label="Service"),Line2D([],[],ls="",marker="x",color=O,label="Timeout")],loc="upper left",ncol=3,columnspacing=1.2,handlelength=1,handletextpad=.5,borderaxespad=.1)
    finish(f,"replay")

def staging():
    f=canvas(60,89)
    ax=panel(f,.285,.208,.683,.725,"", "x")
    labs=["A","Scarce AT","B","C1","6a, 8 s","6a, 16 s"]
    forest(ax,6,labs)
    rs=[pa.loc[1,s,"ablation","C","sr_dcf","no_staging"] for s in ("A","A scarce AT","B","C1")]
    rs.extend(pb.loc["6a","W="+s,"reference","sr_dcf","no_staging","C"] for s in ("8","16"))
    ax.set(xlim=(-.85,12),xticks=[0,3,6,9,12],xlabel="Completion gain (tasks per mission)")
    ax.axhline(3.5,c=lite,lw=.75)
    for j,r in enumerate(rs):
        d,l,h=interval(ax,j,r,int(j>=4))
        ax.text(h+.34 if j!=2 else l-.38,j,signed(d),ha="left" if j!=2 else "right",va="center",size=7.5)
    finish(f,"staging")

def health():
    f=canvas(56)
    ax=panel(f,.091,.24,.89,.60,grid="y")
    ax.axhline(0,color=G,lw=.85)
    ax.set(ylabel="Completion gain (tasks)",ylim=(-1,2.48),xlim=(-.52,6.52))
    ax.set_xticks(range(7),["None","15%","30%","Shift at 50 s","Two faults","Two faults\nsingle attempt","30%\nsingle attempt"])
    tests=0
    for j,fam in enumerate(("sr_dcf","fault_aware")):
        for i,s in enumerate(["C2-0","C2-15","C2-30","NS-1","NS-2","NS-2-Strict","Strict-30"]):
            r=pa.loc[3,s,"separation","C",fam+"/team-add-0.10-tight",fam+"/closed"]
            x=i+(j-.5)*.28
            assert ax.get_ylim()[0] < r.lo95 <= r.effect <= r.hi95 < ax.get_ylim()[1]
            ax.vlines(x,r.lo95,r.hi95,lw=1.4,color=cols[j])
            ax.plot(x,r.effect,marks[j],color=cols[j],ms=5.3,mec="white",mew=.4)
            if r.wilcoxon_holm<.05:
                tests+=1
                ax.text(x,r.hi95+.01,"*",ha="center",va="bottom",weight="bold",size=10)
    assert tests==3
    header(f,[(0,"Standard training"),(1,"Fault-aware training")])
    finish(f,"speed")
def wireless():
    f=canvas(67)
    x=np.arange(4)
    for j,(metric,title) in enumerate([("zombie_s","a   Idle grants (site-seconds per mission)"),("C","b   Completed tasks per mission")]):
        ax=panel(f,.08+.50*j,.355,.389,.402,title)
        sets=[f"matched R=8 p={p:.1f}" for p in (0,.2,.4,.6)]
        for meth,c in [("eager",2),("qf",0)]:
            line(ax,x,[a.loc[2,s,"sr_dcf/"+meth][metric] for s in sets],c)
        ax.set(xticks=x,xticklabels=["0%","20%","40%","60%"],xlim=(-.35,3.35))
        ax.set_ylim(bottom=-.035*ax.get_ylim()[1])
        for i,s in enumerate(sets):
            r=pa.loc[2,s,"primary",metric,"sr_dcf/qf","sr_dcf/eager"]
            ax.text(i,-.37,(f"{r.effect:+.3f}" if metric=="C" and i==0 else signed(r.effect)),transform=ax.get_xaxis_transform(),ha="center",va="center",weight="bold",size=7.2)
            ax.text(i,-.54,f"[{r.lo95:.2f}, {r.hi95:.2f}]" if metric=="C" else f"[{r.lo95:.1f}, {r.hi95:.1f}]".replace("-","−"),transform=ax.get_xaxis_transform(),ha="center",va="center",size=6.85)
    header(f,[(0,"Quorum first"),(2,"Site first")])
    f.text(.5,.012,"Packet loss     /     Rows below each axis give the paired difference and 95% interval",ha="center",va="bottom",size=7.6)
    finish(f,"order")

def grid(ax,v,labels,ylabels,cmap,low,high,signed_values=False):
    im=ax.imshow(v,aspect="auto",cmap=cmap,vmin=low,vmax=high,interpolation="nearest")
    for (i,j),z in np.ndenumerate(v):
        color=im.cmap(im.norm(z))
        linear=[c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4 for c in color[:3]]
        luminance=np.dot(linear,[.2126,.7152,.0722])
        white=1.05/(.05+luminance) > (.05+luminance)/.05
        txt=("—" if np.isnan(z) else (signed(z) if signed_values else f"{rounded(z,1):.1f}"))
        ax.text(j,i,txt,ha="center",va="center",size=7.6,color="white" if white and np.isfinite(z) else "black")
    ax.set_xticks(range(len(labels)),labels)
    ax.set_yticks(range(len(ylabels)),ylabels)
    ax.tick_params(length=0,pad=4)
    for x in np.arange(.5,len(labels)-1): ax.axvline(x,color="white",lw=1.3)
    for y in np.arange(.5,len(ylabels)-1): ax.axhline(y,color="white",lw=1.3)
    for s in ax.spines.values(): s.set_visible(False)
def precedence():
    f=canvas(46)
    meth=["sr_dcf","IntentionGreedyStaged","PCFARev","hetero_mrta"]
    for j,title in enumerate(["a   Retry completion (%)","b   Single attempt (%)","c   Descendants locked (%)"]):
        ax=panel(f,.145+j*.289,.187,.268,.625,title,None)
        z=np.array([[a.loc[4,s+(" soft" if j==0 else " strict"),m].rate if j<2 else
                     a.loc[4,s+" strict",m].locked_desc/n for s,n in zip(topos,[18,18,16,20,16])] for m in meth])
        grid(ax,z*100,["C3","Join","C4","C5","Dia."],["SR-DCF","Intention","PCFARev","Hetero"] if j==0 else [],
             LinearSegmentedColormap.from_list("tone",["#F4F7F8",T if j<2 else O]),0,100)
    finish(f,"precedence")

def streams():
    f=canvas(80)
    sel=missions.query("tier=='risk' and mode=='persist' and target==0.05")
    assert len(sel)==240
    for i,w in enumerate([8,16]):
        for j,cal in enumerate(["legacy","tight"]):
            x=np.arange(1,11)
            ax=panel(f,.092+.477*j,.581-.439*i,.388,.296,f"{'abcd'[2*i+j]}   {w} s, {cal}")
            sub=sel[(sel.W==w)&(sel.calibration==cal)]
            for _,d in sub.groupby(["layout","actor_seed"]):
                d=d.sort_values("seed")
                assert list(d.seed)==list(range(211,221))
                y=100*d.TO.cumsum()/d.contracts.cumsum()
                assert y.max()<10.01
                ax.plot(x,y,color="#A8BBC7",lw=.78)
            pooled=sub.groupby("seed")[["TO","contracts"]].sum().cumsum()
            y=100*pooled.TO/pooled.contracts
            assert np.isclose(y.iloc[-1],b.loc["risk",f"W={w}",cal+" persist 0.05"].risk_pct)
            ax.axhline(5,xmax=.84,ls="--",lw=.86,c=O)
            line(ax,x,y,j)
            ax.text(10.2,y.iloc[-1],f"{y.iloc[-1]:.2f}%",ha="left",va="center",size=7.5,color=cols[j],weight="bold")
            ax.set(ylim=(-.3,10),xlim=(.8,12),xticks=x,yticks=[0,5,10])
            if not j: ax.set_ylabel("Timeouts (%)")
            if i: ax.set_xlabel("Missions elapsed")
    finish(f,"streams")
def joint():
    f=canvas(61)
    for j,(metric,title) in enumerate([("C","a   Tasks per mission"),("risk_pct","b   Timeout risk (percentage points)")]):
        ax=panel(f,.162+.423*j,.149,.198,.687,grid="x")
        ax.set_xlim((-1,7.6) if not j else (-34,3))
        ax.set_xticks([0,3,6] if not j else [-30,-20,-10,0])
        forest(ax,6,["Site first","Peer only","Fixed 0.5 s","Fixed 1.5 s","Intention","Hetero + fixed"] if not j else [])
        f.text(.162+.423*j,.898,title,weight="bold",size=8.6)
        for y in [1.5,3.5]: ax.axhline(y,c=lite,lw=.7)
        for i,k in enumerate(["Eager","P2P","Static05","Static15","Intention","Hetero"]):
            r=pb.loc["7c","all","reference","FullStack",k,metric]
            ink(ax,i,tabletext(*interval(ax,i,r,j)))
    finish(f,"combined")
if __name__=="__main__":
    for fun in [case,staging,health,wireless,precedence,streams,joint]: fun()

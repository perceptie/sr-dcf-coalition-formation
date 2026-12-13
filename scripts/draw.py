"""Redraw the graphical abstract and Figs. 1–4 as editable native objects.

All locations in the replay come from archived physical state, sampled at 1 Hz.
The route segments connect successive observations. Robot icons are enlarged.
Run from any directory. PDF export requires soffice and Arial. The abstract
previews use Poppler pdftoppm.
"""
from math import cos, sin, pi, atan2, hypot
from pathlib import Path
import shutil
import subprocess
import tempfile
import argparse
import numpy as np
from drawingml import Sheet
from records import OUTPUT,replay,missions

I="172F48"; G="53687A"; K="344D61"; L="C0CDD5"; PALE="EFF4F7"; W="FFFFFF"
B="245D9B"; B2="8AB8DC"; B3="D8E9F6"; T="008176"; TE="005F58"; T2="77C6B7"; T3="DBF2ED"
O="BF502B"; O2="EDA367"; O3="FCE5D5"; GOLD="E49A32"; GR="99ABBA"
OUT=OUTPUT/"figures/diagrams"
OUT.mkdir(parents=True,exist_ok=True)
ARENA=replay["arena"]
LOG=replay["policies"]["sr_dcf"]
TASK=3
SITE=ARENA["tasks"][TASK]["position"]
EVENT=next(r for r in LOG["contracts"] if r["task"]==TASK)
STARTS={2:0,4:7}
TB=int(EVENT["start"])
assert TB==11 and EVENT["team"]==list(STARTS)
assert replay["frame_hz"]==1 and replay["physics_hz"]==60 and replay["W"]==8
assert max(EVENT["arrivals"].values())==EVENT["joint"]
for j,start in STARTS.items():
    for f in LOG["frames"][start:TB]:
        assert f["robots"][j]["intention"]==TASK and f["robots"][j]["lock"]<0

def loc(j,t):
    f=LOG["frames"][t]
    q=f["robots"][j]
    assert q["id"]==j and f["t"]==t
    return q["x"],q["y"]

def mix(a,b,t):
    return "".join("%02X"%round(int(a[i:i+2],16)*(1-t)+int(b[i:i+2],16)*t) for i in (0,2,4))

def head(p,x,y,letter,label,w):
    p.text(x,y,letter,10,I,True,4.6,"l",name="Panel label")
    p.text(x+5.4,y,label,9,I,True,w,"l",name="Panel heading")

def cross(p,x,y,r=1.1,c=O,w=1.15):
    with p.group("Timeout"):
        for dy in (-r,r):
            p.rule(x-r,y-dy,x+r,y+dy,W,w+1.15)
        for dy in (-r,r):
            p.rule(x-r,y-dy,x+r,y+dy,c,w)

def bot(p,x,y,r=2.3,c=B,tilt=.74,angle=0):
    """A schematic wheeled base. The anchor is the floor centre."""
    d=r*.46
    with p.group("Mobile robot"):
        p.dot(x,y,r*1.08,K,None,ry=r*tilt)
        for s in [-1,1]:
            p.box(x+s*.80*r-.30*r,y-.38*r,.60*r,.7*r,I,name="Wheel")
        p.dot(x,y-d*.45,r,mix(c,I,.5),W,.35,ry=r*tilt)
        p.dot(x,y-d,r,c,W,.58,ry=r*tilt)
        p.dot(x,y-d,.64*r,W,ry=.64*r*tilt)
        p.dot(x,y-d-r*.12,.45*r,I,ry=.45*r*tilt)
        p.dot(x+r*.1,y-d-r*.23,r*.17,T2,ry=r*.17*tilt)

def disc(p,x,y,r,ry,active=False):
    with p.group("Service disk"):
        p.dot(x,y,r*1.38,T3 if active else O3,W,.5,ry=r*1.38*ry)
        p.dot(x,y,r,None,T if active else O,1.05,ry=r*ry,dash="solid")
        p.dot(x,y,r*.34,T if active else O,None,ry=r*.34*ry)

def board(p,ox,oy,width,oblique=True):
    """Parallel projection of the square floor and measured wall footprints."""
    a=cos(.475) if oblique else 1.
    b=sin(.475) if oblique else 0.
    k=.72 if oblique else 1.
    scale=width/((a+b)*ARENA["size_m"])
    def mapxy(x,y,h=0):
        return (ox+scale*(a*x+b*y),oy+scale*k*(b*x+a*(16-y))-h)
    def base(x1,y1,x2,y2,h,z,c1,c2,c3):
        q=[mapxy(x,y,z) for x,y in [(x1,y1),(x2,y1),(x2,y2),(x1,y2)]]
        u=[(x,y-h) for x,y in q]
        if h:
            for j,shade in [(0,c1),(1,c2)]:
                p.poly([q[j],q[j+1],u[j+1],u[j]],shade,name="Front face")
        p.poly(u,c3,"AABCCB" if h else "95A9B9",.43,name="Top face")
    with p.group("Floor, 16 m square"):
        base(0,0,16,16,1.2 if oblique else 0,-1.2 if oblique else 0,"B9CAD6","8CA2B5","F1F5F8")
        for t in range(2,16,2):
            p.line([mapxy(0,t),mapxy(16,t)],"DDE7ED",.36)
            p.line([mapxy(t,0),mapxy(t,16)],"DDE7ED",.36)
    for cx,cy,hx,hy in ARENA["wall_boxes_cx_cy_hx_hy"][:3]:
        with p.group("Aisle wall"):
            if oblique:
                p.poly([mapxy(x,y) for x,y in [(cx+hx,cy-hy),(cx-hx,cy-hy),(cx-hx-.52,cy-hy+.5),
                              (cx-hx-.52,cy+hy+.5),(cx+hx-.52,cy+hy+.5),(cx+hx,cy+hy)]],"D1DFE7",name="Wall shadow")
            base(cx-hx,cy-hy,cx+hx,cy+hy,1.95 if oblique else 0,0,"6F8294","91A6B9",
                 "B6C9D8" if oblique else "9CAFC1")
    return mapxy,scale,k

def tracks(p,xy,t,weight=1.8):
    for j,start in STARTS.items():
        with p.group("R%d trajectory"%j):
            points=[xy(*loc(j,z)) for z in range(start,t+1)]
            if len(points)>1:
                p.line(points,W,weight+1.55,name="Route halo")
                p.line(points[:TB-start+1],B,weight,"sysDash","Approach")
            x,y=points[0]
            p.dot(x,y,.94,B,W,.5,"Start")
            if t>TB:
                p.line(points[TB-start:],T,weight+.14,name="Bound motion")
            if t>=TB:
                p.dot(*xy(*loc(j,TB)),1.22,W,T,1.28,"First binding")

def abstract():
    p=Sheet(180,72,"Staging, commitment and assembly")
    for idx,(t,label,c) in enumerate([(7,"Stage",B),(11,"Bind",TE),(18,"Assembled by",TE)]):
        x=30+idx*60
        with p.group(f"{t} s position"):
            p.text(x,4.0,f"{label}   {t} s",13.0,c,True,55,name="Panel heading")
            xy,s,k=board(p,x-27.7,10,55.4)
            disc(p,*xy(*SITE),s*.75,k,t==18)
            tracks(p,xy,t,2.15)
            if t<18:
                for j in STARTS:
                    bot(p,*xy(*loc(j,t)),2.18,c)
            else:
                for j in STARTS:
                    p.dot(*xy(*loc(j,t)),.78,TE if j==2 else T,W,.65,name="Robot R"+str(j))
            if idx!=2:
                p.arrow([(x+25,30),(x+34.5,30)],GR,1.65,2.75)
    with p.group("Mission time in seconds"):
        axis=lambda t: 10+160*t/(TB+replay["W"])
        p.rule(axis(0),60,axis(TB),60,B,2.35,"sysDash")
        p.rule(axis(TB),60,axis(19),60,T,2.5)
        joint=EVENT["joint"]
        x0,y0=axis(joint),60
        p.dot(x0,y0,2.65,TE,W,.75)
        p.line([(x0-1.27,y0),(x0-.36,y0+.93),(x0+1.25,y0-.99)],W,1.22)
        for t in [0,7,TB,19]:
            p.rule(axis(t),58.5,axis(t),61.5,I,1.0)
            p.text(axis(t),65.6,f"{t} s",10.8,I,t==TB,19)
        p.text((axis(TB)+axis(19))/2,55.5,"8 s assembly window",11.2,TE,True,63)
        p.text((axis(0)+axis(TB))/2,55.5,"Revisable approach",11.2,B,True,72)
    p.save(OUTPUT/"GA_graphical_abstract.pptx")

def replay_figure():
    p=Sheet(180,64,"One task, four allocation policies")
    head(p,.7,2.8,"a","Approach",38)
    head(p,54.2,2.8,"b","Task 3",35)
    head(p,143.7,2.8,"c","Full mission",30)
    xy,s,k=board(p,1.8,8.2,48.4,False)
    disc(p,*xy(*SITE),s*.75,k)
    tracks(p,xy,18,1.58)
    for j in STARTS:
        for t in (STARTS[j],TB):
            x,y=xy(*loc(j,t))
            if t!=TB:
                bot(p,x,y,1.66,B,.83)
                if j==2:
                    p.text(x+2.75,y+.75,"R2",8.0,B,True,7,"l")
                else:
                    p.text(x-2.70,y-.5,"R4",8.0,B,True,7,"r")
    x,y=xy(*SITE)
    p.text(x+4.9,y-1.1,"3",8.4,O,True,4)
    with p.group("Stage and bind key"):
        p.rule(1.8,60.6,6.9,60.6,B,1.8,"sysDash")
        p.text(8.4,60.6,"Staging",8,B,False,12.6,"l")
        p.dot(22.8,60.6,1.22,W,T,1.28,"First binding")
        p.text(25.3,60.6,"11 s",8,TE,False,6.5,"l")
        p.rule(33.7,60.6,38.8,60.6,T,1.8)
        p.text(40.5,60.6,"Bound",8,TE,False,11.2,"l")
    labels=[("ScreenedAStar","Route screen"),("NativeAuction","Immediate"),("ScreenedPatrol","Patrol"),("sr_dcf","SR-DCF")]
    X=lambda t: 77.8+2.49*t
    y0=16.3
    for t in range(0,26,5):
        p.rule(X(t),11.9,X(t),51.4,"D7E1E8",.5)
        p.text(X(t),54.7,str(t),7.8,G,width=6.5)
    p.rule(X(0),51.4,X(25),51.4,GR,.55)
    p.text(X(12.5),60.5,"Mission time (s)",8.35,I,width=35)
    p.box(77.8,7,5.4,2.3,B2)
    p.text(84.6,8.1,"Assembly",7.8,I,width=15,align="l")
    p.box(102.5,7,5.4,2.3,TE)
    p.text(109.1,8.1,"Service",7.8,I,width=14,align="l")
    cross(p,124.8,8.15,.91)
    p.text(127.5,8.1,"Timeout",7.8,I,width=13,align="l")
    p.rule(142.4,6.6,142.4,51.4,L,.6)
    for anchor,title in [(149.4,"C"),(161.1,"TO"),(178.7,"Dist. (m)")]:
        p.text(anchor,8.1,title,8,G,True,13,"r")
    for i,(arm,title) in enumerate(labels):
        policy=replay["policies"][arm]
        row=missions.loc[(missions.tier=="6a")&(missions.layout==replay["layout"])&
                         (missions.seed==replay["seed"])&(missions.W==replay["W"])&
                         (missions.actor_seed==int(policy.get("actor_seed") or 0))&(missions.arm==arm)]
        assert len(row)==1 and row.iloc[0].scenario_sha256==policy["scenario_sha256"]
        row=row.iloc[0]
        assert len(policy["contracts"])==row.contracts
        events=sorted([c for c in policy["contracts"] if c["task"]==TASK],key=lambda c:c["start"])
        y=y0+i*9.9
        with p.group(title):
            p.text(75.7,y,title,8.05,TE if i==3 else I,i==3,22.4,"r")
            if not events:
                p.rule(X(0),y,X(25),y,GR,.65,"sysDot")
                p.box(X(6),y-2,26,4,W)
                p.text(X(11.2),y,"No award",8.15,G,width=22)
            for e in events:
                start,end,joint=e["start"],e["end"],e["joint"]
                assert 0<=start<end<25
                p.box(X(start),y-1.9,X(joint or end)-X(start),3.8,B2,name="Assembly")
                if joint is not None:
                    p.box(X(joint),y-1.9,X(end)-X(joint),3.8,TE,name="Service")
            for e in events:
                if e["joint"] is None: cross(p,X(e["end"]),y,1.12)
            for a,value in [(149.4,str(int(row.C))),(161.1,str(int(row.TO))),(178.7,f"{row.Dist:.1f}")]:
                p.text(a,y,value,8.25,TE if i==3 else I,i==3,11.8,"r")
    p.save(OUT/"replay.pptx")

def motion():
    p=Sheet(180,34,"How an assembly attempt replaces unbound travel")
    for j in range(3):
        k=j+1
        offset=60*j
        b=max(0,20-k*8)
        with p.group(f"{k} attempts"):
            x=offset+8.3
            p.text(x,3.1,f"{k} attempt"+("s" if k>1 else ""),9.2,I,True,22,"l",name="Panel heading")
            p.text(x+46,3.1,f"{b} s unbound",8.65,B,True,23,"r")
            scale=4.82
            def pos(t):
                if t<=9: return (x+t*scale,10.8)
                if t<11: return (x+9*scale,10.8+(t-9)*scale)
                return (x+(20-t)*scale,10.8+2*scale)
            p.box(x-3.8,6.9,9*scale+7.6,17.5,PALE,name="Ideal corridor")
            p.box(x-3.8,14.05,8.57*scale+3.8,3.15,"AEBECB",name="Divider")
            for t in range(20):
                if t<b:
                    p.line([pos(t),pos(t+1)],B,1.5,"sysDash","Unbound")
                else:
                    p.line([pos(t),pos(t+1)],T,1.7,name="Bound")
            for t in range(21):
                if t!=0 and t!=20:
                    p.dot(*pos(t),.46,W,B if t<b else T,.62,"One metre")
            bot(p,*pos(0),1.99,B if b>0 else T,.86)
            disc(p,*pos(20),1.82,.91)
            for t in range(b,20,8):
                u,v=pos(t)
                if t==b:
                    if t: p.dot(u,v,1.12,W,TE,1.1,"Bind")
                else:
                    cross(p,u,v,1.14)
    p.rule(60,2,60,24.4,L,.45)
    p.rule(120,2,120,24.4,L,.45)
    p.rule(20,29.8,28,29.8,B,1.6,"sysDash")
    p.text(30.2,29.8,"Unbound",8.5,I,width=17,align="l")
    p.dot(55,29.8,1.12,W,TE,1.1)
    p.text(58.3,29.8,"Bind",8.5,I,width=12,align="l")
    p.rule(81.7,29.8,89.7,29.8,T,1.75)
    p.text(92,29.8,"Bound",8.5,I,width=15,align="l")
    cross(p,116,29.8,1.23)
    p.text(119.4,29.8,"Timeout and renewal",8.5,I,width=39,align="l")
    p.save(OUT/"attempts.pptx")

def block(p,x,y,c,n=4,w=11,h=2.7,shift=.6):
    with p.group("Feature channels"):
        for i in reversed(range(n)):
            d=i*shift
            p.box(x+d,y-d,w,h,mix(c,W,min(.82,.18+.14*i)),W,.34,name="Feature vector")
            for j in range(1,6):
                p.rule(x+d+j*w/6,y-d,x+d+j*w/6,y+h-d,W,.35)

def method():
    p=Sheet(180,72,"From a revisable intention to a team proposal")
    head(p,.6,3,"a","Local scene",30)
    head(p,43.8,3,"b","Heterogeneous attention",53)
    head(p,109,3,"c","Pointer",23)
    head(p,140,3,"d","Arrival test",31)
    with p.group("Illustrative subset at 7 s"):
        xy,s,k=board(p,1.1,9.35,36,False)
        for task in [1,3]:
            x,y=xy(*ARENA["tasks"][task]["position"])
            p.diamond(x,y,2.15,O if task==3 else GOLD,W,.76,"Candidate task")
            p.text(x+(3.38 if task==3 else .1),y-(.1 if task==3 else 4.05),str(task),7.55,O,True,4.5)
        for j in (0,2,4):
            x,y=xy(*loc(j,7))
            bot(p,x,y,1.70,B if j!=0 else G,.80)
            if j==0: p.text(x+3,y-.32,"R0",7.65,I,False,6.5,"l")
            if j==2: p.text(x-3.2,y,"R2",7.65,B,True,6.5,"r")
            if j==4: p.text(x-2.5,y-.7,"R4",7.65,B,True,6.5,"r")
        p.text(19.1,49.3,"7 s",8.2,G,True,12)
    p.arrow([(38.6,27),(42.5,27)],GR,.95,1.5)
    # Robot and task glyphs persist from the graph to the eligible-team test.
    with p.group("Typed edges and feature channels"):
        rpos=[(48.0,13.8),(48.0,22.1),(48.0,30.4)]
        tpos=[(62.4,18.0),(62.4,27.1)]
        for i,r in enumerate(rpos):
            for j,t in enumerate(tpos):
                p.line([r,t],T if (i,j)==(1,1) else L,1.62 if (i,j)==(1,1) else .71)
        for i,r in enumerate(rpos):
            p.dot(*r,2.05,G if i==0 else B,W,.6,"Robot")
        for j,t in enumerate(tpos):
            p.diamond(*t,2.45,O if j else GOLD,W,.6,"Task")
        p.text(48,9,"15",7.65,B,True,6)
        p.text(62.4,12.65,"26",7.65,O,True,6)
        p.rule(55.2,24.75,55.2,37.25,T,.65,"sysDash")
        block(p,49.3,38.5,T,3,10.5,2.55,.68)
        p.text(55.2,45.2,"Edge  14",7.9,TE,True,18)
    with p.group("Within-type and cross-type updates"):
        left,right=72.2,91
        p.arrow([(50.4,13.8),(55,13.8),(55,10.2),(68.4,10.2),(68.4,16.2),(71.55,16.2)],B,.73,1.28)
        p.arrow([(64.95,27.1),(69.55,27.1),(69.55,37.15),(71.55,37.15)],O,.73,1.18)
        for y,c in [(15,B),(35.8,O)]:
            p.arrow([(left+11.9,y+.3),(right-1.2,y+.3)],G,.8,1.45)
            block(p,left,y,c,3,10,3.15)
            block(p,right,y,c,4,10,3.15)
        p.arrow([(75,13),(75,10.2),(81.6,10.2),(81.6,13.1)],B,.75,1.08)
        p.arrow([(75,39.7),(75,42.2),(81.6,42.2),(81.6,39.5)],O,.75,1.08)
        p.text(78,25.8,"Self × 2",7.65,K,False,15)
        p.arrow([(94.1,18.5),(94.1,33.2)],B,1.15,1.8)
        p.arrow([(99.2,33.1),(99.2,18.8)],O,1.15,1.8)
        p.text(96.5,10.1,"Cross × 2",7.65,K,False,18.5)
        p.rule(68.4,31.35,70.75,31.35,W,2.4)
        p.arrow([(61.2,39.6),(66.4,39.6),(66.4,31.35),(91.8,31.35)],T,.9,1.5)
        p.text(90.9,45.35,"Bias + value",7.8,TE,True,24)
        p.text(82.75,49.3,"4 heads",7.85,G,False,20)
    p.arrow([(104.2,26.5),(109.3,26.5)],GR,1.0,1.6)
    with p.group("Select and approach"):
        x=122
        for j,(dx,title) in enumerate([(-9.2,"1"),(0,"3"),(9.2,"Hold")]):
            p.text(x+dx,10.1,title,7.75,TE if j==1 else G,j==1,9)
            if j<2:
                p.diamond(x+dx,15.7,2.55,O if j else L,W,.5,"Selected target" if j else "Skill mask")
                if not j:
                    p.rule(x+dx-1.95,17.65,x+dx+1.95,13.75,G,.9)
            else:
                p.dot(x+dx,15.7,2.18,W,G,.85,"Hold option")
                p.rule(x+dx-1.14,15.7,x+dx+1.14,15.7,G,1.0)
            if j==1: p.arrow([(x,27.2),(x,19.6)],T,1.36,1.84)
            elif j==2: p.rule(x,27.2,x+dx,19,G,.67,"sysDash")
        bot(p,x,28.4,2.42,B,.79)
        p.text(x-4.3,27.45,"R2",7.65,B,True,6.0,"r")
        # Actual 7-to-11 second path segments are shown at a larger scale.
        for j in (2,4):
            coords=[loc(j,t) for t in range(7,12)]
            x1,y1=coords[0]
            path=[(117.0+(j-2)*5.6+3.2*(u-x1),34.1-3.2*(v-y1)) for u,v in coords]
            p.line(path,B,1.45,"sysDash")
            p.dot(*path[0],.88,B,W,.37)
            p.dot(*path[-1],1.18,W,T,1.05)
        p.text(x,49.3,"7–11 s",8.15,G,True,15)
    p.arrow([(135.4,26.5),(139.2,26.5)],GR,1,1.5)
    with p.group("Static decision at 11 s"):
        x=149.5
        scale=3.38
        cutoff=replay["W"]-replay["delta"]
        p.text(x+scale*cutoff,10.3,"7.5 s",7.85,I,True,10)
        p.rule(x+cutoff*scale,13,x+cutoff*scale,34,I,.75,"sysDash")
        for j,(member,time) in enumerate(zip(EVENT["team"],EVENT["nominal"])):
            y=17.7+j*11.6
            p.text(x-2,y,f"R{member}",7.85,B,True,7,"r")
            p.box(x,y-2,scale*8,4,PALE)
            p.box(x,y-2,scale*time,4,T2)
            p.text(x+scale*time-1.4,y,f"{time:.2f}",7.5,I,True,10.2,"r")
            assert time<cutoff
        p.rule(x,34,x+8*scale,34,GR,.55)
        p.text(x,36.9,"0",7.55,G,False,4)
        p.text(x+8*scale,36.9,"8 s",7.55,G,False,6.5)
        for j,member in enumerate(EVENT["team"]):
            for k,flag in enumerate(ARENA["skills"][member]):
                p.box(143+4*k,40.7+j*3.68,3.4,3.05,B if flag else PALE,W,.35,"Skill")
        p.arrow([(160,44),(166,44)],G,.8,1.25)
        p.diamond(171.2,44,3.45,T,W,.45,"Eligible team")
        p.text(158.85,50.5,"Team proposal",8.05,TE,True,29)
    p.rule(1.1,54.2,178.5,54.2,L,.55)
    with p.group("Adaptive alternative, attached only to the arrival test"):
        p.text(1.05,62.6,"Adaptive gate",8.45,TE,True,24.5,"l")
        for j in range(4):
            p.dot(28+j*3.6,59.65,.63,mix(B,W,(3-j)*.17))
        p.text(42.6,59.6,"Observed speed",7.95,I,width=29,align="l")
        for j in range(5):
            p.box(27.45+j*2.38,64.9,1.88,2.34,mix(T,W,.14*j),name="Queue entries")
        p.text(42.6,66.2,"Settled residuals",7.95,I,width=28,align="l")
        p.arrow([(68.4,59.65),(73.5,59.65)],B,.76,1.4)
        p.arrow([(68.4,66.2),(73.5,66.2)],T,.76,1.4)
        p.text(76,59.65,"Travel estimate",8,B,True,28.5,"l")
        p.text(76,66.2,"Team margin",8,TE,True,28.5,"l")
        p.line([(103,59.65),(107,59.65),(107,66.2),(103,66.2)],G,.72)
        p.arrow([(107,62.9),(112.2,62.9)],G,.8,1.55)
        p.text(115,62.9,"Time + margin ≤ W",8.15,TE,True,34.4,"l")
        p.arrow([(148.2,62.9),(167.9,62.9),(167.9,53.2)],T,.95,1.65)
    p.save(OUT/"architecture.pptx")

def protocol():
    p=Sheet(180,58,"Quorum first, then site acquisition")
    head(p,.6,2.9,"a","Quorum-first exchange",48)
    head(p,108.4,2.9,"b","Clock uncertainty",46)
    with p.group("First successful exchange, no retries drawn"):
        x=[14,38,62,86]
        for k,(y,title) in enumerate([(14.5,"Peer"),(29.0,"Coordinator"),(43.5,"Site")]):
            p.text(21.95,y,title,8.25,I,True,21,"r")
            p.rule(24,y,103.5,y,L,.94)
        # Horizontal axis is time after the proposal. Example without loss.
        X=lambda u:28+u*72
        p.box(X(.2),13.86,X(1.)-X(.2),1.28,"CADFF1",name="Peer preparation")
        p.box(X(0),28.36,X(.8)-X(0),1.28,"CADFF1",name="Coordinator preparation")
        p.box(X(.6),42.86,103.5-X(.6),1.28,O2,name="Site held")
        p.box(X(.8),28.36,103.5-X(.8),1.28,T2,name="First member bound")
        p.box(X(1),13.86,103.5-X(1),1.28,T2,name="Peer bound")
        for i,(label,ys,ye,c) in enumerate([("Propose",29,14.5,B),("ACK",14.5,29,B),
                                            ("Acquire",29,43.5,O),("Grant",43.5,29,O),("Commit",29,14.5,TE)]):
            start=X(.2*i)
            end=X(.2*(i+1))
            bend=1 if ye>ys else -1
            p.arrow([(start,ys),(end-.72,ye-bend*.725)],c,1.07,1.7)
            p.dot(start,ys,.91,c,W,.37)
        p.arrow([(X(.8),29),(X(1.),43.5)],TE,.9,1.6)
        for x,y,label,c in [(31.3,10,"Propose",B),(50,10,"ACK",B),(63,48.25,"Acquire",O),
                            (80,48.25,"Grant",O),(94,10,"Commit",TE),(97.5,48.25,"Mark",TE)]:
            p.text(x,y,label,7.85,c,True,15)
        for t in [.8,1.]:
            p.dot(X(t),29 if t==.8 else 14.5,1.25,TE,W,.56,"Bound")
        p.text(85.6,23.9,"Bind",7.95,TE,True,11.3)
        p.rule(28,52.6,100,52.6,GR,.59)
        for i in range(6):
            p.rule(X(i*.2),51.6,X(i*.2),52.6,G,.5)
            p.text(X(i*.2),55.55,f"{i*.2:.1f}"+(" s" if i==5 else ""),7.55,G,width=8.6)
    p.rule(106.3,6.9,106.3,55.6,L,.58)
    with p.group("Authority in real time"):
        x=144.1
        p.box(x-12.2,15.9,12.2,25.2,"ECF4FA",name="Robot offset allowance")
        p.box(x,15.9,12.2,25.2,"FAF0E7",name="Site offset allowance")
        p.rule(x,13.6,x,46.8,I,.75,"sysDash")
        p.text(x,10,"Fᵣ + Δ = Fₛ − Δ",8.9,I,True,36)
        for c,side in [(B,-1),(O,1)]:
            p.rule(x+side*.8,18.5,x+side*12.2,18.5,c,.7)
            p.rule(x+side*12.2,17.5,x+side*12.2,19.5,c,.7)
            p.text(x+side*6.15,15.4,"Δ",7.6,c,False,4)
        p.text(111.6,22.45,"Old team",8,B,True,17.5,"l")
        p.rule(112,26.1,x,26.1,B,1.55)
        p.dot(x,26.1,1.42,W,B,1.08,"Open endpoint")
        p.rule(x,34.9,176.8,34.9,O,1.62)
        p.dot(x,34.9,1.42,O,W,.55,"Closed endpoint")
        p.text(176.8,39.2,"New grant",8,O,True,18,"r")
        p.arrow([(111.6,46.05),(177.25,46.05)],K,.67,1.55)
        for a,label in [(x-12.2,"Fᵣ"),(x+12.2,"Fₛ")]:
            p.rule(a,44.95,a,47.1,K,.6)
            p.text(a,50,label,8.6,I,width=7)
        p.text(x,54.3,"Real time",8.15,I,width=18)
    p.save(OUT/"protocol.pptx")

def convert(items):
    office=shutil.which("soffice")
    if not office:
        raise SystemExit("Install LibreOffice or use native PowerPoint PDF export.")
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([office,"-env:UserInstallation="+Path(d).resolve().as_uri(),"--headless",
                        "--convert-to","pdf","--outdir",d,*map(str,items)],check=True,capture_output=True)
        for f in items:
            t=f.with_suffix(".pdf")
            shutil.move(Path(d)/t.name,t)
            if f.name.startswith("GA_"):
                for width in (2500,500):
                    root=t.with_suffix("") if width==2500 else t.with_name(t.stem+"_500x200")
                    subprocess.run(["pdftoppm","-singlefile","-png","-scale-to-x",str(width),
                                    "-scale-to-y",str(width*2//5),str(t),str(root)],check=True)

if __name__=="__main__":
    funcs={"ga":(abstract,OUTPUT/"GA_graphical_abstract.pptx"),
           "f1":(replay_figure,OUT/"replay.pptx"),"f2":(motion,OUT/"attempts.pptx"),
           "f3":(method,OUT/"architecture.pptx"),"f4":(protocol,OUT/"protocol.pptx")}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only",nargs="+",choices=funcs)
    parser.add_argument("--no-pdf",action="store_true")
    options=parser.parse_args()
    keys=options.only or list(funcs)
    for key in keys:
        funcs[key][0]()
    if not options.no_pdf:
        convert([funcs[k][1] for k in keys])

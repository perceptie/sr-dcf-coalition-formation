"""Shared paper-size vector export. Dimensions are in mm from the top left."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.ticker import MaxNLocator
import numpy as np
from records import OUTPUT

B="#245D9B"; T="#008176"; O="#BF502B"; I="#172F48"; G="#53687A"
TE="#005F58"; P="#79568E"; PALE="#F1F5F8"; L="#CAD6DF"; W="#FFFFFF"
colors=[B,T,O,P,G,I]
markers=["o","s","^","D","v","P"]
lines=["-","--",(0,(4,1.8,1,1.8)),":",(0,(7,2)),(0,(1,1))]
font=next((n for n in ["Arial","Liberation Sans","DejaVu Sans"] if n in font_manager.get_font_names()),"DejaVu Sans")
plt.rcParams.update({"font.family":font,"font.size":8.15,"axes.labelsize":8.35,"axes.labelpad":3,
                     "axes.edgecolor":"#718494","axes.linewidth":.55,"axes.labelcolor":I,"text.color":I,
                     "xtick.labelsize":7.75,"ytick.labelsize":7.75,"xtick.color":G,"ytick.color":G,
                     "xtick.major.size":2.4,"ytick.major.size":2.4,"xtick.major.pad":2.5,"ytick.major.pad":2.5,
                     "xtick.major.width":.52,"ytick.major.width":.52,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.axisbelow":True,"axes.grid":False,
                     "grid.color":"#DFE7ED","grid.linewidth":.5,"pdf.fonttype":42,"ps.fonttype":42,
                     "pdf.compression":8,"mathtext.fontset":"stixsans","legend.frameon":False,
                     "lines.solid_capstyle":"round","savefig.facecolor":"white","figure.dpi":128})
def fmt(v,n=1):
    x=Decimal(f"{v:.10f}").quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP)
    return str(abs(x) if x==0 else x).replace("-","−")

def blend(c,lim=.5,d=W):
    return tuple((1-lim)*np.asarray(to_rgb(c))+lim*np.asarray(to_rgb(d)))

class Chart:
    def __init__(self,h,w=180):
        self.w=w
        self.h=h
        self.fig=plt.figure(figsize=(w/25.4,h/25.4))
    def axes(self,x,y,w,h,grid="y"):
        ax=self.fig.add_axes([x/self.w,1-(y+h)/self.h,w/self.w,h/self.h])
        if grid: ax.grid(axis=grid)
        return ax
    def note(self,x,y,label,size=8.1,color=I,bold=False,align="left",**kwargs):
        return self.fig.text(x/self.w,1-y/self.h,label,fontsize=size,color=color,ha=align,va="center",
                             weight="bold" if bold else "normal",**kwargs)
    def head(self,x,y,letter,label):
        self.note(x,y,letter,10,I,True)
        self.note(x+5.15,y,label,8.9,I,True)
    def legend(self,items,x,y,space=1.48,size=8.1):
        handles=[Line2D([0],[0],label=name,**props) for name,props in items]
        return self.fig.legend(handles=handles,loc="center",bbox_to_anchor=(x/self.w,1-y/self.h),
             ncols=len(handles),columnspacing=space,handletextpad=.54,handlelength=1.83,borderaxespad=0,
             borderpad=0,fontsize=size)
    def save(self,name,supp=False):
        self.fig.canvas.draw()
        renderer=self.fig.canvas.get_renderer()
        for art in self.fig.findobj(matplotlib.text.Text):
            if not art.get_text() or not art.get_visible(): continue
            q=art.get_window_extent(renderer)
            if min(q.x0,q.y0,self.fig.bbox.x1-q.x1,self.fig.bbox.y1-q.y1)<-1:
                raise ValueError((name,art.get_text(),q.bounds,self.fig.bbox.bounds))
        folder=OUTPUT/"figures"/("supp" if supp else "data")
        folder.mkdir(exist_ok=True,parents=True)
        self.fig.savefig(folder/(name+".pdf"),dpi=600,metadata={"CreationDate":None,
                 "Author":"Zixi Wang and Weimin Wu","Title":name.replace("_"," ").capitalize()})
        plt.close(self.fig)
        print(name,self.w,self.h,"mm",font)

def key(i=0,open_mark=False,curve=True,c=None,m=None):
    co=c or colors[i]
    return dict(color=co,lw=1.35,linestyle=lines[i] if curve else "none",
                marker=m or markers[i],ms=4.25,mfc=W if open_mark else co,
                mec=co if open_mark else W,mew=1.05 if open_mark else .47)
def forest(ax,n,names=None):
    ax.set_ylim(n-.42,-.58)
    ax.set_yticks(np.arange(n),names or [""]*n)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=4,labelcolor=I)
    ax.axvline(0,color="#71889B",lw=.8,ls=(0,(3,2)),zorder=1)
def ci(ax,y,center,low,high,c=B,m="o",opened=False,ms=4.8,width=1.35):
    assert low<=center+1e-8 and high>=center-1e-8
    ax.plot([low,high],[y,y],lw=width,color=blend(c,.20),zorder=2)
    ax.plot(center,y,marker=m,mfc=W if opened else c,mec=c if opened else W,mew=1 if opened else .45,
            color=c,ms=ms,zorder=4,ls="none")
def tiles(ax,data,cmap,low,high,labels,side=None,annotate=None):
    z=np.array(data,dtype=float)
    r,k=z.shape
    ax.grid(False)
    ax.set_xticks(range(k),labels)
    ax.set_yticks(range(r),side or [""]*r)
    ax.tick_params(length=0,labelcolor=I,pad=4)
    ax.tick_params(axis="x",top=True,bottom=False,labeltop=True,labelbottom=False)
    for s in ax.spines.values(): s.set_visible(False)
    im=ax.imshow(np.ma.masked_invalid(z),cmap=cmap,vmin=low,vmax=high,aspect="auto",interpolation="none")
    for t in np.arange(.5,r-1,1): ax.axhline(t,color=W,lw=1.2)
    for t in np.arange(.5,k-1,1): ax.axvline(t,color=W,lw=1.2)
    for i,j in np.ndindex(z.shape):
        if np.isnan(z[i,j]):
            ax.text(j,i,"—",ha="center",va="center",color=G)
        elif annotate:
            label=annotate(i,j,z[i,j])
            if not label: continue
            rgb=np.asarray(cmap((z[i,j]-low)/(high-low))[:3])
            Y=(np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)@[.2126,.7152,.0722])
            # Maximize contrast at the final text size. Reserve black for midtones.
            ink=I if Y>.32 else "#000000"
            dark=np.asarray(to_rgb(ink))
            Yi=(np.where(dark<=.04045,dark/12.92,((dark+.055)/1.055)**2.4)@[.2126,.7152,.0722])
            light_ratio=1.05/(Y+.05)
            dark_ratio=(Y+.05)/(Yi+.05)
            assert max(light_ratio,dark_ratio)>=4.5
            ax.text(j,i,label,ha="center",va="center",size=7.65,
                    color=W if light_ratio>=dark_ratio else ink)
    return im
def sequential(c):
    return LinearSegmentedColormap.from_list("seq",[blend(c,.95),blend(c,.62),c])
def colorbar(chart,im,x,y,w,h,ticks,vertical=False):
    axis=chart.axes(x,y,w,h,None)
    bar=chart.fig.colorbar(im,cax=axis,ticks=ticks,orientation="vertical" if vertical else "horizontal")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=1.8,pad=1.8,labelsize=7.5)
    return bar

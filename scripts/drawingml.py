"""Scientific illustrations in editable PowerPoint DrawingML.

Each panel uses paper dimensions in mm. Lines and fonts are in points.
The saved one-page blank master is reproducible with templates/master.mjs.
Its blank slide receives groups of individually named editable paths. No
Office installation or proprietary runtime is needed to create the files.
"""
from contextlib import contextmanager
from math import atan2, cos, sin, pi, hypot
from html import escape
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import re
import xml.etree.ElementTree as ET

MASTER = Path(__file__).parent / "templates/base.pptx"
A="http://schemas.openxmlformats.org/drawingml/2006/main"
P="http://schemas.openxmlformats.org/presentationml/2006/main"
def mm(n):
    return round(n*36000)
def pt(n):
    return round(n*12700)
def color(s):
    return s.lstrip("#").upper()
def fill(c):
    return (f'<a:solidFill><a:srgbClr val="{color(c)}"/></a:solidFill>' if c else '<a:noFill/>')
def pen(c,w,dash):
    if c is None or w<=0:
        return '<a:ln><a:noFill/></a:ln>'
    return (f'<a:ln w="{pt(w)}" cap="rnd" cmpd="sng">{fill(c)}'
            f'<a:prstDash val="{dash}"/><a:round/></a:ln>')
def xfrm(rect,group=False):
    l,t,w,h=map(mm,rect)
    w,h=max(1,w),max(1,h)
    dual=f'<a:chOff x="{l}" y="{t}"/><a:chExt cx="{w}" cy="{h}"/>' if group else ""
    return f'<a:xfrm><a:off x="{l}" y="{t}"/><a:ext cx="{w}" cy="{h}"/>{dual}</a:xfrm>'

class Sheet:
    def __init__(self,width,height,caption):
        self.w,self.h,self.caption=width,height,caption
        self.serial=1
        self.items=[]

    def identify(self,name):
        self.serial+=1
        return f'<p:cNvPr id="{self.serial}" name="{escape(name,quote=True)}"/>'

    @contextmanager
    def group(self,name):
        parent=self.items
        self.items=[]
        header=self.identify(name)
        yield
        assert self.items,name
        left=min(a[0] for a,_ in self.items)
        top=min(a[1] for a,_ in self.items)
        w=max(a[0]+a[2] for a,_ in self.items)-left
        h=max(a[1]+a[3] for a,_ in self.items)-top
        rect=left,top,w,h
        children="".join(it for _,it in self.items)
        self.items=parent
        self.items.append((rect,f'<p:grpSp><p:nvGrpSpPr>{header}<p:cNvGrpSpPr/><p:nvPr/>'
                           f'</p:nvGrpSpPr><p:grpSpPr>{xfrm(rect,True)}</p:grpSpPr>{children}</p:grpSp>'))

    def add(self,rect,layout,name,fc=None,ec=None,lw=.5,dash="solid",body=""):
        x,y,w,h=rect
        if min(x,y,w,h,self.w-x-w,self.h-y-h)<-.003:
            raise ValueError((self.caption,name,rect))
        geom=layout if layout.startswith("<") else f'<a:prstGeom prst="{layout}"><a:avLst/></a:prstGeom>'
        text=' txBox="1"' if body else ""
        self.items.append((rect,f'<p:sp><p:nvSpPr>{self.identify(name)}<p:cNvSpPr{text}/><p:nvPr/>'
             f'</p:nvSpPr><p:spPr>{xfrm(rect)}{geom}{fill(fc)}{pen(ec,lw,dash)}</p:spPr>{body}</p:sp>'))

    def poly(self,pts,fc=None,ec=None,lw=.65,name="Trace",dash="solid",closed=True):
        xs,ys=zip(*pts)
        l,t=min(xs),min(ys)
        w,h=max(xs)-l,max(ys)-t
        commands=[]
        for j,(x,y) in enumerate(pts):
            tag="lnTo" if j else "moveTo"
            commands.append(f'<a:{tag}><a:pt x="{mm(x-l)}" y="{mm(y-t)}"/></a:{tag}>')
        path="".join(commands)+("<a:close/>" if closed else "")
        geom=('<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/>'
              '<a:rect l="l" t="t" r="r" b="b"/><a:pathLst>'
              f'<a:path w="{max(1,mm(w))}" h="{max(1,mm(h))}">{path}</a:path></a:pathLst></a:custGeom>')
        self.add((l,t,w,h),geom,name,fc,ec,lw,dash)
    def line(self,pts,c="23384E",w=.7,dash="solid",name="Line"):
        self.poly(pts,None,c,w,name,dash,False)
    def rule(self,x,y,x2,y2,c="23384E",w=.7,dash="solid",name="Rule"):
        self.line([(x,y),(x2,y2)],c,w,dash,name)
    def arrow(self,pts,c="23384E",w=.85,size=1.7,dash="solid",name="Direction"):
        (x0,y0),(x,y)=pts[-2:]
        v=hypot(x-x0,y-y0)
        assert v>0
        a,b=(x-x0)/v*size,(y-y0)/v*size
        with self.group(name):
            self.line([*pts[:-1],(x-a*.66,y-b*.66)],c,w,dash,name+" shaft")
            self.poly([(x,y),(x-a+b*.44,y-b-a*.44),(x-a-b*.44,y-b+a*.44)],c,name=name+" tip")
    def box(self,x,y,w,h,fc=None,ec=None,lw=.55,name="Field",dash="solid"):
        self.add((x,y,w,h),"rect",name,fc,ec,lw,dash)
    def dot(self,x,y,r,fc,ec=None,lw=.5,name="Point",ry=None,dash="solid"):
        ry=r if ry is None else ry
        self.add((x-r,y-ry,2*r,2*ry),"ellipse",name,fc,ec,lw,dash)
    def diamond(self,x,y,r,fc,ec=None,lw=.55,name="Site"):
        self.add((x-r,y-r,2*r,2*r),"diamond",name,fc,ec,lw)
    def text(self,x,y,s,size=8.3,c="192E43",bold=False,width=None,align="c",font="Arial",
             italic=False,name=None):
        # Center coordinates except for a left- or right-aligned text anchor.
        assert "\n" not in s
        w=width if width is not None else max(3.6,len(s)*size*.215+1.8)
        h=size*.47
        left=x-{"l":0,"c":w/2,"r":w}[align]
        align={"c":"ctr","l":"l","r":"r"}[align]
        chars=(f'<a:r><a:rPr lang="en-US" sz="{round(size*100)}" b="{int(bold)}" i="{int(italic)}"'
               f' kern="1200">{fill(c)}<a:latin typeface="{font}"/><a:ea typeface="{font}"/>'
               f'<a:cs typeface="{font}"/></a:rPr><a:t>{escape(s)}</a:t></a:r>')
        body=('<p:txBody><a:bodyPr wrap="none" anchor="ctr" lIns="0" tIns="0" rIns="0" bIns="0">'
              f'<a:noAutofit/></a:bodyPr><a:lstStyle/><a:p><a:pPr algn="{align}">'
              '<a:lnSpc><a:spcPct val="100000"/></a:lnSpc><a:spcBef><a:spcPts val="0"/></a:spcBef>'
              '<a:spcAft><a:spcPts val="0"/></a:spcAft><a:buNone/></a:pPr>'
              f'{chars}<a:endParaRPr lang="en-US" sz="{round(size*100)}"/></a:p></p:txBody>')
        self.add((left,y-h/2,w,h),"rect",name or s,body=body)

    def save(self,target):
        scene="".join(s for _,s in self.items)
        with ZipFile(MASTER) as base, ZipFile(target,"w") as dest:
            for name in base.namelist():
                data=base.read(name)
                if name=="ppt/slides/slide1.xml":
                    slide=data.decode("utf-8-sig").replace("<p:sld ",f'<p:sld xmlns:a="{A}" ')
                    data=slide.replace("</p:spTree>",scene+"</p:spTree>").encode()
                    ids=[n.attrib["id"] for n in ET.fromstring(data).iter(f"{{{P}}}cNvPr")]
                    assert len(ids)==len(set(ids))==self.serial
                elif name=="ppt/presentation.xml":
                    data=re.sub(r'<p:sldSz[^>]+>',f'<p:sldSz cx="{mm(self.w)}" cy="{mm(self.h)}"/>',
                                data.decode("utf-8-sig")).encode()
                elif name=="docProps/core.xml":
                    data=data.replace(b"Walnut Exporter",b"Zixi Wang and Weimin Wu").replace(
                         b">Presentation<",(">"+escape(self.caption)+"<").encode())
                entry=ZipInfo(name,(2026,12,13,0,0,0))
                entry.compress_type=ZIP_DEFLATED
                dest.writestr(entry,data)
        print(target.name,self.serial-1,"editable objects including groups")

"""Native PowerPoint scientific figures. Units are millimetres and points."""
from pathlib import Path
import subprocess, tempfile, shutil
from pptx import Presentation
from pptx.util import Mm,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.oxml.xmlchemy import OxmlElement
from records import OUTPUT,replay
T="00736B"; U="285987"; O="BD4B19"; I="172E40"; G="526A7D"; W="FFFFFF"
rgb=RGBColor.from_string
class Page:
    def __init__(self,height):
        self.p=Presentation()
        self.p.slide_width=Mm(180)
        self.p.slide_height=Mm(height)
        self.s=self.p.slides.add_slide(self.p.slide_layouts[6])
        self.p.core_properties.author="Zixi Wang and Weimin Wu"
        self.p.core_properties.last_modified_by=""
        self.p.core_properties.comments=""
    def shape(self,name,x,y,w,h,c,e=None,oval=False,lw=.7):
        ob=self.s.shapes.add_shape(MSO_SHAPE.OVAL if oval else MSO_SHAPE.RECTANGLE,Mm(x),Mm(y),Mm(w),Mm(h))
        ob.name=name
        ob.shadow.inherit=False
        ob.fill.solid()
        ob.fill.fore_color.rgb=rgb(c)
        if e:
            ob.line.color.rgb=rgb(e)
            ob.line.width=Pt(lw)
        else: ob.line.fill.background()
        return ob
    def text(self,x,y,w,h,t,size=8,color=I,bold=False,left=False):
        ob=self.s.shapes.add_textbox(Mm(x),Mm(y),Mm(w),Mm(h))
        ob.name=t.replace("\n"," ")
        tf=ob.text_frame
        tf.auto_size=None
        tf.word_wrap=False
        tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
        tf.vertical_anchor=MSO_ANCHOR.MIDDLE
        for idx,line in enumerate(t.split("\n")):
            p=tf.paragraphs[0] if idx==0 else tf.add_paragraph()
            p.alignment=PP_ALIGN.LEFT if left else PP_ALIGN.CENTER
            p.space_before=p.space_after=Pt(0)
            r=p.add_run()
            r.text=line
            r.font.name="Arial";r.font.bold=bold;r.font.size=Pt(size);r.font.color.rgb=rgb(color)
    def line(self,x,y,a,b,c=I,lw=.85,dashed=False,arrow=False,name="Connector"):
        ob=self.s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Mm(x),Mm(y),Mm(a),Mm(b))
        ob.name=name
        ob.line.color.rgb=rgb(c);ob.line.width=Pt(lw)
        if dashed: ob.line.dash_style=MSO_LINE_DASH_STYLE.DASH
        if arrow:
            end=OxmlElement("a:tailEnd");end.set("type","triangle")
            ob._element.spPr.get_or_add_ln().append(end)
    def write(self,d,n):
        d.mkdir(exist_ok=True,parents=True)
        pth=d/(n+".pptx")
        for o in self.s.shapes:
            assert min(o.left,o.top)>=0 and o.left+o.width<=self.p.slide_width+1 and o.top+o.height<=self.p.slide_height+1,o.name
            for ref in o._element.xpath(".//a:effectRef"):
                ref.set("idx","0")
        self.p.save(pth)
        exe=shutil.which("soffice") or shutil.which("libreoffice")
        if not exe: raise RuntimeError("Set PATH to include LibreOffice's soffice")
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([exe,"-env:UserInstallation="+Path(tmp).resolve().as_uri(),"--headless","--convert-to","pdf","--outdir",str(d),str(pth)],check=True)
        print(n,len(self.s.shapes),"native objects")

def abstract():
    p=Page(72)
    fr=replay["policies"]["sr_dcf"]["frames"]
    ar=replay["arena"]
    pos=ar["tasks"][3]["position"]
    def point(t,r):
        row=fr[t]["robots"][r]
        return row["x"],row["y"]
    for j,(time,title) in enumerate([(7,"Approach"),(11,"Bind"),(18,"Together")]):
        x=6+j*60;y=10;u=3
        p.text(x-4,0,56,9,f"{title}   {time} s",13,U if not j else T,True)
        p.shape("Arena",x,y,48,48,"F5F8FA","B7C8D1")
        for a,b,h,k in ar["wall_boxes_cx_cy_hx_hy"][:3]:
            p.shape("Wall",x+(a-h)*u,y+(16-b-k)*u,2*h*u,2*k*u,"93A9B5")
        def coord(xy):
            return x+u*xy[0],y+u*(16-xy[1])
        tx,ty=coord(pos)
        p.shape("Service disk",tx-2.25,ty-2.25,4.5,4.5,"CDEAE4",T,True,1.1)
        for rid,start in [(2,0),(4,7)]:
            for q in range(start+1,time+1):
                p.line(*coord(point(q-1,rid)),*coord(point(q,rid)),U if q<=11 else T,1.65,False,False,f"R{rid} path {q-1} to {q} s")
            for t in range(start,time,2):
                a,b=coord(point(t,rid))
                p.shape("Position sample",a-.5,b-.5,1,1,W,U if t<11 else T,rid==2,.55)
            a,b=coord(point(time,rid))
            z=1.15 if j==2 else 1.65
            p.shape(f"R{rid} at {time} s",a-z,b-z,2*z,2*z,U if not j else T,W,rid==2,.65)
            if j==0:
                p.text(a-13,b-3,11,6,f"R{rid}",10,U,True)
        if j<2:
            p.line(x+49.2,34,x+58.4,34,I,1.4,False,True)
    p.text(1,59,178,6,"Travel before commitment. Start the 8 s window at binding.",12,I,True)
    p.text(1,65,178,6,"Simulation snapshots   •   Joint arrival at 17.68 s   •   Assembly deadline at 19 s",9.7,G)
    name="GA_graphical_abstract"
    p.write(OUTPUT,name)
    for suff,wid in [("",2500),("_500x200",500)]:
        subprocess.run(["pdftoppm","-singlefile","-png","-scale-to",str(wid),str(OUTPUT/(name+".pdf")),str(OUTPUT/(name+suff))],check=True)
def protocol():
    p=Page(105)
    p.text(1,0,175,6,"a   Destination choice and admission",9.2,I,True,True)
    for y,c,bgc,txt in [(7,U,"EAF1F8",["Local graph\nNominal route times","Graph attention\nTask or hold","Revisable intention\nApproach the site"]),
                         (23,T,"E1F2EF",["Motion samples\nSettled contracts","Speed estimate\nShared residuals","Arrival test\nEligible volunteers"])]:
        for x,i in [(2,0),(48,1),(94,2)]:
            p.shape("Decision",x,y,38,12,bgc)
            p.text(x+.5,y+.3,37,11.4,txt[i],8.35,c,True)
            if i!=2: p.line(x+38.5,y+6,x+45.4,y+6,c,.92,False,True)
        p.line(132.5,y+6,142,y+6,c,.95,False,True)
    p.shape("Team proposal",142.5,7,35,28,"EFF2F4","AEBBC3")
    p.text(143,8,34,12,"Cover skills\nand team size",8.6,I,True)
    p.line(160,20,160,25,I,.88,False,True)
    p.text(143,26,34,8,"Propose team",8.3,I,True)
    p.line(1,38,179,38,"B4C4CE",.55)
    p.text(1,39,175,6,"b   Quorum-first reservation and delivery",9.2,I,True,True)
    for x,title in [(26,"Nominated peers"),(90,"Coordinator"),(154,"Task site  (16 B)")]:
        p.text(x-24,45,48,6,title,8.6,I,True)
        p.line(x,51,x,95,"8297A5",.75,True)
    for x,end,y,label,c in [(90,26,56,"Propose a team",U),(26,90,65,"Prepare and acknowledge",U),
                            (90,154,73,"Acquire after all replies",T),(154,90,82,"Return grant",T),
                            (88.2,26,92,"Send decision",I),(91.8,154,92,"Notify site",I)]:
        p.line(x,y,end,y,c,1.05,False,True)
        p.text(min(x,end)+1,y-5.5,62,5,label,8.15,c)
    p.text(1,56,24,9,"Check local\neligibility",7.5,G)
    p.text(92,54,60,10,"Missing ACKs end the attempt\nbefore any request reaches the site.",8.1,O)
    p.text(27,67,62,6,"Coordinator rechecks own range and ETA",7.5,G)
    p.text(155,72,24,10,"Grant if\navailable",7.5,T)
    p.text(39,79,49,6,"First binding",8.3,T,True)
    for x,y in [(90,82),(154,73),(26,92)]:
        p.shape("Local state change",x-1.0,y-1,2,2,T,W,True,.45)
    for x,t in [(26,"Bind on a live ballot\nDelivery can be partial"),(90,"Start the assembly clock\nat first binding"),(154,"Keep authority until expiry\nor terminal completion")]:
        p.text(x-25,95,50,9,t,7.9,I,True)
    p.write(OUTPUT/"figures/diagrams","protocol")
if __name__=="__main__":
    abstract()
    protocol()

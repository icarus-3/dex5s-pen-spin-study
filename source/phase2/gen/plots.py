"""Vector scientific figures for the A4 research note. All coordinates rendered from recorded tables."""
import math
from html import escape
from pathlib import Path
import numpy as np
import pandas as pd

W=684
INK='#122d43'; MUTED='#50667b'; GRID='#d7e2e8'; SHADE='#e6f3f2'
A='#65768d';B='#ae5107';C='#00746d';LINK='#206298';VIOLET='#724990';RED='#aa3e36'
G={'A':A,'B':B,'C':C,'T':VIOLET,'S':'#2c6ba5','X':'#8e4a2a','Y':'#8153a0','Z':'#635779'}
LS={B:'6 3',A:'2 3',VIOLET:'5 3',LINK:'4 3'}
ROOT=None

def setdir(p):
    global ROOT
    ROOT=Path(p)
    ROOT.mkdir(parents=True,exist_ok=True)

def num(v):
    if isinstance(v,str):return v
    return f'{v:g}'.replace('-','−')

def tint(color,unit=0.5,base='#f0f5f7'):
    f=lambda s:np.array([int(s[i:i+2],16) for i in (1,3,5)])
    y=np.rint(f(color)*unit+f(base)*(1-unit)).astype(int)
    return '#%02x%02x%02x'%tuple(y)

class Canvas:
    def __init__(self,height,title,width=W):
        self.title=title
        self.h=height
        self.w=width
        self.p=[]
    def add(self,z):self.p.append(z)
    def text(self,x,y,z,col=INK,sz=12.1,bold=False,anchor='start'):
        self.add(f'<text x="{x:.2f}" y="{y+sz*.34:.2f}" font-size="{sz}" fill="{col}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(str(z))}</text>')
    def line(self,x,y,u,v,col=GRID,weight=1,dash=''):
        prop=f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<line x1="{x:.2f}" x2="{u:.2f}" y1="{y:.2f}" y2="{v:.2f}" stroke="{col}" stroke-width="{weight}"{prop}/>')
    def rect(self,x,y,w,h,fill,r=0):
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{fill}"/>')
    def dot(self,x,y,col=C,r=3,style=None,fill='white'):
        if style is None:style='diamond' if col==B else 'square' if col==A else 'circle'
        p=f' fill="{fill}" stroke="{col}" stroke-width="1.45"'
        if style=='diamond':
            self.add(f'<path d="M {x:.2f} {y-r:.2f} l {r:.2f} {r:.2f} {-r:.2f} {r:.2f} {-r:.2f} {-r:.2f} Z"{p}/>')
        elif style=='square': self.add(f'<rect x="{x-r:.2f}" y="{y-r:.2f}" width="{r*2:.2f}" height="{r*2:.2f}"{p}/>')
        else: self.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}"{p}/>')
    def path(self,points,col,weight=2,dash='',fill='none'):
        points=' '.join(f'{x:.2f},{y:.2f}' for x,y in points)
        prop=f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<polyline points="{points}" stroke="{col}" stroke-width="{weight}" stroke-linejoin="round" {prop} fill="{fill}"/>')
    def legend(self,x,y,entries,step=98,sz=12.1):
        for label,color in entries:
            self.line(x,y,x+19,y,color,2,LS.get(color,''))
            self.dot(x+9.5,y,color,2.65)
            self.text(x+25,y,label,color,sz,True)
            x+=step
    def finish(self,filename):
        src=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img" aria-label="{escape(self.title,quote=True)}" font-family="Arial, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"><title>{escape(self.title)}</title><rect width="100%" height="100%" fill="white"/>'+''.join(self.p)+'</svg>'
        if ROOT is not None: (ROOT/(filename+'.svg')).write_text(src,encoding='utf-8')
        return src

class Panel:
    """Numeric axes at known print dimensions, with optional statistical reference region."""
    def __init__(self,v,box,xticks,xlim=None,yticks=(0,.5,.8,1),ylim=None,band=None,log=False,
                 fmt=lambda y:f'{round(100*y)}%',xformat=num,sz=11.6,guide=(),labelx=True):
        self.v=v;self.box=box
        l,t,w,h=box
        xmin,xmax=xlim or (min(xticks),max(xticks))
        ymin,ymax=ylim or (min(yticks),max(yticks))
        f=math.log if log else lambda x:x
        self.x=lambda x:l+w*(f(float(x))-f(xmin))/(f(xmax)-f(xmin))
        self.y=lambda y:t+h*(ymax-y)/(ymax-ymin)
        if band:
            a,b=band;lo=self.x(max(xmin,a));hi=self.x(min(xmax,b))
            if hi>lo:v.rect(lo,t,hi-lo,h,SHADE)
            elif a==b:v.line(lo,t,lo,t+h,'#87b7b6',1.3,'3 2')
        for y in yticks:
            yy=self.y(y)
            v.line(l,yy,l+w,yy,'#9eb4bc' if y in guide else GRID,1 if y!=0 else 1.15,'4 3' if y in guide else '')
            v.text(l-7,yy,fmt(y),MUTED,sz,False,'end')
        for x in xticks:
            xx=self.x(x)
            v.line(xx,t+h,xx,t+h+4,'#a5b8c6',1)
            if labelx:v.text(xx,t+h+15,xformat(x),MUTED,sz,False,'middle')
    def series(self,points,col=C,ci=None,r=2.7,weight=2.1,dash=None,style=None,fill='white'):
        points=list(points)
        p=[(self.x(x),self.y(y)) for x,y in points]
        if ci is not None:
            for (x,_),(lo,hi) in zip(p,ci):
                a,b=self.y(lo),self.y(hi)
                self.v.line(x,a,x,b,col,1.05)
                for y in (a,b): self.v.line(x-2.5,y,x+2.5,y,col,1.05)
        if dash is None:dash=LS.get(col,'')
        self.v.path(p,col,weight,dash)
        if r:
            for x,y in p:self.v.dot(x,y,col,r,style=style,fill=fill)
    def frame(self,df,arms='ABC',ci=True,field='rate',cifields=('wilson_lo','wilson_hi'),xx='x',colors=G,r=2.7):
        for g in arms:
            q=df.loc[df.arm==g].sort_values(xx)
            assert len(q),g
            self.series(zip(q[xx],q[field]),colors[g],
                zip(q[cifields[0]],q[cifields[1]]) if ci else None,r=2.2 if g=='A' else r,weight=2.2 if g=='C' else 1.65)

def headline(c,title,keys=(('A 零残差',A),('B 固定回放',B),('C 实时策略',C))):
    c.text(2,12,title,INK,13.6,True)
    c.legend(W-len(keys)*104+5,12,keys,104)

def mass_profile(curves,pairs):
    v=Canvas(346,'确认批次的全质量曲线和配对闭环增益')
    q=curves[(curves.study=='confirm')&(curves.factor=='mass')]
    headline(v,'整段完成率　·　质量（g，对数轴）')
    ticks=[1,2.5,5,10,20,35,55,75,100,150,225,350]
    a=Panel(v,(46,41,618,151),ticks,log=True,band=(20,75),guide=(.8,.5),labelx=False)
    a.frame(q)
    v.text((a.x(20)+a.x(75))*.5,a.y(.22),'训练范围',C,11.7,True,'middle')
    v.text(2,218,'同世界 C − B　·　百分点',INK,13,True)
    p=pairs[(pairs.study=='confirm')&(pairs.factor=='mass')&(pairs.contrast=='C-B')].sort_values('x')
    b=Panel(v,(46,241,618,77),ticks,yticks=[0,.5,1],fmt=lambda y:str(round(y*100)),log=True,band=(20,75))
    b.series(zip(p.x,p['diff']),LINK,zip(p.lo,p.hi),dash='',r=2.5)
    return v.finish('mass')

def four(curves,rows,name,study='pilot',height=380):
    """Small multiples with exact numeric spacing."""
    v=Canvas(height,'四个单因素测试的完成率')
    headline(v,'整段完成率　·　单变量扫描')
    for j,(k,title,xticks,band) in enumerate(rows):
        q=curves[(curves.factor==k)&(curves.study==study)].copy()
        if k=='delay':q.x*=20
        x=350*(j%2);y=36+((height-30)//2)*(j//2)
        v.text(x+3,y+7,title,INK,12.9,True)
        ext=(min(xticks[0],q.x.min()),max(xticks[-1],q.x.max()))
        p=Panel(v,(x+40,y+28,275,(height-30)//2-60),xticks,xlim=ext,band=band,
                yticks=[0,.5,1],guide=(.5,),sz=11.5)
        p.frame(q,r=2.4)
    return v.finish(name)

def heats(df,cols,arm,field='rate'):
    v=Canvas(304,'分动作的整段完成率，百分比')
    v.text(2,12,'按参考动作分层　·　'+arm+' 组完成率（%）',INK,13.5,True)
    v.text(680,12,'每格 128 次　·　质量（g）',MUTED,12,False,'end')
    y0=51;step=24.7;left=48;dw=(W-left-1)/len(cols)
    z=df.loc[(df.factor=='mass')&(df.arm==arm)].pivot(index='clip',columns='x',values=field)
    for j,a in enumerate(cols):
        v.text(left+dw*(j+.5),35,num(a),C if 20<=a<=75 else MUTED,11.55,20<=a<=75,'middle')
    for i,(label,row) in enumerate(z.iterrows()):
        v.text(33,y0+(i+.5)*step-1,'%03d'%label,MUTED,12,True,'end')
        for j,a in enumerate(cols):
            u=row[a];x=left+j*dw;y=y0+i*step
            fill=tint(G[arm],u**1.35)
            v.rect(x,y,dw-2,step-2,fill,2)
            v.text(x+dw*.5-1,y+.5*step-1,str(int(100*u+.5)),'white' if u**1.35>=.76 else INK,11.45,True,'middle')
    return v.finish('heat_'+arm)

def effect_plot(rows,title,span,ticks,name,first=130,number=178,unit='百分点',row_h=31):
    v=Canvas(62+len(rows)*row_h,title)
    v.text(2,12,title,INK,13.6,True)
    v.text(W-3,12,unit+'　·　配对区间',MUTED,12.1,False,'end')
    xmin,xmax=span
    x=lambda z:first+(W-first-number)*(z-xmin)/(xmax-xmin)
    y=lambda i:40+i*row_h
    for a in ticks:
        v.line(x(a),25,x(a),y(len(rows)-1)+row_h*.49,'#7a97a3' if a==0 else GRID,1.4 if not a else .8)
        v.text(x(a),v.h-11,num(a),MUTED,11.6,False,'middle')
    for i,(txt,est,lo,hi,ink) in enumerate(rows):
        assert xmin-1e-5<=lo and hi<=xmax+1e-5
        v.text(3,y(i),txt,INK,12.8,True)
        v.line(x(lo),y(i),x(hi),y(i),ink,2)
        for value in [lo,hi]:v.line(x(value),y(i)-4,x(value),y(i)+4,ink,1.35)
        v.dot(x(est),y(i),ink,3.7,fill=ink)
        t=lambda a:f'{a:+.1f}'.replace('-','−') if abs(a)>=.05 else '0.0'
        v.text(W-3,y(i),t(est)+'   ['+t(lo)+', '+t(hi)+']',ink,12.8,True,'end')
    return v.finish(name)


def aligned(data):
    v=Canvas(305,'首个失败帧对齐的闭环接触和偏差，终止帧为 0 ms')
    headline(v,'与失败的相对时间（ms）',[('5 g',B),('150 g',C),('350 g',VIOLET)])
    q=data[data.series=='failure']
    for j,(k,txt,yt,fmt) in enumerate([('gap','零手笔接触的世界占比',[0,.2,.4],lambda x:f'{x*100:.0f}%'),
            ('tilt','轴向夹角误差（°）',[0,35,70],num),('omega','角速度模长（rad/s）',[0,8,16],num),
            ('contacts','检测到接触的平均连杆数',[0,2.5,5],num)]):
        x=j%2*350; y=j//2*139+31
        v.text(x+3,y+5,txt,INK,12.7,True)
        p=Panel(v,(x+41,y+25,277,84),[-500,-400,-300,-200,-100,0],yticks=yt,fmt=fmt,sz=11.3)
        for mass,col in ((350,VIOLET),(150,C),(5,B)):
            t=q[q.mass==mass].sort_values('ms')
            p.series(zip(t.ms,t[k]),col,r=0,weight=2.15,dash=LS.get(col,''))
            p.v.dot(p.x(0),p.y(t[k].iloc[-1]),col,2.65,fill=col)
    return v.finish('failure_traces')

def sample_coverage(z):
    v=Canvas(229,'同等样本量下，沿动作分散取样带来的读出变化')
    v.text(2,13,'跨动作位移预测误差（mm）',INK,13.4,True)
    v.legend(426,13,[('观测与动作',C),('末层与动作',B)],133,12.2)
    dx=lambda x:117+504*x/2.1
    for x in [0,.5,1,1.5,2]:
        v.line(dx(x),38,dx(x),200)
        v.text(dx(x),216,num(x),MUTED,11.9,False,'middle')
    r=z[z.test=='grid']
    baseline=r[r.sampling=='static'].rmse.iloc[0];xp=dx(baseline)
    v.line(xp,38,xp,200,LINK,1.2,'3 3')
    v.text(xp-5,39,'静止 '+f'{baseline:.3f}',LINK,11.7,True,'end')
    for j,(mode,title) in enumerate([('fixed','固定五个时刻'),('spread','等量分散取样'),('dense','完整稠密网格')]):
        y=65+j*54;v.text(3,y,title,INK,12.7,True)
        for k,(tag,col) in enumerate([('obs_action',C),('hidden_action',B)]):
            a=r[(r.feature==tag)&(r.sampling==mode)].iloc[0]
            yc=y+(k-.5)*17
            v.rect(117,yc-5.7,dx(a.rmse)-117,11.4,col,1.5)
            v.text(dx(a.rmse)+7,yc,f'{a.rmse:.3f}',col,12.4,True)
    return v.finish('coverage')

def m_robust(data):
    v=Canvas(219,'质量分区内与分区外的可靠率和实际阈值')
    v.text(2,12,'加密批次 C 组完成率（%）',INK,13.3,True)
    for j,(lo,hi,xticks,title,limits,yticks) in enumerate([
        (.75,1.5,[.75,1,1.25,1.5],'低端 50%（g）',(.25,.75),[.25,.5,.75]),
        (2.5,5,[2.5,3,4,5],'低端 80%（g）',(.65,.95),[.65,.8,.95]),
        (162.5,187.5,[162.5,175,187.5],'高端 80%（g）',(.7,.9),[.7,.8,.9]),
        (250,275,[250,262.5,275],'高端 50%（g）',(.35,.65),[.35,.5,.65])]):
        left=j*171+35
        v.text(j*171+1,42,title,INK,12.5,True)
        f=data[data.mass.between(lo,hi)].sort_values('mass')
        assert len(f)>2
        lo2=min(limits[0],f.family_lo.min()-.01);hi2=max(limits[1],f.family_hi.max()+.01)
        p=Panel(v,(left,65,115,116),xticks,yticks=yticks,ylim=(lo2,hi2),
             fmt=lambda y:f'{100*y:.0f}',guide=(.8,.5),sz=11.4)
        p.series(zip(f.mass,f.rate),C,zip(f.family_lo,f.family_hi),r=2.75,weight=1.6)
    return v.finish('thresholds')


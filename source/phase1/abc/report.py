"""Write a self-contained Chinese report from the audited tables and a synchronized case still."""
import argparse
import base64
import csv
import html
import json
import math
import statistics as st
from pathlib import Path

CLIPS = [f"clip_{x:03d}" for x in (1,2,4,5,6,7,8,9,10,11)]
REV = "0f39c6abad551d3d796b335b89b9449cfda1da9d"
HOME = f"https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/{REV}/"
SRC = "src/unitree_dex5s_pen_spin/tasks/pen_spin/"
A, B, C, INK, MUTE, LINE, BLUE = "#657890","#b35c0e","#00776a","#162c40","#486075","#d5e0e6","#326996"
COL = dict(A=A,B=B,C=C)
NAME = dict(A="零残差",B="固定回放",C="实时策略")
COND = ["无额外扰动","训练扰动"]


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def line(x,y,u,v,stroke=LINE,w=1,dash=""):
    return f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{stroke}" stroke-width="{w}" stroke-linecap="round" stroke-dasharray="{dash or "none"}"/>'


def rect(x,y,w,h,fill,r=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'


def circle(x,y,r,c):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'


def label(x,y,s,size=13,c=INK,anchor="start",weight=400):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{weight}" text-anchor="{anchor}">{html.escape(str(s))}</text>'


def svg(contents,h,title,w=686):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}" xmlns="http://www.w3.org/2000/svg">{"".join(contents)}</svg>'


def table(headers,rows,cls=""):
    def wrap(tag,els):
        return "<tr>"+"".join(f"<{tag}>{x}</{tag}>" for x in els)+"</tr>"
    body=''.join(wrap("td",r) for r in rows)
    return f'<table class="{cls}"><thead>{wrap("th",headers)}</thead><tbody>{body}</tbody></table>'


def pick(rows,**kwargs):
    v=[r for r in rows if all(r[k]==x for k,x in kwargs.items())]
    assert len(v)==1, (kwargs,len(v))
    return v[0]


def rate(x,dp=1):
    return f"{100*x:.{dp}f}%"


def pct(x,dp=1):
    return f"{100*x:.{dp}f}"


def diff(x,dp=1):
    return f"{100*x:+.{dp}f}".replace("-", "−")


def ci(x,dp=1):
    return f'[{pct(x["lo"],dp)}, {pct(x["hi"],dp)}]'.replace("-", "−")


def margin(x):
    return f'<b>{diff(x["net"])}</b> <span class="small">{ci(x)}</span>'


def glabel(g,name=None):
    return f'<b class="{g.lower()}">{g}　{NAME[g] if name is None else name}</b>'


def link(s,target):
    return f'<a href="{HOME}{target}">{s}</a>'


def note(s):
    return f'<div class="insight"><p>{s}</p></div>'


def leg():
    return '<span class="right legend">'+''.join(f'<span><i style="background:{COL[g]}"></i>{g} {NAME[g]}</span>' for g in "ABC")+'</span>'


def share(rows,d,key):
    return st.mean(r[key] for r in rows if r["d"]==d)


def by_arm(data,d,g,key="full",**kwargs):
    return pick(data[key],d=d,group=g,**kwargs)


def by_pair(data,d,c):
    return pick(data["pairs"],d=d,contrast=c)


def bars(main):
    out=[]
    for d,x in enumerate((0,353)):
        out += [label(x+2,18,COND[d],14,INK,"start",650)]
        out.append(label(x+330,18,f'每组 {by_arm(main,d,"C")["trials"]:,} 次',12,MUTE,'end'))
        for j,g in enumerate("ABC"):
            r=by_arm(main,d,g)
            y=44+32*j
            out+=[label(x+1,y+5,g,15,COL[g],"start",700),label(x+22,y+5,NAME[g],13,INK),
                  rect(x+90,y-6,176,12,"#eaf0f3",2)]
            if r["rate"] > 0:
                out+=[rect(x+90,y-6,176*r["rate"],12,COL[g],2)]
            else:
                out+=[line(x+90,y-6,x+90,y+6,COL[g],2)]
            out+=[label(x+330,y+5,rate(r["rate"]),16,COL[g],"end",700)]
        out += [line(x+90,128,x+266,128)]
        for j in range(3):
            out += [label(x+90+j*88,145,str(j*50)+"%",11.5,MUTE,"middle")]
    return svg(out,150,"各控制方式的全程成功率，横轴由 0 到 100%")


def curves(main):
    out=[]
    for d,x in enumerate((0,351)):
        left=x+43
        top=31
        h=153
        w=277
        out.append(label(x+4,16,COND[d],14,INK,"start",650))
        for k in range(5):
            y=top+h*(1-k*.25)
            out+=[line(left,y,left+w,y,LINE,1),label(left-9,y+4,f"{k*25}%",11.6,MUTE,"end")]
        for k in range(5):
            u=left+w*k/4
            out += [label(u,top+h+18,str(k*25)+"%",11.5,MUTE,"middle")]
        for g in "ABC":
            n=by_arm(main,d,g)["trials"]
            v=main["curves"][str(d)][g]["all"]
            xy=[(left+w*k/100,top+h-h*b/n) for k,b in enumerate(v)]
            pts=" ".join("%.3f,%.3f"%q for q in xy)
            out.append(f'<polyline points="{pts}" fill="none" stroke="{COL[g]}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>')
            for k in (0,50,100):
                out.append(circle(*xy[k],3.1,COL[g]))
    return svg(out,209,"达到各运动进度的试验占所有稳定首回合的比例")


def energy_plot(main):
    out=[]
    cats=[("offset_share","各关节常量","#678199"),("phase_share","随参考帧改变的均值",C),("variable_share","同一帧的跨环境变化",B)]
    for x,(_,name,col) in zip((4,210,473),cats):
        out+=[rect(x,6,11,11,col,2),label(x+18,16,name,12.8,INK)]
    for d in (0,1):
        y=42+d*34
        out+=[label(3,y+5,COND[d],13,INK)]
        x=94
        for j,(k,_,color) in enumerate(cats):
            v=share(main["energy"],d,k)
            width=v*520
            out.append(rect(x,y-10,width,21,color,0))
            if j<2:
                out.append(label(x+width/2,y+5,rate(v),12.7,"#ffffff","middle",650))
            else:
                out.append(label(677,y+5,rate(v),13.1,B,"end",700))
            x+=width
    return svg(out,96,"成功轨迹在运动阶段的滤波残差均方分解")


def channels_plot(mech):
    out=[]
    for x,d in [(0,0),(351,1)]:
        out += [label(x+2,18,COND[d],14.2,INK,"start",650)]
        for j,g in enumerate(("B","R","M","P","J","C")):
            e=by_arm(mech,d,g)
            color={"B":B,"C":C,"P":BLUE,"J":BLUE,"R":A,"M":A}[g]
            y=40+23*j
            out += [label(x+3,y+5,g,14.3,color,"start",700),rect(x+28,y-5,237,11,"#e8eff2",1.5),
                    rect(x+28,y-5,237*e["rate"],11,color,1.5),label(x+328,y+5,rate(e["rate"]),14,color,"end",700)]
        for j in range(3):
            out+= [label(x+28+118.5*j,180,f"{j*50}%",11.7,MUTE,"middle")]
    return svg(out,186,"独立批次中固定记录及感知通道替换后的全程成功率")


def matrix(main):
    top='<table class="matrix"><thead><tr><th>动作</th><th>帧数</th><th colspan="4" class="edge" style="text-align:center">无额外扰动</th><th colspan="4" class="edge" style="text-align:center">训练扰动</th></tr>'
    top+='<tr><th>clip</th><th>运动段</th>'+('<th class="edge">A</th><th>B</th><th>C</th><th>C − B</th>'*2)+'</tr></thead><tbody>'
    for c in CLIPS:
        length=by_arm(main,0,"A","byclip",clip=c)["length"]
        top+=f'<tr><td>{c[-3:]}</td><td>{length}</td>'
        for d in (0,1):
            rates=[by_arm(main,d,g,"byclip",clip=c)["rate"] for g in "ABC"]
            for g,v in zip("ABC",rates):
                bg="#fff" if g=="A" else f"rgba(15,127,112,{v*.19:.3f})" if g=="C" else f"rgba(201,108,4,{v*.30:.3f})"
                extra='class="edge"' if g=="A" else ""
                top+=f'<td {extra} style="background:{bg}">{pct(v)}</td>'
            top+=f'<td><b>{diff(rates[2]-rates[1])}</b></td>'
        top+="</tr>"
    return top+"</tbody></table>"



def forceplot(data):
    """Single scale, separated series, paired intervals and unfiltered sensitivity."""
    primary=data["eligible_results"]
    extra=data["all_worlds_results"]
    doses=[1.5,3.,6.,12.]
    modes=[("LS_adjusted",C,"完整反馈 L 相对同环境回放 S"),
           ("LY_adjusted",BLUE,"完整反馈 L 相对回放笔观测的 Y")]
    series=[pick(primary,g=g,metric=m) for g in doses for m,_,_ in modes]
    rest=[pick(extra,g=g,metric=m) for g in doses for m,_,_ in modes]
    lo=100*min([0.]+[x["lo"] for x in series]+[x["estimate"] for x in rest])
    hi=100*max([0.]+[x["hi"] for x in series]+[x["estimate"] for x in rest])
    step=next(v for v in [.2,.5,1,2,3,4,5,6,8,10,12,15,20,25,30,50,75,100] if math.ceil(hi/v)-math.floor(lo/v)<=5)
    left=min(-1,math.floor(lo/step))
    right=max(1,math.ceil(hi/step))
    parts=[]
    for j,(k,col,name) in enumerate(modes):
        x=54+j*337
        w=233
        def px(value):
            return x+(value/step-left)*w/(right-left)
        parts.append(label(x-49,15,name,13.3,col,"start",700))
        for i in range(left,right+1):
            u=px(i*step)
            parts+=[line(u,27,u,169,INK if i==0 else LINE,1 if i==0 else .9),
                    label(u,186,f"{i*step:g}".replace("-","−"),11.9,MUTE,"middle")]
        for h,g in enumerate(doses):
            p=pick(primary,g=g,metric=k)
            s=pick(extra,g=g,metric=k)
            y=44+h*36
            v=px(100*p["estimate"])
            a,b=[px(p[t]*100) for t in ("lo","hi")]
            parts+=[label(x-11,y+4,f"{g:g} 倍",12.1,MUTE,"end"),
                    line(a,y,b,y,col,2.1),line(a,y-4,a,y+4,col,1.5),line(b,y-4,b,y+4,col,1.5),
                    circle(v,y,4.3,col),
                    label(x+w+45,y+4,diff(p["estimate"]),12.7,col,"end",650)]
            z=px(100*s["estimate"])
            parts.append(f'<circle cx="{z}" cy="{y+9}" r="3" stroke="{col}" stroke-width="1.45" fill="white"/>')
    return svg(parts,192,"不同施力强度下，扣除假扰动差值的成功率差，单位为百分点")


class Paper:
    def __init__(self, args):
        self.x=read(args.tables/"summary.json")
        self.diag=read(args.tables/"diagnostics.json")
        self.main=self.x["main"]
        if (args.tables/"initial_profile.csv").exists():
            with (args.tables/"initial_profile.csv").open(encoding="utf-8-sig",newline="") as f:
                self.initial_profile=list(csv.DictReader(f))
        if (args.tables/"sequence_similarity.csv").exists():
            with (args.tables/"sequence_similarity.csv").open(encoding="utf-8-sig",newline="") as f:
                self.similarity=[{k:float(v) if k!="clip" else v for k,v in row.items()} for row in csv.DictReader(f)]
            assert len(self.similarity)==20
            for row in self.similarity:
                e=pick(self.main["energy"],clip=row["clip"],d=row["d"])
                assert row["n_success"]==e["success"] and row["frames"]==e["steps"]
                assert abs(row["C_rms_deg"]-math.degrees(e["rms_rad"]))<1e-7
        self.n=by_arm(self.main,0,"C")["trials"]
        self.reps=self.x["bootstrap_reps"]
        self.pages=[]
        self.caseimg=base64.b64encode(args.still.read_bytes()).decode()
        self.draft=args.draft
        if not self.draft:
            assert self.n==7680 and self.reps>=10000
            assert all(k in self.x for k in ("mechanism","pulse","gate"))
            assert all(r["unstable"]==0 for r in self.main["full"])
            assert all(r["successes"]==0 for r in self.main["full"] if r["group"]=="A")
            assert all(r["net"]>0 for r in self.diag["clip_pairs"] if r["contrast"]=="C-B")
            assert all(r["trials"]==self.n for r in self.main["full"])

    def add(self,sub,body,footer,cls=""):
        self.pages.append((sub,body,footer,cls))

    def title(self):
        m=self.main
        b0,b1=[by_arm(m,d,"B") for d in (0,1)]
        c0,c1=[by_arm(m,d,"C") for d in (0,1)]
        paired=[by_pair(m,d,"C-B") for d in (0,1)]
        rows=[]
        for d in (0,1):
            n=by_arm(m,d,"A")["trials"]
            rows.append([COND[d],*[f'{by_arm(m,d,g)["successes"]:,} / {n:,}' for g in "ABC"]])
        totals=table(["条件","A 成功次数","B 成功次数","C 成功次数"],rows,"compact")
        eff=table(["成功率差值","无额外扰动","训练扰动"],
                  [[k,margin(by_pair(m,0,cont)),margin(by_pair(m,1,cont))] for k,cont in [("B − A　固定补偿","B-A"),("C − B　实时推理","C-B")]],"numbers")
        case=sorted(self.diag["case"],key=lambda r:r["group"])
        assert case[0]["dropped"] and case[1]["pen_tilt_limit"] and case[2]["success"]
        s=f"""
        <h1>Dex5s 转笔有多依赖实时反馈？</h1>
        <p class="lead">十个训练动作中，参考轨迹单独运行均未完成。无额外扰动时，固定残差回放成功率为 <b class="b">{rate(b0['rate'])}</b>，实时策略为 <b class="c">{rate(c0['rate'])}</b>。加入扰动后，实时策略仍能完成 <b class="c">{rate(c1['rate'])}</b> 的试验。</p>
        <div class="tags"><span><b>{self.n*6:,}</b> 次主实验</span><span><b>{self.n:,}</b> 个配对环境</span><span>官方预训练权重</span><span>仅限仿真</span></div>
        <figure class="hero"><img src="data:image/png;base64,{self.caseimg}" alt="动作 002 第 4.52 秒，A 已掉笔，B 倾角超限，C 仍在跟踪">
        <figcaption>动作 002 在第 4.52 秒的配对回放。橙色为仿真笔，青色虚线为参考笔轴。A 于 2.56 秒触发掉笔判定并定格，B 此时倾角误差达 {case[1]['tilt_end_deg']:.1f}°，C 随后完成全程。取种子 42 的首个该动作环境。</figcaption></figure>
        <h2>完整成功率</h2>
        <figure>{bars(m)}</figure>
        {totals}
        <h2>在同一环境里更换控制方式，成功率提高多少？</h2>
        {eff}
        <p class="sub">单位为百分点，方括号为配对重采样的 95% 区间。C 的优势包含起步适应、手指和笔的反馈。</p>
        """
        s+='<p class="ref"><b class="c">能力判断</b>　已知动作上，固定补偿与在线纠偏都有证据。对未见动作和异形笔的泛化仍待验证。</p>'
        self.add("01　主要发现",s,"Unitree Dex5s Pen Spin　/　参考跟踪消融实验","first")

    def methods(self):
        official=[q["summary"] for q in self.x["official"]]
        baselines=[]
        for d in (0,1):
            f=official[d]
            off=(1195,1105)[d]
            r=by_arm(self.main,d,"C")
            baselines.append([COND[d],f"{off:,} / 1,280",f'{f["successes"]:,} / 1,280',rate(f["mean_success_rate"],3),rate(r["rate"],3)])
        base=table(["条件","官方公布","本机原脚本","本机成功率","配对实验 C"],baselines,"compact")
        bank=self.x["bank"]
        k=sum(b["donor_success"] for b in bank)
        verified=sum(b["self_success"] for b in bank)
        chosen=sum(b["selected_self"] for b in bank)
        lines=[["A　零残差","每步输入 22 个零","测量参考关节轨迹本身的表现"],
               ["B　固定回放","每个动作只用一条独立成功记录","测量固定时序补偿的跨环境复用"],
               ["C　实时策略","同一预训练网络每 20 毫秒推理一次","测量按当前观测更新指令的收益"]]
        groups=table(["组别","高层输入","对应问题"],lines,"wrap compact")
        ctrl=f"""
        <h1>三组只更换残差的来源</h1>
        <p class="lead">三组使用相同参考动作和低层关节控制。这里的“开环”只指高层残差不随观测改变，关节伺服、编码器偏置补偿和执行器摩擦模型始终保留。</p>
        <h2>同一条关节控制链</h2>
        {groups}
        <div class="eq"><span class="math"><em>e</em><sub>t</sub> = 0.7 <em>e</em><sub>t−1</sub> + 0.3 clip(0.5 <em>a</em><sub>t</sub> , −0.6, 0.6)　
        <em>q</em><sub>target</sub> = <em>q</em><sub>ref</sub> + <em>e</em><sub>t</sub> − bias</span>
        <small>原始网络输出 a 经缩放、限幅与低通滤波后得到弧度残差 e。若触发关节冻结，相关关节沿用旧目标。控制频率 50 Hz，物理仿真频率 200 Hz。</small></div>
        <h2>先锁定十条成功记录，再测试复用能力</h2>
        <p>在独立种子 314159、无额外扰动下，每个动作录制 128 次。将成功轨迹的滤波残差逐帧平均，选与均值最接近的真实记录。均方距离涵盖一秒首帧保持和全部 22 个关节。两种测试条件共用同一套记录，回放时输入原始输出，避免二次滤波。</p>
        {note(f'<strong>同环境回放检查</strong>　{k:,} 条成功记录中，{verified:,} 条在各自原环境中再次完成（{rate(verified/k)}），选中的 {chosen} 条全部再次成功。关节目标逐值完全一致，但仿真接触轨迹仍可能分叉。跨环境 B 测试更严格。')}
        <div class="pairgrid rule">
          <div><h3>无额外扰动　d0</h3><p>保留笔与手的物理随机化、关节噪声和相机误差。圆柱笔质量 20 至 75 g、直径 14.5 至 18.5 mm、长度 195 至 255 mm，质心与摩擦也变化。</p></div>
          <div><h3>训练扰动　d1</h3><p>在 d0 基础上，加入笔与指尖的外力、短时关节冻结，以及开局时的笔轴向偏移（±20 mm）和绕笔轴扭转（±20°）。这是多种扰动的联合条件。</p></div>
        </div>
        <h2>用原版脚本交叉检查</h2>
        {base}
        <p class="sub">本机原脚本直接运行 {link('evaluate.py','evaluate.py')}，种子 42、每动作 128 次。配对实验重新分配独立环境并推迟结束后的重置，样本与原脚本不同。官方结果仅作尺度核对，不并入主实验。</p>
        <p class="ref">代码依据　{link("官方评测表","docs/RESULTS.md")}　·　{link("动作处理",SRC+"mdp/actions.py")}　·　{link("任务与物理随机化",SRC+"config/environment.py")}　·　{link("执行器与终止条件",SRC+"dex5s_tracking.py")}</p>
        """
        self.add("02　试验设计",ctrl,"评测对象　/　ref_model.pt  ·  EMA 策略  ·  22 个关节","dense")

    def clips(self):
        m=self.main
        def ext(d,g):
            r=[x for x in m["byclip"] if x["group"]==g and x["d"]==d]
            return min(r,key=lambda q:q["rate"]),max(r,key=lambda q:q["rate"])
        lo,hi=ext(0,"B")
        c,cc=ext(1,"C")
        diffs=[r["net"] for r in self.diag["clip_pairs"] if r["contrast"]=="C-B"]
        rows=[]
        for d in (0,1):
            v=by_pair(m,d,"C-B")
            rows.append([COND[d],*[f'{v[k]:,}' for k in ("both_success","better","worse","both_fail")],f'<b>{diff(v["net"])}</b>'])
        cross=table(["条件","两组成功","仅 C 成功","仅 B 成功","两组失败","净差"],rows,"compact")
        seeds=sorted(set(a["seed"] for a in m["byseed"]))
        rows=[]
        for seed in seeds:
            row=[str(seed)]
            for d in (0,1):
                r=[by_arm(m,d,g,"byseed",seed=seed)["rate"] for g in "ABC"]
                row+=[rate(x) for x in r]+[diff(r[2]-r[1])]
            rows.append(row)
        seed_tbl=table(["种子","d0　A","B","C","C − B","d1　A","B","C","C − B"],rows,"compact")
        n=self.n//10
        body=f"""
        <h1>十个动作上，实时策略都有优势</h1>
        <p class="lead">十个动作、两种扰动条件下，C 均优于 B，成功率提高 <b>{pct(min(diffs))}</b> 到 <b>{pct(max(diffs))}</b> 个百分点。</p>
        <h2>按动作统计的完整成功率</h2>
        {matrix(m)}
        <p class="sub">每个单元格 {n:,} 次，各动作等权。成功率用 % 表示，差值用百分点表示。原始列表没有 003。</p>
        <p class="loose">无额外扰动时，B 在动作 {hi["clip"][-3:]} 达到 <b class="b">{rate(hi["rate"])}</b>，在 {lo["clip"][-3:]} 仅为 <b class="b">{rate(lo["rate"])}</b>。在训练扰动下，C 的最低点出现在动作 {c["clip"][-3:]}（{rate(c["rate"])}），说明启用反馈仍会失误。</p>
        <h2>同一环境中，哪些试验只有 C 完成？</h2>
        {cross}
        <p class="sub">净差为“仅 C 成功”减去“仅 B 成功”，再除以同条件的配对环境总数，单位为百分点。</p>
        <h2>更换随机种子和运行顺序</h2>
        {seed_tbl}
        <p class="sub">每个种子每组 2,560 次。按种子轮换 C/A/B、A/B/C、B/C/A 的执行顺序。同一种子内，两种扰动级别共用启动物理参数。</p>
        """
        self.add("03　逐动作与配对结果",body,"主要指标　/　完成参考动作且未触发失败条件")

    def failures(self):
        m=self.main
        rows=[]
        for d in (0,1):
            for g in "ABC":
                r=by_arm(m,d,g)
                rows.append([f'd{d}　{glabel(g)}',rate(r["survival"]),rate(r["half"]/r["trials"]),*[f'{r[k]:,}' for k in ("hold_failure","position","tilt","drop","overlap")]])
        tbl=table(["条件与组别","平均进度","达到一半","保持期失败","位置","倾角","掉笔","重叠"],rows,"compact")
        enter=[pick(self.diag["entered"],d=d,arms="BC",group="C-B") for d in (0,1)]
        survive=[by_pair(m,d,"C-B") for d in (0,1)]
        h=by_arm(m,0,"A")
        hv=by_arm(m,0,"B")
        hard=by_arm(m,1,"B")
        body=f"""
        <h1>先看能否稳住，再看能否转完</h1>
        <p class="lead">无额外扰动时，A 有 <b>{rate(h['hold_failure']/self.n)}</b> 的试验在保持首帧时就终止，B 将这一比例降至 <b>{rate(hv['hold_failure']/self.n)}</b>。即便 B 稳住了起点，开始转动后仍有大量回合因位置或笔轴方向偏离而结束。</p>
        <h2>{leg()}能达到各段进度的试验占比</h2>
        <figure>{curves(m)}<figcaption>横轴为参考动作进度，纵轴为达到该进度的试验占比。起点记录进入第 0 帧的比例，终点为完整成功率。每个动作按自身帧数归一化，曲线每隔 1% 取样。</figcaption></figure>
        <h2>进度和首次终止原因</h2>
        {tbl}
        <p class="sub">“保持期失败”按时间归类，也计入右侧的具体原因。位置、倾角、掉笔均为触发次数，同一帧可同时触发，重叠列计出现多个判据的试验数。平均进度按每回合存活比例取均值。</p>
        {note(f'仅看 B 和 C 都进入运动段的环境。无额外扰动下保留 {enter[0]["n"]:,} 对，C 仍比 B 高 <strong>{pct(enter[0]["rate"])} 个百分点</strong>。训练扰动下保留 {enter[1]["n"]:,} 对，差为 <strong>{pct(enter[1]["rate"])} 个百分点</strong>。两组进入运动段时的实际状态仍可能不同。')}
        <div class="pairgrid rule">
          <div><h3>官方失败判据</h3><p>笔中心偏差超过 5.5 cm、笔轴夹角达到 65° 或掉笔均终止。笔中心低于手掌 7 cm，或连续 3 个控制步接触地面，均可触发掉笔。</p></div>
          <div><h3>官方进度计分</h3><p>完整成功记为 1。保持期终止记为 0。其他失败按非负终止帧号除以动作总帧数计分。即使在最后一帧触发失败，也不算成功。</p></div>
        </div>
        <p class="ref">判据来源　{link("位置与轴向阈值",SRC+"mdp/terminations.py")}　·　{link("掉笔检测",SRC+"dex5s_profile.py")}　·　{link("原版进度计算","evaluate.py")}</p>"""
        self.add("04　失败发生的时刻",body,"条件记号　/　d0 无额外扰动　·　d1 训练扰动")


    def switch(self):
        data=self.x["gate"]
        def control(d,g):
            return by_arm(data,d,g)
        def cell(d,g):
            return f'{rate(control(d,g)["rate"])}'
        # Use readable names independently from the short codes in the source data.
        entries=[("B","B","固定回放","固定回放"),("BC","B → C","固定回放","实时策略"),("C","C","实时策略","实时策略"),
                 ("CB","C → B","本环境 C 的保持记录","固定回放"),("H","保持偏置","固定回放","维持保持期末的滤波残差"),
                 ("Z","撤去补偿","固定回放","输入零残差，保留原滤波"),("Lag","延迟回放","固定回放","运动段补偿延后 100 ms")]
        rows=[]
        for code,name,initial,remaining in entries:
            rows.append([f'<b>{name}</b>',initial,remaining,cell(0,code),cell(1,code)])
        t=table(["方式","首帧保持","开始转动后","d0 成功率","d1 成功率"],rows,"switches compact")
        net=table(["切换的净效果（百分点）","无额外扰动","训练扰动"],
            [[name,margin(by_pair(data,0,k)),margin(by_pair(data,1,k))] for k,name in [
                ("BC-B","(B → C) − B　转动后接入实时策略"),
                ("C-CB","C − (C → B)　转动后保留实时策略"),
                ("C-BC","C − (B → C)　实时转动，比较起步"),
                ("CB-B","(C → B) − B　固定回放，比较起步")]],"compact")
        u=by_pair(data,0,"BC-B")
        v=by_pair(data,1,"BC-B")
        e0=share(self.main["energy"],0,"mean_share")
        e1=share(self.main["energy"],1,"mean_share")
        b0,b1=(share(self.similarity,d,"C_minus_B_rms_deg") for d in (0,1))
        body=f"""
        <h1>稳住起点之后，还需要实时反馈吗？</h1>
        <p class="lead">让两组在保持期执行逐帧相同的 B 指令。从运动第 0 帧起，一组继续回放，另一组启用实时策略。后者的成功率在 d0 提高 <b class="c">{pct(u['net'])}</b> 个百分点，在 d1 提高 <b class="c">{pct(v['net'])}</b> 个百分点。</p>
        <h2>在首帧保持结束时切换控制器</h2>
        {t}
        <p class="sub">种子 7117，每组每条件 1,280 次，含保持期失败。切换时保留前 49 帧的滤波状态与上一动作。</p>
        <h2>切换控制方式的收益来自哪个阶段？</h2>
        {net}
        <p class="sub">括号为配对 95% 区间。C 切到 B 时指令可能跳变。B → C 与 B 在切换前的原始与滤波指令完全一致。同样的指令在接触仿真中仍可能产生略有差别的起步状态。</p>
        <h2>大量关节补偿可以由参考帧解释</h2>
        <figure>{energy_plot(self.main)}<figcaption>只统计主实验 C 的成功回合，去掉保持期。对每个动作按帧和关节计算滤波残差的均方，再将占比在十个动作间等权平均。这些比例描述指令数值，不衡量机械能或对成功率的贡献。</figcaption></figure>
        {note(f'<strong>指令相似，执行结果仍会分化。</strong> 各关节的共同部分占残差均方的 {rate(e0)}（d0）和 {rate(e1)}（d1）。再用独立的 B 序列与成功的 C 逐帧比较，滤波残差之差的均方根分别约为 {b0:.2f}° 和 {b1:.2f}°。')}
        <p class="ref">均方分解　各关节时间均值的平方、逐帧均值的时间方差与同帧跨环境方差，三项之和为总均方。</p>
        """
        self.add("05　起步与运动阶段",body,"补充实验　/　时间切换与补偿幅值分解")

    def mechanism(self):
        data=self.x["mechanism"]
        r=by_arm(data,1,"R");m=by_arm(data,1,"M")
        boost=pick(data["disturbance"],group="(C-P)1-(C-P)0")
        q=by_pair(data,0,"C-P");u=by_pair(data,1,"C-P")
        j=by_pair(data,1,"C-J")
        defs=[["B","每个动作选定的单条成功记录。独立重复主实验 B。"],
              ["R","每个动作另取 16 条成功记录，每条分配给 16 个随机环境。每回合只用一条。"],
              ["M","合成补偿。将独立录制批次中所有成功指令逐帧缩放、限幅后平均，再用原滤波器。"],
              ["P","仅把 6 维笔观测替换为录制值。当前手指观测与上一动作仍然实时更新。"],
              ["J","仅把 44 维关节位置和速度替换为录制值。笔的观测和上一动作仍然更新。"],
              ["C","所有输入保持实时。独立重复主实验 C。"]]
        t=table(["组别","控制器获得的信息"],defs,"wrap compact")
        net=table(["完整实时策略相对各组的差值","无额外扰动","训练扰动"],
                  [[name,margin(by_pair(data,0,k)),margin(by_pair(data,1,k))]
                   for k,name in [("C-P","C − P　恢复笔观测"),("C-J","C − J　恢复关节观测"),
                                  ("C-R","C − R　比较其他成功序列"),("C-M","C − M　比较平均补偿")]],"compact")
        body=f"""
        <h1>策略是否使用了这一次的笔状态？</h1>
        <p class="lead">只把网络收到的笔观测换成另一次成功试验的同帧记录，保留手指反馈。相比完整策略，成功率在 d0 下降 <b>{pct(q['net'])}</b> 个百分点，在 d1 下降 <b>{pct(u['net'])}</b> 个百分点。</p>
        <h2>同一组独立环境中，分开替换观测或回放序列</h2>
        {t}
        <figure class="dotpanel">{channels_plot(data)}<figcaption>独立种子 6061，每条件每组 2,560 次。P、J 的替代观测均来自 B 采用的同一条成功记录。</figcaption></figure>
        <h2>配对差值与 95% 区间，单位为百分点</h2>
        {net}
        {note('输入共有 163 维。参考信息占 91 维，手指位置和速度占 44 维，笔中心与轴向占 6 维，上一动作占 22 维。笔的观测含噪声、延迟与丢帧，没有单独的笔速度输入。')}
        <p class="sub">开启扰动后，替换笔观测的降幅增大 {pct(boost["net"])} 个百分点 {ci(boost)}。替换可能造成手与笔的信息不一致，两个通道的降幅不能直接相加。下页用同环境记录再次检验。</p>
        <p class="ref">观测定义　{link("输入顺序与噪声",SRC+"config/policy.py")}　·　{link("笔的表示",SRC+"mdp/observations.py")}　·　{link("参考指令",SRC+"mdp/commands.py")}</p>"""
        self.add("06　输入通道与回放选择",body,"补充实验　/　观测替换与录制样本敏感性","dense")

    def pulse(self):
        data=self.x["pulse"]["pulse"]
        def e(k,part="full"):
            return pick(data[part],metric=k)
        def score(k):
            q=e(k)
            return f'{q["count"]:,} / {q["n"]:,}　<b>{rate(q["estimate"],2)}</b>'
        def loss(g):
            r=e(g+"cost")
            return f'{pct(r["estimate"],2)}　<span class="small">{ci(r,2)}</span>'
        outcomes=table(["施力后控制方式","假扰动组","施力组","损失及区间（百分点）"],
           [[name,score(g+"0"),score(g+"1"),loss(g)] for g,name in [("S","S　沿用原计划"),("Y","Y　更新手指反馈"),("L","L　完整实时反馈")]],"numbers")
        diffs=[]
        for key,what in [("L1-S1","施力后，L 相对 S"),("L1-Y1","施力后，L 相对 Y"),
                         ("LS_interaction","扣除假扰动差值后，L 相对 S"),("LY_interaction","扣除假扰动差值后，L 相对 Y")]:
            diffs.append([what,*[f'<b>{diff(e(key,p)["estimate"],2)}</b> <span class="small">{ci(e(key,p),2)}</span>' for p in ("full","all_worlds")]])
        t=table(["成功率差（百分点）","原计划成功且可比较","所有稳定环境"],diffs,"compact")
        r=e("LS_interaction");p=e("LY_interaction")
        assert r["lo"]<0<r["hi"] and p["lo"]<0<p["hi"]
        audit=pick(self.x["audit"],phase="pulse")
        w=pick(self.windows,seed=6607)
        wt=table(["L 相对其他控制方式减少的额外误差","笔中心位置（mm）","笔轴角度（°）"],
                 [[label,self.window_cell(6607,"pos_cm",k),self.window_cell(6607,"tilt_deg",k)]
                  for label,k in [("相对同环境回放 S","LS_error_reduction"),("相对更新手指反馈 Y","LY_error_reduction")]],"compact")
        body=f"""
        <h1>轻推一次，成功率差异有多大？</h1>
        <p class="lead">预先录好当前环境的成功动作后，回放时受一次轻推也常能转完。扣除假扰动差异后，实时反馈相对回放的净增益为 <b>{diff(r['estimate'],2)} 个百分点</b>，95% 区间包含零，无法确认全程成功率有提升。</p>
        <div class="row"><div class="label">先录制</div><p>在 d0 下用新种子 6607，对 1,280 个环境各运行一次实时策略，录下指令与笔观测。S 拥有本环境的专属计划，比主实验 B 获得的信息更多。</p></div>
        <div class="row"><div class="label">再施力</div><p>在 1/4、1/2、3/4 进度中随机选一个时点，沿随机方向施力 0.30 秒。峰值为笔重力的 1.5 倍，按指数衰减。假扰动组同期外力为零。</p></div>
        <div class="row"><div class="label">再分组</div><p>各组指令到施力首帧结束时完全相同。之后 S 继续回放，Y 实时推理但笔的 6 维输入沿用本环境的无扰动记录，L 读取全部实时观测。Y 仍可由手指接触间接感知扰动。</p></div>
        <h2>原计划成功且均进入施力时刻的环境</h2>
        {outcomes}
        <p class="sub">原计划成功 {data["original"]:,} 次，其中 {data["pre_failure"]:,} 个环境至少一组在施力前已终止，保留 {data["eligible"]:,} 对。施力首帧的失败也计入。损失为假扰动成功率减施力成功率，括号为配对 95% 区间。</p>
        <h2>扣除重复仿真本身的差异</h2>
        {t}
        <p class="sub">校正值为施力时的差值减去假扰动时的差值，扣除无外力时重复仿真分叉带来的差异。</p>
        <h2>短时间内的跟踪误差有小幅变化</h2>
        {wt}
        <p class="sub">以首个受力步读数为零点，取 100 至 500 毫秒内的平均误差，各组减去假扰动误差后再比较。正值表示 L 的额外误差更小。探索性分析限于读数完整的 {w["complete"]:,} 对，可能受提前终止影响。</p>
        <p class="ref">核查　施力前原始和滤波指令最大误差均为零。施力向量与求解器读数的最大分量偏差为 {audit["solver_force_abs_error_N"]:.2g} N。</p>
        """
        self.add("07　运动中受扰恢复",body,"补充实验　/　单次脉冲与同步假扰动","dense")

    def window_cell(self,seed,metric,quantity):
        r=pick(pick(self.windows,seed=seed)["estimates"],metric=metric,quantity=quantity)
        v=10 if metric=="pos_cm" else 1
        return (f'<b>{r["estimate"]*v:.2f}</b> <span class="small">[{r["lo"]*v:.2f}, {r["hi"]*v:.2f}]</span>').replace(">-",">−").replace("[-","[−").replace(", -",", −")


    def pressure(self):
        data=self.stress
        def e(g,m,source="eligible"):
            return pick(data[source+"_results"],g=g,metric=m)
        def gain(g,m):
            a=e(g,m+"_adjusted")
            return f'<b>{diff(a["estimate"],2)}</b> <span class="small">{ci(a,2)}</span>' if g>0 else "基线"
        def val(g,k):
            return rate(e(g,k)["estimate"],2)
        def adjusted(g,metric):
            return diff(e(g,metric+"_adjusted")["estimate"],2)
        tab=table(["峰值","S 回放","Y 回放笔观测","L 实时","校正后 L − S","校正后 L − Y"],
                [[f"{g:g} 倍",val(g,"S"),val(g,"Y"),val(g,"L"),gain(g,"LS"),gain(g,"LY")]
                 for g in [0,1.5,3,6,12]],"compact")
        w=pick(self.windows,seed=9209)
        first=pick(self.x["pulse"]["pulse"]["full"],metric="LS_interaction")
        second=e(1.5,"LS_adjusted")
        assert first["lo"]<0<first["hi"] and second["lo"]>0
        short=table(["L 减少的额外误差","笔中心位置（mm）","笔轴角度（°）"],
                 [[lab,self.window_cell(9209,"pos_cm",k),self.window_cell(9209,"tilt_deg",k)]
                  for lab,k in [("相对同环境回放 S","LS_error_reduction"),("相对回放笔观测 Y","LY_error_reduction")]],"compact")
        audit=max(q["solver_max_error_N"] for q in data["checks"])
        all12=pick(data["discordance"],sample="all_worlds",g=12,contrast="L-S")
        r=e(12,"LS_adjusted","all_worlds")
        body=f"""
        <h1>逐档增加外力，闭环能挽回多少？</h1>
        <p class="lead">另用 1,280 个环境重复轻推并测试更强的冲击。峰值达到笔重力的 12 倍时，完整实时策略的成功率为 <b class="c">{val(12,"L")}</b>，同环境回放为 <b class="b">{val(12,"S")}</b>。扣除假扰动差值后，二者相差 <b>{adjusted(12,"LS")} 个百分点</b>。</p>
        <h2>各组从同一条专属计划出发</h2>
        <p>在看到前页成功率后固定此探索方案。新种子 9209，每个环境用相同的方向、时点与衰减曲线，只改变峰值。无外力原计划成功 {data["original"]:,} 次，其中 {data["pre_failure"]:,} 个环境有分支提前终止，保留 {data["eligible"]:,} 对。施力首帧后才允许切换策略。</p>
        <div class="loose">{tab}</div>
        <p class="sub">右两列单位为百分点，括号为配对 95% 区间。Y 读取原计划同帧笔观测。高三档超过训练时对笔施加的平移力范围，动作和笔形不变。</p>
        <h2>筛选可行的原计划会改变结果吗？</h2>
        <figure>{forceplot(data)}<figcaption>横轴为校正后净差（百分点）。实心点和横线表示可比样本的估计和 95% 区间，空心点表示全部环境的估计。</figcaption></figure>
        <p class="sub">最高档全部环境中仅 L 成功 {all12["better"]} 次，仅 S 成功 {all12["worse"]} 次，扣除基线差 {all12["sham_net_count"]} 次后净增 {all12["adjusted_count"]} 次，约 {pct(r["estimate"])} 个百分点 {ci(r)}。</p>
        <h2>复测 1.5 倍轻推后 100 至 500 毫秒的变化</h2>
        {short}
        <p class="sub">误差表只按原计划、零外力和 1.5 倍分支筛选，{w["complete"]:,} 对读数完整。两批轻推的短时改善接近。全程成功率采用各自主分析样本，净增 {pct(first["estimate"])} 和 {pct(second["estimate"])} 个百分点，只有后者的区间不含零。</p>
        <p class="ref">核查　受力分量最大误差 {audit:.2g} N，数值不稳定 {data["unstable_any"]} 次。区间未校正多重比较。结果仅适用于仿真。</p>
        """
        self.add("08　外力强度与纠偏",body,"补充实验　/　五档外力与同环境配对","dense")


    def mass(self):
        m=self.main
        data=self.mass_results
        def profile(g,top):
            return pick(self.initial_profile,metric="slide_mm",signed="False",upper=str(top),group=g)
        edges=(5,10,15,20)
        assert sum(int(profile("B",k)["trials"]) for k in edges)==self.n
        reset=table(["开局轴向偏移绝对值","0 至 5 mm","5 至 10 mm","10 至 15 mm","15 至 20 mm"],
                    [["d1　每组次数",*[f'{int(profile("B",k)["trials"]):,}' for k in edges]],
                     *[[glabel(g),*[rate(float(profile(g,k)["rate"])) for k in edges]] for g in "BC"]],"compact profile")
        def row(b,d,g):
            return pick(m["physical"],d=d,group=g,parameter="mass_g",band=b)
        obs=[]
        for j,lab in enumerate(("轻　20 至 38.3 g","中　38.3 至 56.7 g","重　56.7 至 75 g")):
            obs.append([lab,f'{row(j,0,"B")["trials"]:,}',*[rate(row(j,d,g)["rate"]) for d in (0,1) for g in ("B","C")]])
        observed=table(["质量分层（约）","每组次数","d0　B","d0　C","d1　B","d1　C"],obs,"compact")
        t=table(["设定质量","每组次数","A 完成率","B 完成率","C 完成率","C − B 及区间"],
              [[f"{w:g} g",f'{pick(data["full"],target_g=w,group="B")["trials"]:,}',
                *[rate(pick(data["full"],target_g=w,group=g)["rate"]) for g in "ABC"],margin(pick(data["pairs"],target_g=w,contrast="C-B"))]
               for w in (25,47.5,70)],"numbers")
        b,c,interaction=[pick(data["changes"],contrast=k) for k in ("B","C","(C-B)70-(C-B)25")]
        x=pick(m["disturbance"],group="(C-B)1-(C-B)0")
        bcost,ccost=[pick(m["disturbance"],group=g) for g in ("B","C")]
        body=f"""
        <h1>只改变笔的质量，会发生什么？</h1>
        <p class="lead">主实验中，无额外扰动时 B 在轻笔组的成功率为 <b>{rate(row(0,0,'B')['rate'])}</b>，重笔组为 <b>{rate(row(2,0,'B')['rate'])}</b>。为分辨这是否与笔本身的重量有关，另取独立环境，逐个配对改变质量。</p>
        <h2>先看主实验中的关联</h2>
        {observed}
        <p class="sub">把官方质量区间等分为三档，表中端点四舍五入。每一行的 d0 与 d1 物理参数相同。分层后其他物理参数仍有变化。A 在所有档位均未完整成功。</p>
        <h2>再做受控比较</h2>
        <p>独立种子 8123，采用 d0 与同一套 B 记录。每个动作 128 个环境，分别设为 25、47.5 和 70 g，按实心圆柱公式更新转动惯量。尺寸、质心位置、手部参数与初态均经过配对核对。</p>
        <div class="loose">{t}</div>
        <p class="sub">最后一列为百分点和配对 95% 区间。下方的变化量由同环境 70 g 的结果减去 25 g 的结果。</p>
        {note(f'从 25 g 增到 70 g，B 的成功率变化为 <strong>{diff(b["estimate"])} 个百分点</strong> {ci(b)}，C 为 <strong>{diff(c["estimate"])} 个百分点</strong> {ci(c)}。两组差距扩大 <strong>{pct(interaction["estimate"])} 个百分点</strong> {ci(interaction)}。')}
        <h2>开启训练扰动后，闭环优势又增加了多少？</h2>
        <p>回到完整主实验，d1 相对 d0 的成功率变化为 B {diff(bcost['net'])} 个百分点、C {diff(ccost['net'])} 个百分点。两者差距扩大了 <b>{pct(x["net"])} 个百分点</b>，配对 95% 区间为 {ci(x)}。这个变化远小于 d0 中已有的 {pct(by_pair(m,0,'C-B')['net'])} 个百分点差距。</p>
        <div class="loose">{reset}</div>
        <p class="sub">从配对初态还原 d1 的笔轴向偏移。每档含右端点。d1 同时有外力和关节冻结，分层结果只描述关联。</p>
        """
        self.add("09　质量与训练扰动",body,"补充实验　/　质量干预均在官方训练范围内")

    def audit(self):
        m=self.main
        sens=self.sensitivity
        stats=[r for r in self.x["audit"] if r["phase"]=="main"]
        imax=max(r["max_init"] for r in stats)
        omax=max(r["max_obs"] for r in stats)
        warn=sum(x["epa"] for x in self.diag["solver_warnings"] if x["batch"].startswith("main_"))
        rows=[]
        for d in [0,1]:
            for g in "ABC":
                v=pick(sens["changes"],d=d,group=g)
                rows.append([f"d{d}　{glabel(g)}",rate(v["rate_orig"],2),rate(v["rate_large"],2),
                             diff(v["change"],2),f'{v["changed"]:,} / {v["n"]:,}'])
        t=table(["条件与组别","原容量 24","复测容量 64","变化（百分点）","成败改变数"],rows,"compact")
        largest=max(abs(v["change"]) for v in sens["changes"])
        extra=sum(sens["warnings"][k] for k in ("sensitivity0","sensitivity1"))
        new0,new1=[by_pair(sens,d,"C-B") for d in (0,1)]
        orig=[pick(self.diag["seed_pairs"],d=d,contrast="C-B",seed=42) for d in (0,1)]
        body=f"""
        <h1>配对和数值误差会改变结论吗？</h1>
        <p class="lead">46,080 次主实验中，<b>没有回合触发官方数值不稳定判据</b>。日志中仍出现过接触求解器容量警告。保留原始结果，另在同一批环境中改变该容量做敏感性检查。</p>
        <h2>怎样保持同一次试验的可比性</h2>
        <div class="row"><div class="label">先配对</div><p>每个种子下，十个动作各分配 256 个环境，三个种子共 7,680 个环境。各组复用物理参数并重设随机数。同一条件下，不同组相对首组的初态与初始观测最大绝对差分别为 <span class="mono">{imax:.2g}</span> 和 <span class="mono">{omax:.2g}</span>。</p></div>
        <div class="row"><div class="label">再计分</div><p>在官方程序生成终止和超时标签后阻止自动重置，防止失败较早的组多消耗随机数。每组运行相同控制步数，只取各行动作的首次结束，之后不计分。较短动作的补齐帧被剔除。</p></div>
        <div class="row"><div class="label">核对输入</div><p>逐步核对参考帧与关节参考。物理参数、外力向量、关节冻结掩码、相机观测年龄及末端随机数状态的哈希在各组一致。由即时姿态决定的力矩和真实接触力仍会不同。A 残差和 B 回放误差均严格为零。</p></div>
        <h2>扩大碰撞求解器的 EPA 边界缓冲区</h2>
        <p>主实验有 {warn} 条 EPA 容量告警，日志含终止后未计分的时段，无法将警告逐一对应到有效回合。只在独立进程内把容量从 24 扩到 64，复测种子 42 的 A/B/C，记录到 {extra} 条同类告警。</p>
        <div class="loose">{t}</div>
        <p class="sub">原始批次与复测每条件每组各 2,560 次。单组成功率的最大绝对变化为 {pct(largest,2)} 个百分点。重复运行也会产生数值分叉，不能将每个翻转都归因于缓冲区容量。复测结果不并入主表。</p>
        {note(f'同样取种子 42，C 相对 B 的优势在 d0 从 {pct(orig[0]["net"])} 变为 <strong>{pct(new0["net"])} 个百分点</strong>，在 d1 从 {pct(orig[1]["net"])} 变为 <strong>{pct(new1["net"])} 个百分点</strong>。')}
        <h2>如何理解 95% 区间</h2>
        <p>固定策略、录制库与这十个动作。按种子和动作分层，在每层内以完整配对环境为单位有放回抽样 {self.reps:,} 次，取差值分布的 2.5% 和 97.5% 分位数。区间反映环境抽样波动，不覆盖新动作、重新训练或其他录制库带来的不确定性。补充比较未作多重检验校正。</p>
        """
        self.add("10　复现与数值核查",body,"稳健性检查　/　同一批环境的数值敏感性复测","dense")

    def boundary(self):
        b=self.main
        lo,hi=[by_pair(b,d,"C-B") for d in (0,1)]
        strong=pick(self.stress["eligible_results"],g=12,metric="LY_adjusted") if hasattr(self,"stress") else None
        channel=(f'最高档受力下，保留手指反馈并恢复实时笔观测，净增 {pct(strong["estimate"])} 个百分点 {ci(strong)}。' if strong else "")
        worst=min([v for v in b["byclip"] if v["d"]==1 and v["group"]=="C"],key=lambda v:v["rate"])
        body=f"""
        <h1>这些结果把能力边界划在哪里？</h1>
        <p class="lead">在已有参考动作的条件下，固定时序补偿确实有效。要把成功率从约两三成提高到接近九成，还需要根据本回合状态实时调整。对新动作与新几何的能力仍未测定。</p>
        <div class="row"><div class="label">Level 1</div><p><b>可复用的逐帧补偿有直接证据。</b> B 在不同环境中能完成约两到三成的试验。该结果说明存在可回放的共同模式，不能据此断定网络内部逐帧查表，也不能把一次选出的 B 当作所有开环控制器的上界。</p></div>
        <div class="row"><div class="label">Level 2</div><p><b>已知动作下的在线纠偏有实验支持。</b> 保持同样的起步指令后，在转动阶段接入策略仍有很大收益。{channel}训练扰动下最难的动作 {worst["clip"][-3:]}，C 完成率为 {rate(worst["rate"])}。</p></div>
        <div class="row"><div class="label">Level 3</div><p><b>现有试验不足以判定。</b> 十个动作都在训练集中，笔仍是指定尺寸范围内的圆柱，d1 是训练使用的扰动。强脉冲只扩展外力范围，不能证明对新动作、异形笔或真实机器人泛化。</p></div>
        <h2>下一轮怎样真正检验泛化</h2>
        <p>冻结现有模型，先逐项改变一个因素，再组合测试。每个条件下同时记录全程成功率、进度与首次失败原因。先用能完成任务的控制器确认环境可行，避免把物理上不可行的参考动作当作策略失效。</p>
        <div class="loose"><table class="wrap compact"><thead><tr><th>留出因素</th><th>检验方法</th></tr></thead><tbody>
        <tr><td>未见动作</td><td>另采集同格式的可执行参考，在训练动作中去重。若重新训练，按整类动作留出，避免相邻帧泄漏。对新参考的跟踪和自主生成动作应单独评测。</td></tr>
        <tr><td>未见几何</td><td>保持已有动作，先匹配质量、长度和质心，再将圆柱换为截面或两端形状不同的笔。另做质量、转动惯量和表面材料的单因素扫描。</td></tr>
        <tr><td>未见初态</td><td>沿笔轴与垂直方向分别改变起点，并加入旋转误差。按实际初始位姿分档，绘制成功率随偏移变化的曲线，检查不同动作的稳定范围。</td></tr>
        </tbody></table></div>
        <p class="sub">如果允许预先在新动作上录制 B，应将它列为有额外示范的对照，与零样本成绩分开。先固定判据，最后才用测试集。</p>
        <h2>版本和复查入口</h2>
        <table class="wrap compact">
        <tbody>
        <tr><td>仓库</td><td>{link("unitreerobotics/unitree_dex5s_pen_spin","README.md")}　<code>0f39c6abad55</code>　·　{link("官方成绩","docs/RESULTS.md")}</td></tr>
        <tr><td>仿真环境</td><td>Ubuntu 24.04 / WSL2，RTX 4070 Ti SUPER，Python 3.12.3，PyTorch 2.11.0 + CUDA 13.0，Isaac Lab <code>e4df255fc38a</code>，Newton <code>71eeba16a717</code>，MuJoCo-Warp 3.15.0</td></tr>
        <tr><td>核对结果</td><td>在解压目录运行 <code>python3 abc/verify.py</code> 检查文件哈希和主表。全部数据与脚本包含于复现包。离线重算、环境安装和各阶段命令见 README。</td></tr>
        </tbody></table>
        <p class="sub">按官方锁定依赖安装后，uv 仍报告 7 项包版本约束冲突。启动时也有摩擦与初始关节限位警告。所有版本和原始告警均随包保留。官方脚本复测、单元测试和独立统计核对已完成。</p>
        """
        self.add("11　结论与适用范围",body,"研究范围　/　仿真中的已知动作跟踪　·　未连接或驱动实体机械手","dense")


    def render(self,args):
        self.title()
        self.methods()
        self.clips()
        self.failures()
        if "gate" in self.x:
            self.switch()
        if "mechanism" in self.x:
            self.mechanism()
        if "pulse" in self.x:
            self.windows=read(args.tables/"response_window.json")
            self.pulse()
        if (args.tables/"stress.json").exists():
            self.stress=read(args.tables/"stress.json")
            self.pressure()
        if (args.tables/"mass.json").exists():
            self.mass_results=read(args.tables/"mass.json")
            self.mass()
        if (args.tables/"sensitivity.json").exists():
            self.sensitivity=read(args.tables/"sensitivity.json")
            self.audit()
        if "pulse" in self.x or self.draft:
            self.boundary()
        if not self.draft:
            assert len(self.pages)==11
        css=Path(__file__).with_name("report.css").read_text(encoding="utf-8")
        parts=["<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>Dex5s 转笔策略的固定补偿与实时反馈</title><style>",css,"</style></head><body>"]
        for i,(sub,body,foot,cls) in enumerate(self.pages,1):
            label="开发预览" if args.draft else "控制策略消融"
            parts.append(f"""<section class="sheet {cls}" id="p{int(sub[:2])}"><header><div class="logo"><b>DEX5S</b><i></i> PEN SPIN　/　{label}</div><div>{sub}</div></header><div class="paper">{body}</div><footer><span>{foot}</span><b>2026.12.28 <span class="page">{i:02d} / {len(self.pages):02d}</span></b></footer></section>""")
        parts.append("</body></html>")
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text("".join(parts),encoding="utf-8")
        print(args.out,len(self.pages),"pages")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tables",type=Path,default=Path("tables"))
    p.add_argument("--still",type=Path,default=Path("art/case-strip.png"))
    p.add_argument("--out",type=Path,default=Path("report.html"))
    p.add_argument("--draft",action="store_true")
    a=p.parse_args()
    Paper(a).render(a)


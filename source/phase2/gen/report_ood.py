"""Build the self-contained A4 research report from verified study summaries."""
from pathlib import Path
import argparse,sys,base64,json,functools,html,math
import numpy as np
import pandas as pd
from design import ROOT,CLIPS,LENS
from collect import read
from evidence import UNIT
import plots as fig
from plots import Canvas,Panel,A,B,C,INK,MUTED,LINK,VIOLET,RED,GRID,W,G
import stats

def val(x,n=1):
    return f'{float(x):.{n}f}'.replace('-','−')
def pct(x,n=1):return val(100*x,n)+'%'
def points(x,n=1):
    a=float(x)*100
    return ('+' if a>=.5*10**(-n) else '')+val(a if abs(a)>=.5*10**(-n) else 0.,n)
def ci(z,lo='lo',hi='hi',scale=100,n=1):
    return '['+val(z[lo]*scale,n)+', '+val(z[hi]*scale,n)+']'
def n(z):return f'{int(z):,}'
def b(z,k=''):return f'<strong class="{k}">{z}</strong>'
def tt(z):return '<tt>'+str(z)+'</tt>'
def link(url,txt):return f'<a href="{url}">{txt}</a>'
def para(z,cls=''):return f'<p class="{cls}">{z}</p>'
def label(z):return f'<h2>{z}</h2>'
def lead(z):return para(z,'lead')
def sub(z):return para(z,'sub')
def note(z):return '<div class="note">'+para(z)+'</div>'
def cite(z):return para(z,'cite')
def text(s):return str(s)
def rows(pairs):
    return ''.join(f'<div class="row"><div class="label">{h}</div><p>{q}</p></div>' for h,q in pairs)
def duo(h1,t1,h2,t2):
    return f'<div class="duo"><div><h3>{h1}</h3><p>{t1}</p></div><div><h3>{h2}</h3><p>{t2}</p></div></div>'
def panel(g,caption=''):
    return '<figure class="plate">'+g+('<figcaption>'+caption+'</figcaption>' if caption else '')+'</figure>'
def table(headers,content,cls='compact',mark=(),widths=None):
    if isinstance(headers,str):headers=headers.split('|')
    cols=('<colgroup>'+''.join(f'<col style="width:{x}%">' for x in widths)+'</colgroup>') if widths else ''
    head='<thead><tr>'+''.join(f'<th>{a}</th>' for a in headers)+'</tr></thead>'
    def rend(i,row):
        assert len(row)==len(headers),(row,headers)
        return ('<tr class="mark">' if i in mark else '<tr>')+''.join(f'<td>{q}</td>' for q in row)+'</tr>'
    return f'<table class="{cls}">'+cols+head+'<tbody>'+''.join(rend(i,row) for i,row in enumerate(content))+'</tbody></table>'
def box(z):return '<div class="square">'+para(z)+'</div>'
def triple(trios):
    return '<div class="intro">'+''.join(f'<div><div class="num {k}">{x}</div><label>{lab}</label></div>' for k,x,lab in trios)+'</div>'
def row(df,**want):
    t=df
    for k,v in want.items():
        t=t[t[k]==v]
    assert len(t)==1,(want,len(t),list(df))
    return t.iloc[0]

def ar(z,f='rate'):return pct(z[f])
def curve(key,x,arm='C',study='confirm'):
    return row(T('curves'),study=study,factor=key,x=x,arm=arm)
def mass(x,arm='C'):return curve('mass',x,arm)
def gap(k,x,contrast='C-B',study='confirm'):
    return row(T('contrasts'),factor=k,x=x,contrast=contrast,study=study)
def figimage(file):
    src=base64.b64encode((data/'meta/figs'/file).read_bytes()).decode()
    return '<img alt="实测配对世界的三维重建" src="data:image/png;base64,'+src+'">'
def evidence(key,desc):
    return link(row(T('domain'),field=key).url,desc)
def repo(file,lines,desc):
    return link('https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/'+UNIT+'/'+file+'#L'+str(lines),desc)
def task(file,lines,desc):return repo('src/unitree_dex5s_pen_spin/tasks/pen_spin/'+file,lines,desc)

@functools.lru_cache(maxsize=None)
def T(name):
    return pd.read_csv(tables/(name+'.csv'))
@functools.lru_cache(maxsize=None)
def old(name):
    return pd.read_csv(prior/(name+'.csv'))

chapters={}
def chapter(k,group,title,ref,needs='',cls=''):
    def wrap(fn):
        chapters[k]=(fn,group,title,ref,needs.split(),cls)
        return fn
    return wrap

def build(d,t,p,filename,draft=False):
    global data,tables,prior
    data,tables,prior=d,t,p
    T.cache_clear();old.cache_clear()
    filename.parent.mkdir(parents=True,exist_ok=True)
    fig.setdir(filename.parent/'figures')
    keep=[]
    for k,(fn,group,title,ref,needs,cls) in sorted(chapters.items()):
        if draft and not all((tables/(s+'.csv')).exists() for s in needs):
            print('omitting',k);continue
        s=fn()
        assert 'nan%' not in s and 'nan,' not in s and 'None<' not in s
        header=f'<header><span class="logo"><b>DEX5S</b><i></i>转笔策略的泛化边界</span><span>{group}　<small>/　{int(k):02d}</small></span></header>'
        footer=f'<footer><span>{ref}</span><b>SIM　<span class="page">{k:02d}</span></b></footer>'
        keep.append(f'<section class="sheet {cls}" id="p{k}"><div class="paper">{header}<h1>{title}</h1>{s}</div>{footer}</section>')
    css=Path(__file__).with_name('ood.css').read_text()
    doc='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>Dex5s 转笔策略的泛化边界 · 冻结策略实验</title><style>'+css+'</style></head><body>'+''.join(keep)+'</body></html>'
    filename.write_text(doc,encoding='utf-8')
    print('report',len(keep),filename,len(doc),flush=True)

@chapter(3,'实验设计','三组共享同一只手、同一支笔和同一段动作','方法　·　trial_plan.md、confirmation.md、protocol.py、donors.csv')
def methods():
    ds=T('donors')
    a=T('data_index').query('arm=="A"')
    assert a.success.sum()==0
    assert [mass(35,g).hold_fail for g in 'ABC']==[927,1,0]
    assert mass(35,'A').half_reached==0
    assert ds.ok.sum()==1261 and ds.self_ok.sum()==1245 and ds.donor_self.all()
    return (lead('每个世界是一段动作和一组随机化条件。配对时固定动作、指垫、关节和接触参数、初始状态、相机误差及丢帧过程。只替换残差生成方式。换物理档位时再固定其余坐标，逐项核对求解器收到的值。')
        +panel(figimage('views2.png'),'同一支 150 g 笔，动作 001，种子 10131，第 0 行。青线为目标轴。A、B 分别停在首次失败帧，C 最终转完。画面来自实测轨迹的正运动学重建，用于解释评分。')
        +label('三种控制共有的部分')
        +box('当前伺服目标 = 参考关节角 + 滤波残差 − 编码器偏置<br>滤波残差 = 0.7 × 上步滤波残差 + 0.3 × clip（0.5 × 本步原始输出，−0.6，0.6）')
        +table('组别|残差指令|可以回答的问题',[
             (b('A　参考','a'),'原始输出恒为零，滤后也为零。','参考与底层伺服能否自行完成？'),
             (b('B　回放','b'),'按帧回放标准笔的成功残差，滤波不变。','固定的逐帧补偿能迁移多少？'),
             (b('C　在线','c'),'冻结网络，每 20 ms 根据当前观测计算。','在相同环境中，在线调整多完成多少？')],'wrap trim',widths=[17,46,37])
        +sub('“开环”只指策略残差层。三组的关节位置伺服、增益、摩擦、限幅和接触动力学都保留。A 与 B 都有低层反馈。')
        +para(f'本轮 {len(a)} 个含 A 的设置共 {n(a.worlds.sum())} 次，A 从未完成整段。只看 35 g 质量确认，1,280 次中 A 有 927 次在转动前已经失败，剩余 353 次均未走完一半。B、C 在起始保持期分别仅失败 1 次、0 次。重置数值差异及新种子复核见第 47 页。')
        +label('预录不接触测试世界')
        +para('另用种子 271828，每段 128 个标准世界。C 共成功 1,261/1,280 次。逐动作选出滤后残差最接近成功均值的一条真实轨迹，连同保持段的原始动作一次冻结。选取过程完全不读回放得分。')
        +para('回到录制世界，1,245/1,261 条成功记录再次成功，选中的十条全部成功。即使输入、滤后残差和伺服目标逐帧相同，接触求解仍可能分叉。精确复现的是指令，小幅得分波动须用独立批次判断。')
        +cite('代码依据　'+evidence('部署残差','残差与编码器偏置')+'　·　'+evidence('评测入口','官方评测入口')+'　·　'+task('mdp/terminations.py','11-L18','位置与方向阈值')))

@chapter(4,'配置审查','训练覆盖了什么，哪些范围仍有疑问','来源　·　domain.csv 提供逐项链接，config_sources.csv 标明 96 个字段中哪些内嵌于权重。',cls='tightpage')
def domains():
    return (lead('核对了权重、发布配方、训练入口及实际运行的评测设置。ID 与 OOD 均指某一被改变的坐标。即使一支笔的参数全在范围内，训练与评测的联合分布也有差别。')
         +label('公开配方与本次干预')
         +table('变量|训练代码与配置|本次固定点或变化方式',[
            ('质量','20–75 g，启动时抽样。','35 g。保持外形，按均质圆柱更新三轴惯量。'),
            ('外形','直径 14.5–18.5 mm，长 195–255 mm。','直径 16 mm、长 230 mm。改一项，质量不变，惯量随之更新。'),
            ('质心','笔局部 X 为 ±35 mm，横向 Y、Z 各 ±0.4 mm。','默认居中。只平移轴向质心，外形和原质心惯量保持不变。'),
            ('滑动摩擦','硅胶 0.3–0.7，金属 0.1–0.3，各有 64 个等距档。','取第 33 档，约 0.5032 与 0.2016。只改 44 个手碰撞几何中 21 个硅胶面的系数。'),
            ('指垫与手','10 块指垫共用一个网格档，缩放 0.97–1.03，共 5 档。手部质量和惯量乘数 0.4–1.5。','保留评测随机化，逐世界记录真实指垫档、手惯量、关节增益、偏置及求解参数。'),
            ('握姿','参考起点的轴向、横向、扭转、偏摆上限为 20 mm、8 mm、20°、6°。合成扩展为 35 mm、20 mm、180°、10°。','无偏移为中心。单独移动笔或转动拇指。实测锚点、合成几何筛选和课程会改变可达范围。'),
            ('视觉','固定延迟 20 ms，丢帧起始概率 5%，延续 78%，连续最多 40 帧。世界模型内起始概率为 3%。','只改固定读取延迟。保留偏置 ±8 mm、±0.05 rad 及抖动 ±2 mm、±0.015 rad。'),
            ('外扰','笔受峰值 1–2 倍自重的衰减线力，持续 0.2–0.4 s。另有力矩、指尖受力与电机冻结。','统一用官方 d0。外力扫描另施加一次 0.3 s 线力，方向及时刻配对，不施加额外力矩。')],'wrap trim',widths=[17,42,41])
         +label('为什么不能把每个范围内的点都算成训练样本')
         +para('发布配方指定的 27 个实测锚点中，轴向偏移覆盖 −32.6 至 +19.5 mm，拇指滚转相对首帧覆盖 −11.7° 至 +4.6°。训练还以这些起点合成并筛选握姿。轴向和关节角并没有被保证独立均匀覆盖。')
         +para('另一个差别在接触参数。训练专用课程给 95% 的世界抽取 0.0001–0.0006 m 的低扭转摩擦，余下使用常规分布。官方评测入口沿用常规 0.0025–0.01 m 范围。两者均为对数均匀抽样。主曲线使用评测设置，另在复核批次恢复训练混合比例。')
         +sub('日志提示 Newton 的原生动态关节摩擦字段被忽略。宇树另用'+evidence('关节干摩擦','速度相关的干摩擦曲线')+evidence('每步更新','逐物理步更新')+'。本研究的滑动摩擦扫描改变的是指垫接触面。初始化还提示默认角限幅，分析按实际重置状态核对。')
         +note('<b>证据边界</b>　权重只存了 10 项配置，与发布文件逐项一致。36 个文件有双机摘要，另 7 个与台式机上的发布提交核对。没有原始训练日志，无法证明某一数值或组合曾以特定频率出现。')
         +cite('原始依据　'+'　·　'.join(evidence(k,txt) for k,txt in [('训练入口','发布配置'),('质量、直径','训练入口'),('长度与质心','物体随机化'),('视觉丢帧','相机'),('扭转分布','接触'),('外力与力矩','外力'),('留出定义','留出规则')])))

@chapter(5,'评分与估计','把独立证据和探索性结果分开','统计方法　·　stats.py、confirmation.md、sensitivity.md、refinement.md、pairing.csv')
def scoring():
    return (lead('成功需要在 49 步起始保持和整段转动中始终满足官方阈值。十段动作长 471–880 帧，控制频率 50 Hz，物理频率 200 Hz。沿用上轮容量检查，碰撞求解器的 EPA 缓冲从 24 增至 64。每个世界只取首回合。')
        +label('什么时候算失败')
        +rows([('轨迹偏离','笔中心位置误差大于 55 mm，或有方向的笔轴与目标夹角达到 65°。轴向滚转本身不在这个角度里。'),
               ('掉笔标志','笔中心低于手掌超过 70 mm，或连续三个控制步都出现地面约束标志。每步包含四个物理子步，任一个检出即可。两种路径共用同一个标志。'),
               ('终止计数','动作末帧同时越界仍计失败。多个原因可以同帧成立。首个终止决定整段成绩，保持期间失败也进入分母。数值异常单独核查，不事后筛除。')])
        +label('按问题分配世界')
        +table('分析层|种子|每段|用途',[
           ('成功录制','271828','128','标准笔录制和自身重放。'),
           ('初筛','10021','32','九个单变量剖面，共用一个标称点。'),
           ('质量确认','10131、10139','各 64','18 档质量。云端按 C、B、A 顺序，桌面按 A、B、C。'),
           ('阈值加密','16281','160','只跑 C，21 档单独估计边界。'),
           ('几何和延迟','10139','64','复用同批标准点，核对直径、长笔和延迟。'),
           ('重笔 80%','19621','256','C 八档，另重复 185 g 检查数值分叉。'),
           ('判据诊断','17371','64','同一仿真按不同地面条件重算。'),
           ('动力学读出','18119','16','全程记录十种条件，按动作交叉验证。')],'wrap trim',widths=[21,19,11,49])
        +label('如何读置信区间')
        +para('主对比是同世界成功指示量相减，再对世界取平均。每个种子和动作内成组抽取完整世界 10,000 次，保留各条件配对。报告百分位区间。单组完成率另报 Wilson 区间，按独立世界近似。世界内的帧不重复当样本。')
        +para('质量的四项预设检查各用 98.75% 区间，配对项抽样 50,000 次。加密点另做多重校正。其余如无另注为逐点 95% 区间。若每对成败差都相同，区间会退化成单点，不代表总体没有不确定性。')
        +note('<b>推断对象固定</b>　十段公开动作全部属于发布训练配方。所有区间均以这些动作为条件。设备、种子和执行顺序在确认批次中一起变化，不能各自解释差异。'))


@chapter(25,'长度与场地','掉笔标志能提前于实际触桌','几何　·　floor_reference.csv、floor_certificate.csv、floor_efc.csv、mount_start.csv','floor_efc mount_start')
def geometry_page():
    t=T('floor_efc')
    t=t[t.arm=='C']
    a=row(t,length_mm=410)
    c=row(t,length_mm=550)
    assert a.positive_no_response==407 and c.positive_no_response==208
    m=T('mount_start')
    m=m[(m.control=='lift')&(m.arm=='C')]
    items=[]
    for z in m.sort_values(['x','seed']).itertuples():
        if z.x in (230,410,550):
            items.append((f'{z.x:.0f} mm',z.seed,f'{z.original}/{z.n}',f'{z.altered}/{z.n}',points(z.diff),ci(vars2(z))))
    return (lead('默认掌心高度约 94.6 mm。模拟器为笔和地面之间的候选接触预留了 10 mm 缓冲，实际响应阈值为 0 mm。官方传感器只读约束类型，连续检测三步即可触发掉笔标志。')
       +panel(figimage('views0.png'),'动作 005，第 0 行。中图的 410 mm 笔在 5.20 s 触发判据，末帧按圆柱几何估计仍有约 0.5 mm 净空。虚线表示平面。右图手与笔同步抬高，目标和观察坐标系随手移动。')
       +label('直接读出每个 5 ms 子步的接触记录')
       +table('长度|官方完成|地面判据|全程正间隙且无响应|此前一直有手笔接触',[
           (f'{z.length_mm} mm',f'{z.success}/{z.n}',z.three,f'{z.positive_no_response}/{z.three}  ({pct(z.positive_no_response/z.three)})',f'{z.hand_contacts_all}/{z.three}') for z in (a,c)],'number')
       +sub('种子 10139，均为 C。“无响应”指分配到笔地接触的约束行绝对系数不超过 10⁻⁶，不能据此估计实际合力。正间隙按求解器检测到的接触对计算。手笔接触检查终止前 10 个控制步，记录几何连杆。')
       +label('只抬高安装座 250 mm，沿用原评分')
       +table('长度|批次|原高度|抬高后|增益（点）|配对 95% 区间',items,'compact')
       +para('410 mm 参考路径在五个动作上穿过地面，最深约 32.5 mm。恢复净空能大幅提高完成率。这个操作同时消除了检测缓冲和真实碰撞的影响，单靠抬高对照无法把两者分开。','indent')
       +cite('依据　'+evidence('地面标志','官方触发逻辑')+'　·　'+evidence('地面阈值','高度与持续判据')+'　·　MJWarp 3.15.0 的 '+tt('collision_core.py')+' 第 255–266 行。'))

def vars2(z):return z._asdict() if hasattr(z,'_asdict') else z

@chapter(35,'冻结表征','能分出轻重，不等于能估准克数','表征　·　mass_readout.csv、mass_readout_contrasts.csv、mass_time_clips.csv、representation.md','mass_readout mass_time')
def repr_mass():
    z=T('mass_readout')
    q=z[(z.tick==48)&(z.source==10131)&(z.rho==.01)&~z.permuted]
    labels=[('ref','参考 91'),('joint','关节 44'),('vision','笔观测 6'),('prev','前次动作 22'),
            ('obs','输入 163'),('h1','第一层 512'),('h2','第二层 256'),('h3','末层 128'),('action','本次动作 22'),('history','四帧短历史')]
    ans=[]
    for k,l in labels:
        h=row(q,feature=k,split='held_clip')
        s=row(q,feature=k,split='seen_clip')
        ans.append((l,val(s.R2,2),val(h.R2,2),val(h.mae),pct(h.order),val(h.avg_5),val(h.avg_150)))
    h=row(q,feature='h3',split='held_clip')
    d=row(T('mass_readout_contrasts'),source=10131,split='held_clip',rho=.01,permuted=False,contrast='h3-obs',metric='MAE_ID')
    rev=row(z,tick=48,source=10139,split='held_clip',rho=.01,feature='h3',permuted=False)
    return (lead('在最后一帧保持、手还没有开始转笔时，从冻结网络读出质量。若关节和笔的响应已包含通用质量信息，诊断器换到另一种握法也应保持绝对校准。')
        +label('同动作换世界，以及连动作一起留出')
        +para('只用 20、35、55、75 g 拟合线性岭回归。10131 拟合，10139 测试。后一种划分把测试动作从拟合数据完全删除。该留出只约束诊断器，原策略训练配方包含全部动作。')
        +'<div class="indent"></div>'
        +table('表征|同段 R²|留段 R²|MAE（g）|轻重排序|5 g 预测|150 g 预测',ans,'compact',mark=(4,7))
        +sub('右侧五列均为留动作结果。R²、平均绝对误差与排序使用训练质量范围内的独立测试样本，排序比较同一世界的 75 g 与 20 g。最后两列为域外预测均值，单位 g。短历史为 36、40、44、48 四个时刻，覆盖 240 ms。')
        +label('哪些解释经不起检验')
        +para(f'末层在 {n(h.n_world)} 个测试世界上的绝对误差比原始输入高 {val(d.estimate,2)} g，配对区间 {ci(d,scale=1,n=2)}。反向交换两个种子后，末层留段 R² 仍为 {val(rev.R2,2)}。在 0.001、0.01、0.1 三种正则强度下均低于零。')
        +para('同一动作内的相对排序能消除姿态偏移。只看末层，动作 002 的排序正确率仅 15.6%，动作 004 却为 96.9%。将首次关节变化减去参考变化和当前滤后残差，所得近似受力响应的留段 R² 为 0.012，接近常数。')
        +note('<b>负对照</b>　初始时刻尚无物理响应，输入和末层均只达到常数基线。成功的闭环控制可以利用偏差方向或接触状态。现有结果没有建立可跨动作校准的显式质量估计，也无法排除非线性信息。')
        +sub('正则系数固定为 0.01，只用拟合集做标准化。六个质量都存活才纳入，主方向保留 638/640 个世界。区间只含固定读出器和固定动作上的测试世界差异。'))

@chapter(36,'一步动力学','只看五个时刻，末层连静止基线也没超过','预测　·　forward_scores.csv、forward_deltas.csv、history_scores.csv、history_deltas.csv','forward_scores history_scores')
def repr_forward():
    z=T('forward_scores'); q=z[z.source==10131]
    def score(feature,subset,split='held_clip'):
        return val(row(q,feature=feature,subset=subset,split=split).rmse,3)
    tab=[]
    for k,desc in [('static','零位移'),('obs_action','观测与动作'),('hidden_action','末层与动作'),('both','观测、末层与动作'),
                   ('oracle_mass','观测与动作，加真质量'),('oracle_velocity','观测与动作，加真速度')]:
        tab.append((desc,score(k,'ID','seen_clip'),*[score(k,l) for l in ('ID','5g','150g')]))
    y=T('history_scores')
    extra=[]
    for k,desc in [('static','零位移'),('obs_action','当前输入'),('history','拼接 200 ms 历史'),('history_diff','历史差分'),('pen_speed','可见笔中心差分'),('inertial_oracle','真速度匀速外推')]:
        extra.append((desc,*[val(row(y,feature=k,subset=v).rmse,3) for v in ('ID','5g','150g')]))
    return (lead('把诊断目标换成笔中心在下一个 20 ms 内的真实位移。以三维向量误差范数的均方根衡量，单位 mm，越低越好。预测从动作执行前开始，控制量包含本步原始动作和滤波后残差。')
        +label('主检查　·　换物理世界与换动作')
        +table('诊断器输入或基线|同段 ID|留段 ID|留段 5 g|留段 150 g',tab,'number',mark=[0,2])
        +sub('只在运动期第 68、98、148、248、398 个控制时刻取样，计数自保持段第 0 步开始。按六个质量共同有效的时刻配对。主方向保留 2,840/3,200 个世界与时刻组合，对应 ID 的 11,360 个转移。')
        +para('与当前观测加动作相比，末层加动作在留段 ID 上降低了 0.389 mm² 均方误差。但它比零位移多出 0.486 mm²，按世界成簇的配对区间为 [0.468, 0.504]。只与弱模型比较，容易高估这项改善。','indent')
        +label('额外诊断　·　因果历史能否代替真速度')
        +table('输入或基线|留段 ID|留段 5 g|留段 150 g',extra,'compact')
        +sub('这张表只用带历史记录的 10131 样本。不同动作包含不同世界。拟合和测试动作分离。前 200 ms 的 11 帧输入均在动作之前可得，未加入图像时间戳、掉帧标签或模拟器真值。最后一行为特权对照。')
        +note('<b>先拒绝过强解释</b>　直接加入质量标签几乎没有改善这项线性任务。真速度明显有用，简单堆叠原始历史却没有接近它。两个结果均受采样时刻限制，需要用更完整的相位覆盖复核。'))


@chapter(1,'独立复核　/　冻结权重','宇树 Dex5s 转笔策略的泛化边界','已见动作上的仿真　·　Unitree 0f39c6a　·　发布检查点第 16,000 次迭代　·　全程冻结','confirm_curves delay_pair','first')
def main_result():
    u=row(T('delay_pair'),fixed_ms=600,contrast='C-B',seed=10139)
    d=row(T('delay_pair'),fixed_ms=600,contrast='C-B',seed=10021)
    f=T('delay_pair')
    lower=f[(f.seed==10139)&(f.contrast=='C-B')&(f.family_hi<0)]
    assert sorted(lower.fixed_ms.tolist())==[600,700,800,1000]
    assert u['diff']<0 and d['diff']<0
    return (lead('在十段已知动作上，固定补偿把标准笔的完成率从零提高到 65.7%，实时策略再提高到 98.0%。这种优势能延伸到部分未见质量，却会在视觉严重延迟时反转。')
        +triple([('a','0 / 1,280','A　35 g 仅参考轨迹'),('b','841 / 1,280','B　固定成功残差'),('c','1,254 / 1,280','C　实时策略')])
        +panel(fig.mass_profile(T('curves'),T('contrasts')),'每档每组共 1,280 次。上图为完成率及 Wilson 区间，下图为配对差及 95% 区间。色带为训练质量范围。')
        +label('如何区分固定补偿、在线反应和外推')
        +rows([('质量与精度','150 g 时 B 为 0，C 为 1,125/1,280。收紧到 25 mm、30°，C 只剩 69–70 次。350 g 按原规则也仅 58 次。'),
               ('受力纠偏','峰值为 12 倍笔重的冲击下，首步后再接管。611 个在险世界中 49 个仅在线完成，3 个仅回放完成。扣除无外力组间差后，净增 7.53 个百分点。'),
               ('过期观测',f'视觉固定延迟 600 ms，C−B 初筛为 {points(d["diff"],2)} 点，独立复核为 {points(u["diff"],2)} 点。'),
               ('改变顺序','中点后继续，C 完成 623/640 次。以同样速率折返为 0/640。短程折返仍可成功。')])
        +note('<b>能力判断</b>　支持固定补偿、实时纠偏及已知动作上的部分物理外推。换用成功指令均值，35 g 的在线优势仍为 21.41 点（第 47 页）。未检验新花式、任意笔形或实物成功率。'))

@chapter(7,'质量主实验','在训练范围内，固定回放已显著衰减','质量　·　confirm_curves.csv、confirm_pairs.csv、confirm_vs_base.csv、mass_family.csv','mass_family confirm_curves')
def mass_table():
    v=T('confirm_curves').query('factor=="mass" and arm=="C"').sort_values('x')
    lines=[];marks=[]
    for j,z in enumerate(v.itertuples()):
        r=mass(z.x,'B')
        pair=gap('mass',z.x)
        if z.x in (20,35,55,75):marks.append(j)
        lines.append((f'{z.x:g}',pct(r.rate),b(pct(z.rate),'c'),f'{z.success:,}',points(pair['diff']),
                 ci(pair),str(int(pair.better))+' / '+str(int(pair.worse))))
    assert len(lines)==18 and T('confirm_curves').query('arm=="A"').success.sum()==0
    tests=T('mass_family').set_index('test')
    h=tests.loc['gap150_gap35'];dr=tests.loc['drop5_drop150']
    fine=row(T('confirm_vs_base'),x=20,contrast='B(x)-B(base)')
    return (lead(f'只改质量和相应均质惯量。A 在 18 档均为零。B 虽由 35 g 录制，最高分却在 20 g，较 35 g 高 {val(fine["diff"]*100,2)} 点，配对逐点 95% 区间 {ci(fine,n=2)}。到 75 g 仅余 17.3%。')
        +label('每个质量点均有 1,280 对世界')
        +table('质量 g|B 完成率|C 完成率|C 完成数|C−B（点）|配对 95% 区间|仅 C / 仅 B',lines,'tight',mark=marks)
        +sub('浅色行为训练范围。由于 A 全部失败，B 的完成率在数值上也等于 B−A 的百分点增益。仅 C 和仅 B 的差除以 1,280，得到 C−B。')
        +label('在确认批次开始前指定的四个判别条件')
        +para('150 g 时，C 完成率的 98.75% 区间为 '+ci(tests.loc['C_150g'])+'%，下界高于 80%。350 g 时为 '+ci(tests.loc['C_350g'])+'%，上界低于 50%。')
        +para(f'相对 35 g，150 g 的 C−B 增加 {points(h.estimate,2)} 个百分点，区间 {ci(h,n=2)}。5 g 比 150 g 多触发掉笔标志 {points(dr.estimate,2)} 个百分点，区间 {ci(dr,n=2)}。两项均以整个配对世界为重采样单位。')
        +note('<b>小心解读大差值</b>　150 g 下 C 仍比标准笔低约 10 个百分点。闭环相对回放的优势扩大，主要因为回放更快失效。'))

@chapter(11,'动作异质性','相同平均分可能来自完全不同的失败','分层　·　confirm_clips.csv、mass_robust.csv、mass_by_omission.csv、mass_deltas_by_clip.csv','confirm_clips mass_robust')
def actions_page():
    z=T('confirm_clips')
    sel=[1,2.5,5,10,20,35,55,75,100,125,150,175,200,225,250,275,300,350]
    q=T('mass_robust')
    r=[]
    for m in (5,35,75,150,175,225,250,275,350):
        h=row(q,mass=m,metric='C')
        r.append((f'{m:g} g',pct(h.estimate),pct(h.clip_min),pct(h.clip_max),
                f'{int(h.low_clip):03d}',f'{val(100*h.leave_one_min)}–{val(100*h.leave_one_max)}%'))
    return (lead('把 5 g 与 150 g 放在一起看，平均完成率只差 0.78 个百分点。逐段拆开后，轻笔的主要困难出现在 011，重笔则先在 009 和 006 明显失分。')
       +panel(fig.heats(z,sel,'C'),'颜色越深，完成率越高。数字取整，未把 100% 解释为总体必然成功。每个格子合并两个独立批次的 64 + 64 次。表头绿色数字为训练范围内的质量。')
       +label('删去任意一段后，剩余九段的平均完成率')
       +table('质量|十段平均|最差一段|最好一段|最差段号之一|九段均值范围',r,'tight')
       +sub('最后一列是十种删段方式的最小值和最大值。只重新计算汇总量，无需重新运行策略。它衡量指定动作集对结论的影响，不代表未来动作的置信区间。')
       +note('5 g 下 165 次失败中，99 次来自 011。225 g 下，006 只完成 19/128 次，005 却完成 119/128 次。若只演示一个动作，结论可能偏向任一方向。'))

@chapter(20,'失效机制','轻笔更常脱离手指，重笔常在接触中越界','事件对齐　·　failure_events.csv、failure_paired_summary.csv、failure_aligned.csv、failure_by_omission.csv','failure_aligned failure_by_omission')
def failure_page():
    v=T('failure_paired_summary')
    z=T('failure_events')
    t=[]
    for m in (5,150,225,350):
        s=z[(z['clip']=='all')&(z.mass==m)].iloc[0]
        p=v[(v.label=='all')&(v.mass==m)].set_index('metric')
        t.append((str(m)+' g',str(int(s.failed)),str(int(s.pen_pos_limit)),str(int(s.pen_tilt_limit)),str(int(s.dropped)),
                  str(int(p.n.iloc[0])),pct(p.loc['gap','case']),pct(p.loc['ever_sat','case'])))
    return (lead('先统计所有失败，再把标准笔成功、换质量后失败的 C 回合，与该世界标准笔的相同时刻配对。向前看 200 ms，检查手指接触、角速度和执行器饱和。')
        +panel(fig.aligned(T('failure_aligned')),'同一列曲线使用同一批失败世界。横轴 0 为首个终止帧，图中只画换质量后失败的样本。零接触是该时刻检测不到手笔几何接触，不能用它直接估计接触力。')
        +label('终止标志与失败前十步')
        +table('质量|总失败|位置|方向|掉笔|可配对|曾零接触|曾饱和',t,'compact')
        +sub('前三种标志可能重叠。末两项的分母仅为可配对且有十个前序控制步的样本。曾饱和指任一步至少一个关节达到额定力矩的 98%。窗口不含失败帧。')
        +duo('轻笔的高速偏离','5 g 的失败样本在窗口内平均接触 1.74 个连杆，标准笔同期为 4.33。角速度模长为 11.86 对 1.94 rad/s。排除 011 后，仍有 44.6% 的失败曾零接触。','重笔的方向误差','150 g 在窗口内的平均倾角误差为 46.0°，同期标准笔为 7.0°，没有样本出现饱和。350 g 只有 13.5% 曾饱和，多数失败无法由持续达到力矩上限解释。')
        +note('<b>因果限度</b>　按失败时刻对齐会选出已经偏离的片段。连杆数量、角速度和饱和只能描述临近失败的状态。分离重力负载和惯量需要直接干预。'))

@chapter(37,'时间覆盖','保持样本量不变，改变取样时刻就能反转结论','等量比较　·　sampling_scores.csv、sampling_effects.csv、sampling_draws.csv、transfer.md','sampling_scores')
def coverage_page():
    d=T('sampling_scores')
    z=T('sampling_effects')
    hit=row(z,test='grid',feature='hidden_action',sampling='spread',vs='obs_action')
    rows1=[]
    for met,verbose in [('obs_action','观测加动作'),('hidden_action','末层加动作')]:
        for scheme,title in [('fixed','原五个时刻'),('spread','等量分散'),('dense','全部网格')]:
            r=row(d,test='five',feature=met,sampling=scheme)
            alt=row(d,test='grid',feature=met,sampling=scheme)
            rows1.append((verbose,title,n(r.eligible_train),val(r.rmse,3),val(alt.rmse,3),ci(alt,scale=1,n=3)))
    return (lead('前面的五个时刻可能只覆盖了少数握法和运动阶段。另取新种子 18119，每段 16 个世界，四种训练范围内的质量，记录完整首回合。只改变供读出器使用的时间样本，保持原控制策略冻结。')
        +panel(fig.sample_coverage(d),'测试集固定为整段每隔 10 帧抽取的有效状态。纵向比较只改拟合时刻。分散取样在每个世界、每种质量内与固定组匹配数量，独立抽取八次，再平均平方误差。未集成各次预测。')
        +label('换两套测试时刻，结果是否相同')
        +table('读出特征|拟合时刻|可用样本|原五时刻|整段网格|网格 95% 区间',rows1,'compact',mark=[1,4])
        +sub('误差均为三维位移 RMSE，单位 mm。可用样本指十段合计。每折拟合只取其中九段，另一段用于测试。网格从转动第 10 帧开始，原五时刻不与它重合。两列各固定一套测试样本，跨列比较受动作阶段影响。')
        +label('能排除哪种解释')
        +para('用原五时刻拟合时，两个读出器在相同网格上均输给静止预测。等量分散后都胜过静止预测，误差接近使用全部网格的结果。因此，差异很大一部分可以由时刻覆盖解释。')
        +para('等量分散时，末层加动作比观测加动作多出 '+val(hit.delta_mse,3)+' mm² 均方误差，条件区间 '+ci(hit,scale=1,n=3)+'。这里检测到的是给定岭回归下的可读出性。输入和末层维数、信息压缩及特征尺度也会影响它。')
        +note('<b>与表征学习的关系</b>　对比 Forward 训练前后，需要让训练、验证和评估轨迹的相位覆盖一致，并控制样本量。否则改变采样方式本身就可能造成表观提升。'))


TESTRANGES=[('ID','ID 质量'),('5g','5 g'),('150g','150 g'),('21mm','直径 21 mm'),('com50','质心 +50 mm'),('60ms','读出 60 ms'),('pulse12','12 倍力脉冲')]

@chapter(38,'多步动力学','预测多远，会改变观测与隐层的排序','时序　·　temporal_scores.csv、temporal_effects.csv、temporal_coverage.csv、transfer.md','temporal_scores')
def temporal_page():
    tab=T('temporal_scores')
    q=tab.query('scope=="common" and domain=="ID"')
    def sequence(g,k):
        f=q[(q.feature==g)&(q.metric==k)].sort_values('ms')
        assert len(f)==3
        return [val(v,3 if k=='mm' else 4) for v in f.rmse]
    main=[]
    for g,name in [('static','静止'),('reference_step','参考差分匀速'),('reference_future','已知未来参考 †'),
         ('obs_action','观测与控制'),('hidden_action','末层与控制'),('diff_obs','观测与控制的差分'),
         ('diff_hidden','末层与控制的差分'),('true_velocity','刚体匀速外推 †'),('oracle_velocity','观测、控制与速度 †')]:
        main.append([name,*sequence(g,'mm'),*sequence(g,'axis_chord')])
    delta=T('temporal_effects').query('scope=="common" and domain=="ID" and metric=="mm" and feature=="hidden_action" and vs=="obs_action"')
    desc=[]
    for _,u in delta.sort_values('ms').iterrows():
        desc.append([str(int(u.ms))+' ms',val(u.diff_mse,3),ci(u,scale=1,n=3),'末层更好' if u.hi<0 else ('观测更好' if u.lo>0 else '区间跨零')])
    return (lead('固定同一套读出方法，把预测时距从 20 ms 拉长至 100 ms、200 ms。末层在 100 ms 对中心位移的优势到 200 ms 反转。短时速度真值很有用，直接外推的效果随时距增加迅速变差。')
        +label('留出一个完整动作，轮换十次')
        +para('只用其余九段的 20、35、55、75 g 样本拟合。每隔十帧取一个锚点。十种条件在整个预测窗口都有效时才进入主评分。20 ms 时每个条件保留 6,993/10,640 个锚点，200 ms 时为 6,842 个。')
        +label('训练质量内的留出动作　·　均方根误差，越小越好')
        +table('输入或规则|中心 20|100|200|笔轴 20|100|200',main,'tight',mark=[5])
        +sub('列头的时距以 ms 计。中心误差以 mm 计。笔轴误差为方向向量改变量的欧氏误差，预测值没有再归一化，不能直接换算角度。† 表示用未来参考或真实速度。刚体外推对笔轴用真实角速度旋转。')
        +label('当前末层减当前观测　·　中心均方误差差值')
        +table('时距|差值 mm²|配对 95% 区间|较小的误差',desc,'compact')
        +para('控制输入含原始动作和滤后残差。差分模型使用当前值减去 1、2、5、10 帧前的值。两套差分模型中，原观测在三个时距的中心和笔轴预测都更准。')
        +note('此处留出的是读出器的训练动作。策略已经见过这些动作。多步标签是冻结策略按原方式继续执行的结果，不能据此预测任意控制序列。'))

@chapter(39,'配对动力学','扣除同一动作后，隐层还解释了多少运动','配对位移　·　paired_motion_scores.csv、paired_motion_effects.csv、paired_motion.md','paired_motion_scores')
def paired_page():
    d=T('paired_motion_scores').query('metric=="mm" and scope=="common"')
    def get(g,domain,ms=20): return row(d,feature=g,domain=domain,ms=ms)
    rows1=[];data1=[]
    for key,name in TESTRANGES:
        rec=get('both_lags',key)
        rows1.append((name,rec.skill*100,rec.lo*100,rec.hi*100,LINK if key!='pulse12' else RED))
        data1.append([name,val(get('static',key).rmse,3),*[pct(get(g,key).skill) for g in
           ['diff_obs','diff_hidden','both_lags','oracle_velocity']]])
    return (lead('在同一世界、同一时刻，分别预测两种条件下未来的笔心位移，再把两个预测相减。纯参考预测自动抵消为零。这样可以单独考察能否预测偏离标准笔的那部分运动。')
        +panel(fig.effect_plot(rows1,'两套时间差分合用　·　20 ms 中心误差下降',(-6,46),[0,10,20,30,40],'pair_motion',first=120,unit='相对零差基线 %',row_h=28),
               '分数 = 1 − 预测差的均方误差 / 零差基线的均方误差。正值优于忽略物理改变。按完整世界抽样，保留该世界的多个时刻。')
        +label('相对同一 35 g 世界的额外运动')
        +table('变化条件|基线 mm|观测差分|末层差分|合用差分|观测加真速度',data1,'tight',mark=[2,6])
        +sub('第一列误差为零差基线的均方根。其后是相对改善。ID 合并 20、55、75 g 各自相对 35 g 的结果。真速度读出用当前观测、控制和仿真速度。')
        +para('150 g 的两种差分合用可以解释约 38% 的短期差异，改用仅要求该对存活的窗口仍为 38.6%。相同方法在强脉冲条件下的区间跨零。脉冲发生前，观测里没有随机冲击的预告。')
        +note('不能把一步增益外推到更长时距。150 g 在 100、200 ms 下的合用差分得分分别为 '+pct(get('both_lags','150g',100).skill)+'、'+pct(get('both_lags','150g',200).skill)+'。合并特征改善线性可读性，也会改变岭回归的有效惩罚。'))



@chapter(6,'既有试验复用','同样叫回放，录制条件决定它能说明什么','历史对照　·　prior/main_full.csv、prior/gate_full.csv、prior/residual_energy.csv、bridge_repeat.csv','confirm_curves')
def earlier_page():
    data=[]
    y=old('main_full')
    for j,tag in [(0,'旧　随机背景 d0'),(1,'旧　联合扰动 d1'),(2,'新　固定标准笔')]:
        if j<2:
            s=[row(y,d=j,group=g).rate for g in 'ABC']
            q=row(old('main_pairs'),d=j,contrast='C-B')
            count=q.n_pairs;est=q.net
        else:
            s=[mass(35,g).rate for g in 'ABC']
            q=gap('mass',35)
            count=q.n;est=q['diff']
        data.append((tag,n(count),*map(pct,s),points(est),ci(q)))
    a=old('residual_energy').groupby('d').mean(numeric_only=True).loc[0]
    res=T('bridge_repeat')
    return (lead('上一轮能回答联合随机背景下的平均表现。本轮先固定标准笔，换一套不接触测试世界的录制，再逐一改变物理量。旧成绩仍然有效，两轮差异混合了录制来源和环境变化。')
        +label('已有成绩与本次独立质量确认')
        +table('条件|每组次数|A|B|C|C−B 点|配对 95% 区间',data,'compact',mark=[2])
        +rows([('d0','笔重、长度、直径、质心、摩擦和手参数均随机。旧 B 每段采用一条在随机世界成功的录制。'),
               ('d1','在 d0 上加入笔与指尖外力、关节短时冻结、启动时的轴向偏移和绕轴扭转。不能把 d0 与 d1 的差单独归因于外力。'),
               ('新标准笔','笔的几何、质量、质心及所选接触系数固定，仍然保留指垫、关节属性和相机误差。录制和测试均来自这个设定。')])
        +label('先在新设备重放旧试验，再扩展')
        +para('取上一轮 8123、47.5 g 的 1,280 个世界。比对磁盘上的直径、长度、质心、质量和滑动系数，再用同一套旧录制重跑 B 与 C。')
        +table('控制|原完成数|新设备完成数|逐世界成败翻转|完成率变化（点）',
               [(u.arm,int(u.previous),int(u.repeat),int(u.discordant),points((u.repeat-u.previous)/u.n,2)) for u in res.itertuples()],'compact')
        +sub('总体变化小，但单个世界有分叉。重复运行单列，不并入正式曲线。旧试验的扰动干预也直接复用，在外力章节与本轮比较。')
        +label('为什么不能用动作能量分解成功率')
        +para('d0 的成功 C 中，按动作和帧取均值可解释滤后残差均方的 '+pct(a.mean_share)+'，其中超过各关节常量偏置的时序成分约占总均方的 '+pct(a.phase_share)+'。这是按十段动作等权的能量分解。')
        +para('旧研究还在 1,280 个随机世界做了分段切换。保持期回放、开始转动才用实时策略，成功 1,179 次。只在保持期使用实时策略、转动时回放，成功 382 次。仅在起始时稳住笔，不能解释在线策略的表现。')
        +note('很小的指令差可能决定一次换指成败。即使均值解释了绝大部分能量，旧 B 也只完成了 29.0%。能力判断应以实际重放、配对干预和失败前状态共同支持。'))

@chapter(8,'质量边界','把阈值限定在实际测到的档位之间','加密　·　fine.csv、fine_limits.csv、fine_clips.csv、refinement.md','fine fine_limits')
def fine_page():
    z=T('fine');limits=T('fine_limits')
    def interval(a):
        if not np.isfinite(a.last_above+a.first_below):
            return '未夹定'
        return '–'.join(f'{v:g}' for v in sorted([a.last_above,a.first_below]))
    info=[]
    for side,name in [('low','轻端'),('high','重端')]:
        for lvl in ([.5,.8] if side=='low' else [.8,.5]):
            w=[row(limits,side=side,threshold=lvl,method=m) for m in ('point','pointwise95','simultaneous95')]
            lo=w[0].last_above;hi=w[0].first_below
            br=' / '.join(pct(row(z,mass=v).rate) if np.isfinite(v) else '—' for v in [lo,hi])
            info.append([name+' '+pct(lvl,0),interval(w[0]),br,interval(w[1]),interval(w[2])])
    g=row(z,mass=35)
    assert len(z)==21 and (z.n==1600).all()
    return (lead('按两批确认结果挑选接近 80% 和 50% 的位置，再用不同种子 16281 对 C 单独加密。每档 1,600 个世界。这样可以区分经验跨越与置信区间确实分居两侧的档位。')
        +panel(fig.m_robust(z),'纵轴各不相同，短线为 21 档同时校正的 Wilson 区间，横虚线为目标完成率。各档在批内逐世界配对。')
        +label('两侧质量上下界　·　单位 g')
        +table('目标|点估计区间|达标 / 未达标|逐点 95%|同时校正 95%',info,'compact')
        +sub('从标准笔分别向轻端和重端移动。区间按克数从小到大排列，完成率则以达标端在前。若一侧缺少明确越界的点，记为未夹定。')
        +para(f'独立加密批次的 35 g 为 {g.success:,.0f}/1,600，完成率 {pct(g.rate)}。本批 187.5 g 的区间覆盖 80%，下一档远在 250 g。下一页用新世界缩小这个空档。','indent')
        +label('阈值的三个限制')
        +rows([('插值','只报告档位之间的夹定范围。没有拟合单调曲线，也不能排除两个档位间出现局部反弹。'),
               ('组成','即使是同一批实验，十段动作的难度也差异很大。只针对这十段的等权平均讨论阈值。'),
               ('物理','0.75 g 一类极端点用于压力测试。材料密度、碰撞模型和数值求解在这些点的实物有效性未经验证。')]))



@chapter(12,'参考依赖','把参考时钟的两条通路分开','参考　·　reference.csv、reference_clips.csv、extensions.md、protocol.py','reference')
def ref_page():
    z=T('reference')
    v=Canvas(257,'只错开一路参考，评价目标保持原时钟')
    fig.headline(v,'完成率　·　横轴为时钟偏移（ms）',[('F 输入偏移',LINK),('D 目标偏移',B)])
    scale=Panel(v,(43,44,618,175),[-500,-300,-200,-100,0,100,200],band=(0,0))
    for key,col in [('F',LINK),('D',B)]:
        x=z[z.path.isin([key,'C'])&(~z.hold)].sort_values('ms')
        scale.series(zip(x.ms,x.rate),col,zip(x.wilson_lo,x.wilson_hi),r=3)
    def r(g,d):
        k=g+('hold' if d is None else str(d)) if d else ('C' if d==0 else g+'hold')
        return row(z,arm=k)
    fmt=lambda q: f'{q.success}/320  ·  {pct(q.rate)}'
    data=[]
    for d in (-25,-10,-5,-3,-1,0,1,5,10,None):
        ref=r('F',d);srv=r('D',d)
        data.append(['首帧静止' if d is None else (f'{d*20:+d}' if d else '0'),fmt(ref),pct(ref.survival),fmt(srv),pct(srv.survival)])
    return (lead('部署系统既把参考送入策略，也把参考关节角直接加到残差上。每次只改变其中一路，其他信号照常在线更新，最后仍按原始笔轨迹打分。')
        +panel(v.finish('reference'),'F 只错开网络的 91 维参考。D 只错开伺服基准的 22 维参考角。左右为滞后与提前，零点复用同一组 C。两端使用边界帧，虚线标明零偏移。')
        +table('偏移 ms|F　完成|F　平均进度|D　完成|D　平均进度',data,'tight',mark=[5])
        +para('实验覆盖标准笔的 320 个初筛世界。保持段始终一致。首帧静止对照把指定通道固定在初始参考，另一通道仍在前进。两路的首帧静止完成率分别为 '+ar(r('F',None))+' 和 '+ar(r('D',None))+'。','indent')
        +note('只偏移一路会制造通道冲突。这能检验对同步参考的依赖，不能单凭下降幅度断言网络只会记忆时间索引。下一页让两路参考与任务目标一起变速。'))

@chapter(13,'变速迁移','沿原路径换节奏，给回放也对齐相位','变速　·　retime_rates.csv、retime_pairs.csv、retime_clips.csv、retime_support.py','retime_rates')
def warp_page():
    z=T('retime_rates')
    diff=T('retime_pairs')
    v=Canvas(246,'保持同一条空间路径，改变局部播放速度')
    fig.headline(v,'完成率　·　时钟参数 a',[('A 零残差',A),('B 原时钟',B),('T 同相位',VIOLET),('C 实时',C)])
    x=Panel(v,(43,45,612,165),[-.75,-.4,-.15,0,.15,.4,.75],band=(0,0))
    x.frame(z,'ABTC',xx='warp')
    data=[]
    for a in sorted(z.warp.unique()):
        u=row(diff,warp=a,contrast='C-T')
        data.append([fig.num(a),*(ar(row(z,warp=a,arm=g)) for g in 'ABTC'),points(u['diff']),ci(u)])
    return (lead('把相同的关节路径、笔路径与评分目标一起重新取样。总时长、起止和最初握持不变。T 还把预录的原始动作按新相位插值，再经原滤波器。')
        +panel(v.finish('retime'),'当 a 为正，前半段更快、后半段更慢。负号相反。曲线连接实测点。T 在零点与 B 相同。每档 320 个配对世界，未使用新花式。')
        +table('参数 a|A|B|T|C|C−T 点|配对 95% 区间',data,'compact',mark=[3])
        +label('让固定指令获得与实时策略相同的相位信息')
        +para('对中间区间的归一化时间 u，取样位置为 u + a (1 − cos 2πu) / (2π)。局部速度倍率为 1 + a sin 2πu。最大变化时倍率为 0.25 至 1.75。首末各两帧不变，重新计算手指正运动学、参考速度、笔姿编码和参考接触。')
        +para('最大变速下，先慢后快的 C 和 T 完成率为 '+ar(row(z,warp=-.75,arm='C'))+'、'+ar(row(z,warp=-.75,arm='T'))+'。先快后慢则为 '+ar(row(z,warp=.75,arm='C'))+'、'+ar(row(z,warp=.75,arm='T'))+'。')
        +note('即便 T 拿到准确相位，新的加速度和接触时序也可能要求不同的补偿。C−T 比 C−B 更直接检验策略能否适应已知路径上的节奏变化。'))

@chapter(18,'实时闭环','同一世界的专属回放仍替代不了在线调整','感知干预　·　yoked_rates.csv、yoked_effects.csv、yoked_clips.csv、substitution.csv','yoked_rates')
def yoked_page():
    z=T('yoked_rates')
    q=T('yoked_effects')
    r=[]
    for m in [5,35,75,150,225]:
        r.append([f'{m} g',*(pct(row(z,mass=m,population='all',arm=g).rate) for g in 'BSCXYZ')])
    stats=[]
    for g,name,col in [('S','整段指令',A),('X','手部状态',B),('Y','笔视觉',VIOLET),('Z','前次动作',LINK)]:
        w=row(q,contrast='C-'+g,population='clean_success',mass=150)
        stats.append((name,w.net*100,w.net_lo*100,w.net_hi*100,col))
    x=row(q,contrast='C-S',population='clean_success',mass=35)
    return (lead('按 10131 的每个世界单独录下完整 35 g 策略轨迹，包括相机和手部观测。换成另一质量时，S 使用自己世界的全套指令。这样消除了“只因 B 借用了别人指令”的解释。')
       +label('全样本完成率　·　每格 640 次')
       +table('质量|B 统一录制|S 自己录制|C 在线|X 换手|Y 换笔|Z 换前次',r,'compact',mark=[3])
       +sub('X、Y、Z 都继续运行策略。只把指定的输入切片换成当前世界 35 g 的同帧记录。Z 替换网络收到的上一帧原始动作，保留控制器实际滤波状态。')
       +label('换至 150 g，扣除原有的替换损失')
       +panel(fig.effect_plot(stats,'额外损失 = (C − 替换)₁₅₀ − (C − 替换)₃₅',(-5,100),[0,20,40,60,80,100],'channel_replace',first=111,row_h=34),'只取 35 g 的 C 先成功的 '+n(x.n)+' 个世界。图示为实测成功率差之差，按整个世界配对，正数代表该通道被换回后更难适应重笔。')
       +para('150 g 的 C 完成 564 次。把手部角度与速度换回去只完成 19 次，把笔视觉换回去仍完成 254 次，替换上一步动作时完成 414 次。同一动作在不同质量下确实需要不同指令。')
       +label('通道替换能证伪的假设')
       +para('若参考进度和固定录制已经够用，S 应保持接近 C 的表现。它在 35 g 仍能完成 619 次，150 g 却一次也没有完成。完全依靠固定补偿的解释与这些结果不符。')
       +note('替换产生了现实中可能不一致的组合。X、Y、Z 的损失有交互，不能相加，也不能把闭环优势全归为直接看见笔。'))



@chapter(22,'物理与起始状态','摩擦过低或过高，都可能导致失败','初筛　·　pilot_curves.csv、pilot_pairs.csv、start_geometry.csv、geometry/library.csv、extensions.md','pilot_curves')
def physical_page():
    small=[('com','轴向质心偏移（mm）',[-90,-50,0,50,90],(-35,35)),
           ('mu','硅胶滑动摩擦系数',[.05,.3,.7,1.35,2],(.3,.7)),
           ('slide','起始笔沿自身轴移动（mm）',[-52,-35,-20,0,20,35,52],(-35,35)),
           ('thumb','拇指起始滚转角变化（°）',[-30,-18,-10,0,10,18],(-11.725,4.587))]
    q=T('pilot_curves')
    stats=[]
    for factor,x,txt in [('com',-90,'质心 −90 mm'),('com',90,'质心 +90 mm'),('mu',.05,'摩擦 0.05'),
                        ('mu',2.,'摩擦 2.0'),('slide',-52,'偏移 −52 mm'),('slide',52,'偏移 +52 mm')]:
        u=row(q,factor=factor,x=x,arm='C')
        m=row(q,factor=factor,x=x,arm='B')
        stats.append([txt,int(m.success),int(u.success),int(u.hold_fail),int(u.position),int(u.tilt),int(u['drop'])])
    return (lead('固定 35 g，其余坐标保持标称值。每点 320 个世界。单独改变轴向质心、滑动摩擦、握笔深度或拇指角。各曲线共用同一个标称结果。')
       +panel(fig.four(q,small,'physical',height=355),'色带依次为公开训练范围、硅胶系数取值范围、轴向合成起点外边界及 27 个实测起点的拇指相对角跨度。后两者都是描述性参照。')
       +label('极端条件的完成数以及 C 的终止标志')
       +table('条件|B 成功|C 成功|保持期失败|位置越界|角度越界|掉笔标志',stats,'tight')
       +sub('终止标志允许重叠。平移沿笔的有向局部轴，正负号的空间含义随动作首帧而变。拇指干预只作用于重置角，后续目标与对照相同。')
       +para('高摩擦可能妨碍换指。系数从 0.7 增加到 2.0 时，C 从 318 次降至 24 次，角度越界达 218 次。低摩擦 0.05 时则有 266 次位置越界。标志能区分两端的表现，不能证明接触力的精确因果链。')
       +note('±52 mm 距离 55 mm 的位置终止阈值只剩 3 mm。两个方向首步均未失败，前 100 ms 正向失败 32 次、负向 0 次。缩到 ±45 mm 后，两方向仍相差 61 次完成。'))

@chapter(24,'笔的尺寸','直径过粗时，排除初始穿透仍有损失','尺寸　·　verification_curves.csv、mount_start.csv、mount_start_net.csv、start_projection_gaps.csv','mount_start verification_curves')
def size_page():
    v=Canvas(230,'固定质量的直径和长度初筛')
    fig.headline(v,'尺寸扫描　·　完成率')
    for j,(k,txt,ticks,shade) in enumerate([('diameter','直径（mm）',[10,14.5,18.5,24,28,32],(14.5,18.5)),
                                      ('length','长度（mm）',[90,195,255,320,410,550],(195,255))]):
        x=347*j
        v.text(x+3,43,txt,INK,13,True)
        g=Panel(v,(x+42,65,274,133),ticks,yticks=(0,.5,1),band=shade,guide=(.5,))
        g.frame(T('pilot_curves').query('factor==@k'))
    q=T('verification_curves')
    sizes=q.query('factor=="diameter" and arm=="C"').sort_values('x')
    s=[[f'{u.x:g}' for u in sizes.itertuples()],[f'{u.success}' for u in sizes.itertuples()],[pct(u.rate) for u in sizes.itertuples()]]
    a=T('mount_start')
    sel=a.query('control=="clear" and arm=="C"').sort_values(['x','seed'])
    data=[[f'{r.x:g} mm',r.seed,int(r.n),pct(r.right_rate),pct(r.left_rate),points(r.diff),ci(vars2(r))] for r in sel.itertuples()]
    tail=''
    if len(sel)==6:
        y=row(sel,x=24,seed=10139)
        result='区间上界低于事先设定的 10 点工程改善。' if y.hi<.10 else '区间仍容许至少 10 点改善。'
        tail='24 mm 复核的变化为 '+points(y['diff'])+' 个百分点。'+result
    return (lead('直径和长度都在训练区间外出现下降。变尺寸时同步重算均质圆柱惯量。几何改变还会影响抓握起点、接触和桌面净空，需要分别核查。')
       +panel(v.finish('dimensions'),'单因素初筛，各档 320 次。浅色是训练区间。独立复核在临界直径增加档位。')
       +label('独立直径复核　·　C 每档 640 次')
       +table(['直径 mm',*s[0]],[['成功数',*s[1]],['完成率',*s[2]]],'tight')
       +label('静态调整初始手形后，用相同策略和伺服目标运行')
       +para('原起点在 24 mm 的全部样本都比 16 mm 多出至少 2 mm 的手笔相交。仅按几何离线求取一套初始关节角，所有测试世界按动作共用。三个直径、十段动作、五档指垫的 150 种组合都留有正间隙。')
       +table('直径|种子|配对数|原起点|正间隙起点|变化（点）|配对 95% 区间',data,'tight')
       +sub('替换握姿会同时改变启动瞬态。16 mm 标称点也受损，因而该干预并未保持抓握难度完全一致。任何起点都没有按测试成绩挑选。')
       +note(tail+'该结果只检验这一套几何起点能否挽救粗笔，无法排除其他手形或接触模型的影响。'))



@chapter(27,'视觉延迟','实时计算也可能落后于固定回放','延迟　·　delay_pair.csv、delay_age.csv、delay_vs_first.csv、delayed_packets.csv、delay_diagnostics.csv','delay_pair')
def delay_page():
    z=T('delay_pair').query('contrast=="C-B"')
    pilot=z[z.seed==10021]
    verified=z[z.seed==10139].sort_values('fixed_ms')
    q=T('verification_curves').query('factor=="delay"').copy()
    q.x*=20
    v=Canvas(244,'固定相机延迟改变时的完成率和回放交叉')
    fig.headline(v,'独立复核　·　固定延迟（ms）')
    p=Panel(v,(43,45,615,164),[20,100,200,300,400,500,600,700,800,900,1000],band=(20,20),guide=(.5,))
    p.frame(q)
    data=[]
    for _,r in verified.iterrows():
        t=r.fixed_ms
        age=row(T('delay_age'),seed=10139,fixed_ms=t)
        data.append([int(t),val(age.mean_ms),pct(r.right_rate),pct(r.left_rate),points(r['diff']),
                   ci(r,'family_lo','family_hi') if t!=20 else '基准',f'{int(r.better)} / {int(r.worse)}'])
    raw=row(pilot,fixed_ms=600)
    change=T('delay_vs_first').query('seed==10139 and arm=="B" and ms!=20')
    negative=verified[verified.family_hi<0]
    by_motion=T('verification_clip_pairs').query('factor=="delay" and contrast=="C-B" and x==50')
    assert len(by_motion)==10 and (by_motion['diff']<0).all()
    focus,rest=[row(T('proxy_effects'),mass=35,contrast='C30-B30',subset=j) for j in ('004_005','others')]
    net='同时校正后低于零的档位为 '+'、'.join(str(int(x)) for x in negative.fixed_ms)+' ms。' if len(negative) else '同时校正后没有档位低于零。'
    return (lead('只改变相机的固定取帧偏移。初筛在 600 ms，C 为 179/320，B 为 215/320，差 '+points(raw['diff'],2)+' 点，配对 95% 区间 '+ci(raw,n=2)+'。独立批次保留原比较，并扩展相邻和更长延迟。')
        +panel(v.finish('lag'),'以 20 ms 为固定基准，保留原丢帧、自相关与噪声。误差线为逐点 Wilson 区间。A、B 不读笔视觉，实际接触求解仍有微小差异。')
        +table('固定 ms|平均帧龄|B|C|C−B 点|同时校正区间|仅 C / 仅 B',data,'tight',mark=[j for j,u in enumerate(verified.itertuples()) if u.family_hi<0])
        +sub('每格 640 次。平均帧龄按完整时钟从第 50 tick 起算，单位 ms，不按成绩筛选。表内对十二个非基准延迟做家族校正。')
        +para('600 ms 时的反转集中在部分动作。004、005 共 128 对，C−B 为 '+points(focus['diff'],2)+' 点 '+ci(focus,n=2)+'。其余八段 512 对仍为 '+points(rest['diff'],2)+' 点 '+ci(rest,n=2)+'。到 1,000 ms，十段实测差值全部为负。分段区间为逐点 95%。','indent')
        +note(net+'B 相对 20 ms 的最大绝对变化为 '+val(abs(change["diff"]).max()*100)+' 点。结论限于固定延迟，不能套用到偶发丢帧。'))

@chapter(29,'外力扰动','总优势中有多少来自受力之后','脉冲　·　pilot_pulse.csv、pilot_pulse_contrasts.csv、prior/pulse_eligible.csv、prior/stress_eligible.csv','pilot_pulse_contrasts')
def pulse_page():
    q=T('pilot_curves').query('factor=="pulse"')
    z=T('pilot_pulse_contrasts')
    v=Canvas(216,'每个世界仅一次的衰减脉冲')
    fig.headline(v,'整段完成率　·　峰值为笔自重的倍数')
    p=Panel(v,(44,43,613,138),[0,1.5,3,6,12,20,30],band=(1,2))
    p.frame(q)
    info=[]
    for k in sorted(z.level.unique()):
        a=row(z,level=k,cohort='all')
        mix=row(z,level=k,cohort='BC')
        info.append([f'{k:g}',pct(a.right_rate),pct(a.left_rate),points(a['diff']),points(mix['diff']),
                points(mix.net),ci(mix,'net_lo','net_hi')])
    return (lead('按整段计，12 倍力下 C 比 B 多完成约 33 点。然而未施力时两者已经相差约 34 点。把整段差直接叫作受冲击后的纠偏收益，会产生误导。')
      +panel(v.finish('impulse'),'初筛各 320 个世界。在转动的四分之一、二分之一或四分之三处随机选一个，方向各向均匀。连续 15 个控制步，力按 0.02 的 i/15 次方衰减。色带只指训练峰值范围。')
      +label('同时保留整段结果与脉冲前尚能比较的世界')
      +table('倍数|全组 B|全组 C|全组差|在险差|扣基准后|配对 95% 区间',info,'compact',mark=[5])
      +sub('差值为 C−B，单位为百分点。在险集含 248 个在所有力度、包括零外力条件中两组都存活到冲击前的世界。扣基准后再减去该集合的无外力组间差。施力第一步失败仍算失败。')
      +label('为什么还要做自身回放对照')
      +para('B 在受力前可能已经偏离原记录，C 与 B 的完成率也有不同的提升空间。即使扣除无外力组间差，两组起点仍有差异。因此单凭这张表不足以断言反馈对恢复无用。')
      +note('更直接的检验是让每个世界先执行同一套无外力录制指令，等第一步冲击结束才决定继续回放或切换到在线策略。下一页沿用前期相同设计。'))

@chapter(26,'评分敏感性','同一条模拟轨迹，只替换地面判据','判据　·　shadow_scoring.csv、shadow_worlds.csv、shadow_clips.csv、shadow.py','shadow_scoring')
def shadow_page():
    q=T('shadow_scoring')
    keys=['official','distance','reaction','height_only','no_touch']
    names=['官方','零间隙','约束响应','只看高度','全程无触地']
    labels=list(zip(names,[A,VIOLET,B,C,LINK]))
    v=Canvas(236,'八档笔长的同轨迹替代判据')
    v.legend(60,14,labels,123)
    p=Panel(v,(44,42,615,156),[230,320,350,375,390,410,450,550],yticks=[0,.25,.5,.75,1],guide=(.5,))
    rows1=[]
    for g,(_,color) in zip(keys,labels):
        z=q[q.rule==g].sort_values('length_mm')
        p.series(zip(z.length_mm,z.rate),color,r=2.7,weight=1.85)
    for x in sorted(q.length_mm.unique()):
        z=[row(q,length_mm=x,rule=g) for g in keys]
        rows1.append([x,*(int(r.success) for r in z),int(z[-1].recovered_no_touch)])
    rc=row(q,length_mm=410,rule='no_touch')
    assert row(q,length_mm=550,rule='no_touch').recovered_no_touch==0
    return (lead('保持控制和物理运动完全不变。记录整个动作的子步接触与所有终止信号，再离线计算每条规则首次结束的位置。逐世界重建官方判据，停步和成败全部与原记录一致。')
        +panel(v.finish('shadow'),'横轴为笔长（mm），纵轴为完成率，若干曲线重合。独立种子 17371，C 每档 640 次。替代规则仅用于诊断，主结果始终采用官方评分。')
        +table('长度 mm|官方|零间隙|约束响应|只看高度|全程无触地|其中新增',rows1,'tight')
        +sub('表内为成功数。新增指官方未完成但在整个动作中从未检测到非正笔地距离、且通过其他判据的世界。间距按 200 Hz 采样，不能排除子步之间的短暂接触。')
        +label('四种替代规则的含义')
        +para('官方以进入 10 mm 检测带为地面标志。“零间隙”和“约束响应”改为距离非正或约束量超过 10⁻⁶，仍要求连续三个控制步。“只看高度”移除连续地面判据，“全程无触地”在此基础上排除任何一次非正间隙。各规则都保留低于掌心 70 mm 的终止和其余限制。')
        +note(f'410 mm 条件下，官方完成 {int(rc.official)}/640 次。另有 {int(rc.recovered_no_touch)} 次可满足整段无触地要求，其中 {int(rc.recovered_gt1_no_response)} 次最小间隙仍大于 1 mm，且未检出约束响应。550 mm 时无一例能这样恢复。'))



@chapter(21,'分离重力与惯量','重笔的主要限制是向下载荷','力学对照　·　mass_load.csv、mass_load_effects.csv、mass_load_clips.csv、mass_split.md','mass_load')
def load_page():
    d=T('mass_load').query('arm=="C" and seed==10131')
    cases=[(5,35,5),(35,5,35),(35,225,35),(225,35,225),(225,225,35),(225,225,350),
          (35,350,35),(350,35,350),(350,350,150),(350,350,35),(350,35,35),(150,150,350)]
    vals=[]
    for m,w,i in cases:
        z=row(d,mass=m,load=w,inertia=i)
        vals.append([m,w,i,f'{int(z.base_count)}/640',f'{int(z["count"])}/640',points(z['diff']),ci(z)])
    eq=T('mass_load_effects')
    j=row(eq,arm='C',contrast='interaction')
    sm=row(eq,arm='C',contrast='both_vs_35')
    return (lead('在 225 和 350 g 保持笔的质量和外形，分别降低向下载荷或横向转动惯量。两类改变的结果相差很大。把高质量条件的失败都解释为笔太难转动，与对照结果不符。')
        +rows([('载荷 W','通过居中质心施加竖直恒力，使净向下载荷等于 W 克物体的自重。惯性质量仍为 m。检查仿真器收到的力以及附加力矩。'),
               ('惯量 I','只改两个横向主惯量。I 表示具有相同横向惯量的 230 × 16 mm 均质笔质量，单位 g。沿笔轴的转动惯量保持不变。')])
        +label('成对的 C 完成数　·　种子 10131')
        +table('质量 m|载荷 W|惯量 I|原均质笔|干预后|变化（点）|配对 95% 区间',vals,'tight',mark=[3,4,7,9])
        +sub('每行对照是同质量、同一外形、同一世界的原始均质笔。两类干预分别打破质量与自重、质量与转动惯量之间的联系。样本数不能沿各行相加。')
        +label('350 g 的两因素组合')
        +para('同时将载荷和两个横向惯量调至 35 g 等效，与真正 35 g 相差 '+points(sm.estimate)+' 点，区间 '+ci(sm)+'。降低惯量的效果在低载荷与原载荷之间相差 '+points(j.estimate)+' 点，区间 '+ci(j)+'。')
        +note('350 g 在自重下完成 35/640 次，向下载荷降至 35 g 等效时完成 570/640 次。只减小横向惯量则为 5/640。该结果检验仿真中的受力条件，没有证明实体手的额定负载或电机瓶颈。'))

@chapter(28,'相机替换','区分运动相位、真实笔姿与手部反馈','相机　·　proxy_rates.csv、proxy_effects.csv、proxy_checks.csv、delay_heavy.csv、vision_check.py','proxy_rates delay_heavy')
def proxy_page():
    a=T('proxy_rates')
    z=T('proxy_effects')
    q=T('delay_heavy')
    data=[]
    for m in (35,150):
        for t in (20,600):
            def result(g):
                if t==600 and g=='V': return '—'
                r=row(a,mass=m,ms=t,arm=g)
                return f'{int(r.success)}  ({pct(r.rate)})'
            d=row(z,mass=m,subset='all',contrast='C1-U1' if t==20 else 'C30-U30')
            data.append([m,t,result('C'),result('U'),result('V'),points(d['diff']),ci(d)])
    e=[]
    for key,subtitle in [('004_005','004、005'),('others','其余八段'),('all','十段合并')]:
        info=[row(z,mass=35,contrast=g,subset=key) for g in ('C30-B30','C30-C1','U30-U1','delay_C-delay_U')]
        e.append([subtitle,*(points(r['diff']) for r in info),ci(info[-1])])
    y=row(q,ms=600)
    drop=q.query('ms>20 and (family_lo>0 or family_hi<0)')
    msg=('经七个延迟同时校正，可区分的差异出现在 '+'、'.join(str(int(t)) for t in sorted(drop.ms))+' ms。') if len(drop) else '七个时距同时校正后未分辨出两种质量的额外损失差异。'
    return (lead('只替换相机在噪声和延迟前拍到的笔。U 拍摄沿参考运动的虚拟笔，保留正确的场景相位。V 始终拍摄参考首帧。两组都不含真实笔运动，仍保留手部和上一动作的闭环。')
        +label('在同一批 640 个世界中移除真实笔运动')
        +table('质量 g|延迟 ms|C 真实|U 参考|V 静止|C−U 点|配对 95%',data,'tight')
        +sub('延迟设置和丢帧时钟保持一致。实测虚拟输入逐包核对参考源帧、误差上界、重复取帧以及不同质量下的逐值相等。V 只在 20 ms 运行。')
        +label('初筛提示 004、005 对过期信息敏感，独立检验如下')
        +table('35 g 分段|600 时 C−B|ΔC|ΔU|ΔC−ΔU|配对 95% 区间',e,'compact')
        +sub('Δ 为 600 ms 减 20 ms，单位为百分点。U 保留了延迟后参考的视觉相位，ΔC−ΔU 检验真实运动被延迟时的额外变化。组别由初筛选出，表中只用 10139。')
        +label('过期信息和质量的交互')
        +table('固定 ms|35 g 的 C|150 g 的 C|重笔额外变化（点）|同时校正 95% 区间',
            [[int(r.ms),pct(r.rate35),pct(r.rate150),points(r.interaction),ci(vars2(r),'family_lo','family_hi') if r.ms>20 else '基准'] for r in q.sort_values('ms').itertuples()],'tight')
        +note('各自减去 20 ms 的基线，再计算重笔减标准笔。'+msg+'替换也会改变手笔状态的相互一致性，不能把 C−U 当成独立视觉模块的固定价值。'))

@chapter(30,'冲击后分支','同一套指令到冲击第一步，再允许反馈','外力机制　·　prefix_rates.csv、prefix_effects.csv、prefix_audit.csv、impulse.md、prior/stress_eligible.csv','prefix_effects')
def prefix_page():
    q=T('prefix_effects');w=T('prefix_rates')
    raw=old('stress_eligible')
    p=old('pulse_eligible')
    r=row(p,metric='LS_interaction')
    items=[]
    for g in (1.5,3,6,12):
        z=row(raw,g=g,metric='LS_adjusted')
        y=row(raw,g=g,metric='LY_adjusted')
        items.append([g,n(z.n),points(z.estimate,2),ci(z,n=2),points(y.estimate,2),ci(y,n=2)])
    t=[]
    for pop,nm in [('risk','共同在险'),('all','全组')]:
        for arm in 'SXY':
            a=row(q,population=pop,contrast='L-'+arm)
            t.append([nm,n(a.n),f'L − {arm}',points(a.sham),points(a['diff']),points(a.net),ci(a,'family_lo','family_hi')])
    r1=row(q,contrast='L-S',population='risk')
    r2=row(q,contrast='L-X',population='risk')
    r3=row(q,contrast='L-Y',population='risk')
    return (lead('把同一世界未受力时的在线指令强制执行到冲击第一步结束。从下一步起，L 允许在线纠偏，S 继续原录制。X 与 Y 分别只将手观测、笔视觉换回未受力记录。')
        +label('重复利用旧试验的随机笔背景')
        +para('首轮 6607 的 1.5 倍脉冲，L 相对 S 扣基准后为 '+points(r.estimate,2)+' 点，95% 区间 '+ci(r,n=2)+'，不足以区分零增益。下表为另一独立种子 9209 的力度试验。')
        +table('峰值倍数|共同在险|L−S 净值|逐点 95% 区间|L−Y 净值|逐点 95% 区间',items,'compact')
        +sub('净值均先算受力组间差，再减无外力时的同一组间差。共同在险要求无外力录制成功，所有分支都活到受力前。受力第一步失败保留。')
        +label('本次固定 35 g 条件　·　12 倍峰值')
        +table('分母|世界数|比较|无外力组间差|受力差|扣基准后|三项校正区间',t,'compact',mark=[0])
        +sub('新种子 18541。成败差以百分点计。原始动作与滤后指令在分支前逐值一致。接触求解可能分叉，因此同时保留零力对照。主分母为共同在险，另报全样本敏感性。')
        +para('在完全相同的前缀指令下，允许反馈相对于继续开环的净增益为 '+points(r1.net)+' 点。单独保留笔视觉但替换手部输入，L 的相对净增益为 '+points(r2.net)+' 点。替换笔视觉时为 '+points(r3.net)+' 点。','indent')
        +note('这类分支检验的是扰动发生后使用新信息的作用。整段 B 与 C 还包含冲击前已经累积的差异。两种对照的数值不需要相等。'))



@chapter(14,'未见顺序','姿态相同，动作的时间顺序改变了','时序挑战　·　turn_curves.csv、turn_effects.csv、turn_survival.csv、turn_novelty.csv、return_path.md','turn_curves')
def order_page():
    z=T('turn_curves'); p=T('turn_effects')
    t=T('turn_survival'); library=T('turn_novelty')
    nwin=library[library.direction==-1].error_deg
    assert nwin.min()>0 and (library[library.direction==1].error_deg==0).all()
    v=Canvas(220,'保持分岔前参考相同，随后正转或倒转')
    fig.headline(v,'中点后存活率　·　仅比较 C',[('继续正转',C),('中点折返',B)])
    left=Panel(v,(44,39,615,144),[0,.5,1,1.5,2,2.5,3,3.5,4],guide=(.5,))
    for sign,col in [(1,C),(-1,B)]:
        s=t[(t.arm=='C')&(t.direction==sign)&(t.elapsed_ms>0)].sort_values('elapsed_ms')
        left.series([(0,1),*zip(s.elapsed_ms/1000,s.rate)],col,r=3.2)
    stats=[]
    for g in 'ABTC':
        a=row(z,direction=1,arm=g);d=row(z,direction=-1,arm=g)
        stats.append([g,a.success,d.success,d.tilt,d.position,d['drop']])
    w=row(p,comparison='reverse_minus_continue')
    y=row(p,comparison='C_minus_T_reverse')
    return (lead('转到中点前，两组的网络参考、关节基准、笔目标和减速过程逐帧相同。中点瞬时速度为零。之后一组沿原路径前进，另一组沿来路返回，时长与相位速度绝对值一致。')
        +panel(v.finish('order'),'横轴为分岔后的秒数。只取两个 C 都过了分岔前缀的 '+n(row(z,direction=1,arm='C').at_risk)+' 个世界。点间连线仅为阅读方便。存活到 4 秒与成功完成剩余动作不同。')
        +table('控制|继续完成|折返完成|折返角越界|折返位置越界|折返掉笔标志',stats,'compact')
        +sub('新种子 19051，每格 640 次。B 仍按原时钟，T 把原动作的补偿按新相位取样。没有折返成功录制可供直接使用。终止标志可重叠。')
        +para(f'折返相对继续，C 变化 {points(w["diff"])} 点，双项校正区间 {ci(w,"family_lo","family_hi")}。折返时 C−T 为 {points(y["diff"])} 点。两组都没有成功时，配对重采样无法提供有效的差异区间。','indent')
        +label('如何确认这段顺序没有在十条参考中出现')
        +para('排除分岔和端部的过渡区，对照 '+n(len(nwin))+' 个连续 11 帧的参考窗口。每个窗口的中心关节姿态都能精确匹配原动作。正向整窗也能匹配。折返窗口的最近匹配误差中位数为 '+val(nwin.median(),2)+'°，最小值为 '+val(nwin.min(),2)+'°，按 11 帧和 22 个关节计算均方根。')
        +note('摩擦与接触动力学不具时间反演对称性。返回路径没有成功示范来证明其可行性。这一反例只足以否定任意顺序都能迁移的说法，不能判定所有新花式都不可行。'))

@chapter(15,'速度与行程','把折返减慢，再比较相同的参考行程','速度　·　pace_curves.csv、pace_effects.csv、pace_survival.csv、pace_timeseries.csv、signed_speed.md','pace_curves')
def signed_page():
    z=T('pace_curves').sort_values('speed')
    r=T('pace_effects').query('population=="all"')
    v=Canvas(235,'同一中点之后不同方向速度的独立 C 组结果')
    fig.headline(v,'中点后速度倍率　·　负值沿原路径返回',[('整段完成',C),('等行程存活',LINK)])
    g=Panel(v,(42,40,616,158),[-1,-.75,-.5,-.25,0,.25,.5,.75,1],band=(0,0),guide=(.5,))
    g.series(zip(z.speed,z.rate),C,zip(z.wilson_lo,z.wilson_hi),r=3)
    for side in [-1,1]:
        q=z[z.speed*side>0]
        g.series(zip(q.speed,q.after_50),LINK,r=3)
    data=[]
    for a in [1,.5,.25]:
        f=row(r,positive_speed=a,metric='success')
        e=row(r,positive_speed=a,metric='equal_path')
        data.append([fig.num(a),pct(f.left_rate),pct(f.right_rate),points(f['diff']),ci(f,'family_lo','family_hi'),
                 f'{int(1/a)} s',points(e['diff']),ci(e,'family_lo','family_hi')])
    zero=row(z,speed=0)
    return (lead('另一批独立世界在相同位置减速，随后继续、静止或折返。只使用冻结 C。低速条件在同一剩余时长中走得更短，须同时比较相同行程。')
       +panel(v.finish('speed_after_turn'),'每个速度 640 个世界，种子 19061。等行程取分岔后走过 50 个原相位帧的时刻，此时已经离开过渡区。对于静止条件无等行程可比。')
       +label('正向减反向　·　速度倍率取绝对值')
       +table('速度|正向|反向|全程差|校正区间|等程时长|等程差|校正区间',data,'tight')
       +sub('两列差异均为百分点。三个速度各做整段和等行程比较，共六项同时校正。尚未到达中点的失败也计入该表。')
       +label('原地停留能否成功')
       +para(f'中点后参考不动，C 仍需在该处维持约 4.7 到 8.8 秒。实际完成 {int(zero.success)}/640 次，其中有 {int(zero.middle)} 次通过分岔前缀。')
       +para('四分之一速下，沿原方向走 50 帧后还有 '+pct(row(z,speed=.25).after_50)+' 存活，沿反向走同样行程还有 '+pct(row(z,speed=-.25).after_50)+' 存活。比较行程消除了目标距离差异，但不同速度之间仍有真实历时差异。')
       +note('同一段姿态序列在不同方向对摩擦、抓握和换指有不同要求。存活到给定行程并不表示精确复现轨迹。所有结论都受原有 55 mm 和 65° 容差约束。'))

@chapter(19,'感知通道','哪一路反馈更关键，取决于笔的质量','独立通道检验　·　channels_effects.csv、channels_rates.csv、channels_clips.csv、modalities.md','channels_effects')
def channel_page():
    q=T('channels_effects')
    d=q[q.population=='clean_success']
    lines=[]
    for seed,g,col in [(10131,'初筛',A),(18541,'复核',C)]:
        for test,title in [('extra_pen_5','5 g'),('extra_pen_150','150 g'),('interaction','轻减重')]:
            x=row(d,seed=seed,test=test)
            lines.append([g+'　'+title,x.estimate*100,x.family_lo*100,x.family_hi*100,col])
    b1=row(d,seed=18541,test='interaction')
    b2=row(q,population='all',seed=18541,test='interaction')
    q2=T('channels_rates').query('seed==18541 and population=="clean_success"')
    data=[[m,*[pct(row(q2,mass=m,arm=g).rate) for g in 'CSXY']] for m in (5,35,150)]
    x=row(d,seed=18541,test='feedback_150')
    return (lead('X 回放手部观测，仍看实际笔。Y 回放笔观测，仍感受实际手。以 X−Y 为差，再扣除 35 g 时的差。正值表示把视觉换回原记录造成的额外损失更大。')
       +panel(fig.effect_plot(lines,'两种替换额外损失的差',(-60,85),[-60,-40,-20,0,20,40,60,80],'modalities',row_h=27,first=114),'初筛用于选定检验。独立种子 18541 用新录制的 35 g 源，四项同时校正。每批只保留该源 C 成功的世界，三个质量仍严格按世界对齐。')
       +label('独立复核　·　每格 '+n(x.n)+' 个世界')
       +table('质量 g|C 在线|S 录制|X 回放手部|Y 回放笔观测',data,'compact')
       +para('复核中，5 g 与 150 g 的通道差异之差为 '+points(b1.estimate)+' 点。删掉任一动作后为 '+val(100*b1.omitting_lo)+' 到 '+val(100*b1.omitting_hi)+' 点。保留所有世界则为 '+points(b2.estimate)+' 点。150 g 下，C−S 扣除标称差仍有 '+points(x.estimate)+' 点。','indent')
       +para('S 回放该世界在 35 g 的完整残差。5 g 时，替换笔视觉造成的损失更大。150 g 时，替换手部观测造成的损失更大。两种质量下，保留其中一路都不足以恢复完整策略的成绩。')
       +label('能否用单步敏感度解释')
       +para('单次替换与整段替换的排序不必相同。在 10139 的最后保持帧做离线计算，150 g 时只换手部、只换笔和只换前次动作，伺服目标均方根差分别约 0.36°、0.37° 和 0.57°。历史差异经过后续接触会累积。')
       +note('输入维数和替换幅度不同。轻重笔的通道依赖在复核中再次出现相反排序。这个结果不能证明网络估计了质量或显式切换了控制模块。'))



@chapter(32,'机制复核','载荷、握姿与摩擦的七项独立检查','复核　·　independent_curves.csv、independent_tests.csv、factorial_effects.csv、independent.md','independent_tests')
def independent_page():
    tests=T('independent_tests');z=T('independent_curves')
    labels=['225 g　减载荷与原笔','225 g　减载荷与减惯量','350 g　减载荷与原笔','350 g　减载荷与减惯量',
            '−45 mm 与 +45 mm','−52 mm 与 +52 mm','低摩擦与高摩擦的标志差']
    ids=[f'load_vs_{name}_{m}' for m in (225,350) for name in ('original','inertia')]+[
           'minus_vs_plus_45','minus_vs_plus_52','mu_low_high_pos_minus_angle']
    detail=[]
    for key,title in zip(ids,labels):
        r=row(tests,test=key)
        detail.append([title,points(r.delta),ci(r,'family_lo','family_hi'),'> '+val(r.criterion*100,0),
                      '达到' if r.pass_check else '未确认'])
    def get(name):return row(z,cell=name)
    fields=[]
    for mass in [225,350]:
        u=[get(g+str(mass)) for g in ['uniform','load','inertia']]
        fields.append([mass,*[f'{int(z.success)}/640' for z in u]])
    lo=get('mu_low');hi=get('mu_high')
    fac=row(T('factorial_effects'),batch='pooled',contrast='interaction')
    return (lead('先看初筛和第一台设备的机制试验，再在另一批世界预先限定七项检查。复用 10139 的原质量结果，追加改变载荷、惯量、握姿和摩擦的 C 控制。')
        +label('同一批 640 个世界的干预结果')
        +table('质量 g|原始均质笔|载荷降至 35 g 等效|横向惯量降至 35 g 等效',fields,'compact')
        +para('对标称 35 g 笔施加额外向下恒力，使净载荷等效于 350 g，完成率为 '+ar(get('weight350'))+'。350 g 同时降低载荷和横向惯量后，完成率为 '+ar(get('both350'))+'。','indent')
        +label('七项同时校正　·　前项减后项')
        +table('预先指定的对比|差值|校正后区间|阈值|判断',detail,'compact')
        +sub('每行用 50,000 次按动作分层的完整世界配对重采样。前六行为成功率之差，单位为百分点。区间下界高于预设阈值才记为达到。')
        +label('两端摩擦的失败标志')
        +table('滑动系数|完成|保持期失败|位置越界|角度越界|掉笔标志',
            [[k,int(r.success),int(r.hold),int(r.position),int(r.angle),int(r.dropped)] for k,r in [('0.05',lo),('2.0',hi)]],'compact')
        +para('第七项把每个世界的位置越界指示减去角度越界指示，再做低摩擦减高摩擦。它是两个发生率差的差，乘 100 后可以超过 100。重叠标志同时保留。','indent')
        +note('合并两批 350 g 描述性对照，原条件、只减惯量、只减载荷、同时减小各完成 58、11、1,138、1,243 次。减惯量的贡献由 −3.67 变成 +8.20 点，差 '+points(fac.estimate,2)+' 点，逐点区间 '+ci(fac,n=2)+'。物理量独立可调是仿真设定。'))

@chapter(33,'录制和背景','换一批成功指令，结论是否改变','敏感性　·　tape_rates.csv、tape_pairs.csv、bridge_contrast.csv、background_pairs.csv、background_net.csv','tape_rates bridge_contrast background_pairs background_clips')
def donors_page():
    d=T('tape_rates')
    data=[[m,*(pct(row(d,mass=m,arm=g).rate) for g in ['B','R','M','Old','C'])] for m in (20,35,75,150)]
    t=T('background_pairs')
    cl=row(T('background_clips'),profile='torsion',mass=225,clip=4)
    assert (cl.original,cl.modified,cl.low_n,cl.original_low_rows,cl.modified_low_rows)==(55,5,60,51,1)
    rows1=[]
    for key,subtitle in [('torsion','训练扭转'),('bg','随机背景')]:
        for mass0 in ([20,35,75,150,225,350] if key=='torsion' else [35,75,150,225,350]):
            y=row(t,profile=key,mass=mass0,arm='C')
            r=row(t,profile=key,mass=mass0,arm='B')
            rows1.append([subtitle,mass0,pct(r.left_rate),pct(y.right_rate),pct(y.left_rate),points(y['diff'],2),ci(y,n=2)])
    h=row(T('bridge_contrast'),contrast='B-Old')
    mb=row(T('tape_pairs'),mass=35,contrast='M-B')
    assert row(d,mass=150,arm='R').success==1
    return (lead('B 只能说明一套独立选出的录制能做什么。用同一套测试世界更换录制来源，再把物体参数和扭转摩擦放回更接近训练或评测的背景。')
         +label('替代录制　·　种子 10131，每格 640 次')
         +table('质量 g|B 正式|R 另选成功|M 成功均值|旧录制|C 在线',data,'compact')
         +sub('R 为每段 16 个不同的成功来源，每个均衡分派到四个测试世界。M 将所有成功指令在相同帧取平均，属于合成指令。旧录制来自上一轮随机笔背景。均不读取当前观测。')
         +para('固定上轮 8123 的 47.5 g 随机笔世界，只换 B 的录制来源。新录制相对旧录制变化为 '+points(h['diff'])+' 点，配对 95% 区间 '+ci(h)+'。这项仅改变录制，不能用跨轮总均值代替。')
         +label('替代物理背景　·　与各自标称背景配对')
         +table('设置|质量 g|新 B|原 C|新 C|C 变化（点）|配对 95% 区间',rows1,'tight',mark=[1,6])
         +sub('训练扭转组在 10139 上只恢复训练配方的混合扭转摩擦。随机背景组在 10131 上同时放开尺寸、质心和两种滑动摩擦。原 C 列仅含相同种子。150 g 时两种改动方向相反。')
         +sub('225 g 恢复训练扭转时，总计多 10 次。004 从 55/64 跌至 5/64，分到低扭转的 60 个世界从 51 次跌至 1 次。其余九段合计增加 60 次。分段为事后描述，见 background_clips.csv。')
         +note('35 g 时合成均值比 B 高 '+points(mb["diff"],2)+' 点，配对区间 '+ci(mb,n=2)+'。150 g 两者均为零，R 完成 1/640。B 未必最优。另一种子复核见第 47 页。随机背景无法单独归因。'))

@chapter(41,'冲击读出','动作已经改变，下一步运动仍难预测','冲击时间线　·　event_response.csv、event_prediction.csv、event_prediction.npz、event_prediction.py','event_prediction')
def event_page():
    p=T('event_response').query('cohort=="live"')
    q=T('event_prediction').query('metric=="mm"')
    info=[]
    def sel(t,g,scope='live'):return row(q,ms=t,feature=g,cohort=scope)
    v=Canvas(218,'12 倍随机冲击后的输入响应及后续预测能力')
    fig.headline(v,'冲击后的下一步预测收益　·　时间（ms）',[('合用差分',C),('加真速度',VIOLET)])
    scale=Panel(v,(47,43,610,136),[0,100,200,300,400,500,600],yticks=[-.1,0,.5,1],ylim=(-.15,1),guide=(0,),band=(0,300))
    for g,c in [('both_lags',C),('oracle_velocity',VIOLET)]:
        h=q[(q.feature==g)&(q.cohort=='live')&(q.ms>=0)].sort_values('ms')
        scale.series(zip(h.ms,h.skill),c,r=2.7)
    for t in [0,20,40,60,100,200,300,400,600]:
        r=row(p,ms=t)
        a=sel(t,'both_lags')
        info.append([t,int(r.n),val(r.raw,4),val(r.eff_deg,3),val(sel(t,'static').rmse,2),pct(a.skill,2),pct(sel(t,'oracle_velocity').skill)])
    x=sel(20,'oracle_velocity','through600')
    return (lead('把种子 18119 中 12 倍脉冲与同一世界无外力轨迹相减。预测器仍只看过常规 ID 质量。冲击时刻还不知道随机方向，20 ms 后关节已经响应。')
       +panel(v.finish('shock'),'纵轴是相对零差基线的中心均方误差下降比例。浅色为施力时段。每个时刻预测未来 20 ms，只评价两条轨迹均有效的窗口。')
       +table('时刻 ms|世界|动作差|滤后差 °|基线 mm|合用差分|加真速度',info,'tight',mark=[1])
       +sub('原始和滤后动作差均先按 22 个关节求均方根，再取世界中位数。基线为忽略冲击时额外位移的均方根。最后两列越高越好，负值比零差预测更差。')
       +para('手部 44 维观测差中位数由 0.0017 上升到 0.0327，首个 20 ms 时视觉六维的差仍约为 0.0007。两种表示的数值尺度不同，只比较每一路自身随时间的变化。')
       +note('600 ms 后仅有 124 对仍有效。固定这 124 对重算 20 ms 处的真速度增益，得 '+pct(x.skill)+'，区间 '+ci(x)+'%。整组 75.4% 的估计不能代表只选取晚期存活世界的表现。'))



@chapter(42,'独立事件复核','见过较弱的力，能否读出更强的冲击','事件校准　·　impulse.md、impulse_scores.csv、impulse_effects.csv、impulse_clips.csv、impulse_support.csv','impulse_scores')
def impulse_readout_page():
    q=T('impulse_scores').copy()
    d=T('impulse_effects').copy()
    def get(g,f='6',t=20,k='center'):
        return row(q,ms=t,metric=k,feature=g,fit=f)
    inputs=[('当前观测','obs'),('当前隐层','hidden'),('当前动作','action'),('观测差分','diff_obs'),
        ('隐层差分','diff_hidden'),('关节速度差分','diff_dq'),('视觉差分','diff_pen'),('动作差分','diff_action'),('真速度','velocity')]
    info=[]
    for name,g in inputs:
        info.append([name]+[pct(get(g,f).skill) for f in ['base2','1.5','6','12']]+[pct(get(g,k='direction').skill)])
    def delta(g):
        x=row(d,ms=20,metric='center',feature=g,vs=g,fit='6',vs_fit='base2')
        return points(x.gain)+' '+ci(x)
    def decide(g):
        item=row(d,ms=20,metric='center',feature=g,vs=g,fit='6',vs_fit='base2')
        return ('有可检出的提高' if item.lo>0 else '出现下降' if item.hi<0 else '未检出明确变化')
    check=get('diff_hidden',t=0,k='direction')
    return (lead('新种子 18541，640 个世界各跑无外力及 1.5、6、12 倍四种条件。只改变离线读出器见过的例子。每次用其余九段动作拟合，测试留出的第十段动作在 12 倍力下的反应。')
      +label('受力后 20 ms，预测接下来 20 ms 的额外中心位移')
      +table('单轨迹特征|无外力等量|1.5 倍|6 倍|12 倍|方向 6 倍',info,'tight',mark=[3,4,8])
      +sub('前四个数值列为不同校准条件下，相对预测零额外位移的均方误差降幅。最后一列单独预测随机单位力方向，6 倍拟合、12 倍测试。差分为当前值减去上一帧。真速度包含角速度，策略无法直接读取。')
      +rows([('共同分母','四个条件都有效的 '+n(get('diff_obs').n)+' 个世界。读出器在单条轨迹上独立预测。只在计分时将有无外力两次的预测相减。无外力等量对照使用相隔 200 ms 的两个无外力时刻。'),
             ('能否迁移','校准从等量无外力改为 6 倍，观测差分的误差降幅改变 '+delta('diff_obs')+' 个百分点，'+decide('diff_obs')+'。隐层差分改变 '+delta('diff_hidden')+' 个百分点，'+decide('diff_hidden')+'。'),
             ('负对照','在随机力开始前的最后一个观测，隐层差分预测方向的分数为 '+pct(check.skill)+'，区间 '+ci(check)+'%。负值代表比零向量预测更差。')])
      +note('每个相对时刻单独拟合。时间已对齐且受力强度按批次已知，不能把结果当作在线力检测性能。12 倍列检验跨动作迁移，未留出强度。区间仅针对固定读出器的测试样本。'))

@chapter(43,'动作分解','同一步的动作差，分别来自哪些输入','分解　·　impulse_channels.csv、impulse_+020ms.npz、impulse_probe.py、features.py','impulse_channels')
def impulse_shap_page():
    t=T('impulse_channels')
    u=T('impulse_scores')
    cols=['q','dq','pen','previous','total']
    def g(tm,key):return row(t,ms=tm,channel=key)
    info=[];dec=[]
    for ms in [0,20,40,60,100,200,300,400,600]:
        info.append([ms,int(g(ms,'q').n)]+[val(g(ms,k).median_deg,4) for k in cols])
        if ms in (0,20,60,200,400):
            dec.append([ms]+[pct(row(u,metric='direction',ms=ms,feature=f,fit='6').skill) for f in
                ['diff_hand','diff_pen','diff_obs','diff_hidden','velocity']])
    return (lead('用无外力和 12 倍力的真实观测做离线单步替换。保持 91 维参考一致，枚举其余四块输入的 16 种组合，重新前向计算。无需把合成观测送回模拟器。')
       +label('当前指令差对滤后目标的贡献　·　度')
       +table('时间 ms|世界|关节角|关节角速度|笔视觉|前次动作|总差',info,'tight',mark=[1])
       +sub('精确 Shapley 分解。向量先乘以 0.5 的残差比例和 0.3 的写入比例，再按 22 个关节取均方根，表内为世界中位数。这里保持滤波器历史相同。向量在取模前精确相加，表内的正数不能相加。')
       +label('这些差分能否预测力方向　·　均方误差降幅')
       +table('时间 ms|手部差分|笔差分|观测差分|末层差分|真速度',dec,'tight',mark=[1])
       +sub('与前页方向列相同，使用 6 倍脉冲校准，12 倍脉冲测试。真速度输入为当前时刻，省去差分。每行使用四条件共同存活的世界，后期选择效应更大。')
       +note('单步分解量化了网络对不同输入的响应。预测方向、改变指令、最终救回整段动作是三个不同的问题。能否救回必须结合冲击后分支的配对结果判断。'))



@chapter(34,'表征入口','训练用了世界模型，部署时策略能看到什么','架构　·　meta/unitree_source、actor.npz、pinned.json、config_sources.csv、frozen_audit.csv','frozen_audit')
def architecture_page():
    x=T('frozen_audit')
    worst=float(x.max_raw.max())
    return (lead('发布检查点包含平滑后的策略网络、关节名、迭代号和部分配置。训练代码另有世界模型。部署时没有把世界模型预测或仿真真值作为策略输入。')
      +label('单个控制步　·　每 20 ms 运行一次')
      +table('输入|维数|含义',[
        ('参考通道','91','目标手指关节 22，目标笔中心与轴向 6，目标连杆点 63。'),
        ('手部反馈','44','当前 22 个关节位置和 22 个关节速度观测。'),
        ('笔的反馈','6','带噪声、偏置、延迟及丢帧的笔中心编码与轴向。'),
        ('动作记忆','22','上一步原始残差输出。滤波器另有自身状态。')],'wrap',widths=[22,11,67])
      +box('<b>163 维输入</b>　→　冻结归一化　→　512、256、128 维 ELU 隐层　→　22 维 tanh 输出<br>原始动作　→　缩放与滤波　→　叠加到参考关节角　→　底层伺服')
      +para('这是前馈网络，没有显式循环隐状态。前次动作、关节运动和物体状态可以间接携带过去的信息。末层是当前完整输入的确定性变换。对线性读出更方便，不能证明它得到了额外的外部信息。')
      +label('将检测到的信息与策略真正使用的信息分开')
      +rows([('读出','后续用冻结特征做离线岭回归。只拟合诊断器，所有预测均不反馈给策略。留出的动作只对诊断器是新动作。'),
             ('干预','交换输入块和强制切换回放，可以检验在这些替换条件下任务成绩怎样改变。合成的通道组合可能不在真实分布中。'),
             ('特权对照','训练世界模型可用物理参数、扰动和接触。部署策略没有笔的真速度、质量或力方向。真值读出的效果只能提示缺口。')])
      +sub('用保存的 163 维观测和权重在 CPU 重算网络。核查批次中的原始动作最大绝对差为 '+f'{worst:.2g}'+'。所有冻结检查见 frozen_audit.csv。')
      +cite('原始依据　'+repo('src/unitree_dex5s_pen_spin/rl/networks.py','88-L98','策略结构')+'　·　'+repo('src/unitree_dex5s_pen_spin/rl/networks.py','26-L70','世界模型')+'　·　'+repo('src/unitree_dex5s_pen_spin/rl/runner.py','76-L94','创建过程')+'　·　'+task('mdp/observations.py','31-L79','观测编码')))

@chapter(40,'表征负对照','相同宽度的随机特征也能带来大半收益','宽度匹配　·　random_control.md、negative_scores.csv、negative_effects.csv、negative_seeds.csv、negative_clips.csv','negative_scores')
def equal_width_page():
    p=T('negative_scores');d=T('negative_effects')
    def score(f,dom='macro',metric='mm',ms=20):
        return row(p,model=f,metric=metric,ms=ms,domain=dom)
    def delta(f,metric='mm'):
        return row(d,model='both_current',vs=f,metric=metric,ms=20,domain='macro')
    features=['obs_action','combined_shuffled','combined_generic','both_current']
    tab=[[label0]+[pct(score(f,dom).skill,2) for f in features] for dom,label0 in TESTRANGES+[('macro','七域同权')]]
    x,y=[delta(f) for f in features[1:3]]
    short=delta('obs_action')
    generic=score('combined_generic')
    axis=[pct(score(f,metric='axis_chord').skill,2) for f in features]
    return (lead('在同一批 18119 日志上，给 163 维当前观测和 44 维控制量各添 128 个数。比较训练后末层、打乱同类输入通道后的末层，以及无训练的同宽随机网络。')
       +label('下一步笔中心　·　相对零差预测的均方误差降幅')
       +table('配对条件|观测与动作|加打乱特征|加随机特征|加策略末层',tab,'tight',mark=[7])
       +sub('训练与测试分割、正则、配对样本同前。两种对照各 16 个种子，每个独立读出后平均误差。表格使用实际执行的动作。随机特征只用于离线比较。')
       +rows([('扣除宽度','加入策略末层后提高 '+points(short.gain,2)+' 个百分点。相对打乱通道仍有 '+points(x.gain,2)+' '+ci(x,'pair_lo','pair_hi',n=2)+'，相对随机网络为 '+points(y.gain,2)+' '+ci(y,'pair_lo','pair_hi',n=2)+'。两项使用 97.5% 配对区间。'),
              ('可重复性','随机网络七域平均从 '+pct(generic.draw_min,2)+' 到 '+pct(generic.draw_max,2)+'。按动作分别平均后，学习特征在 '+n(y.positive_clips)+'/10 段优于随机特征均值。轮换的是诊断器留出的动作。'),
              ('反例','同样预测 20 ms 的笔轴向量变化，表中从左到右的平均降幅分别是 '+'、'.join(axis)+'。训练后的末层没有在两个目标上都领先。')])
       +note('把新增列的全部增益归因于学到的动力学会夸大结论。即使扣除这两种非线性对照，中心预测仍有一小部分可读优势。此处没有测试用这些特征替换策略的控制收益。'))



@chapter(45,'研究判断','什么结果才值得继续做 Forward 训练','后续设计　·　未训练新策略、未搜索超参数、未用测试结果选择动作或控制器。')
def future_page():
    return (lead('建议先验证一件事。给定同样的历史、动作和数据量，动力学目标能否让策略更早识别接触变化，从而在新条件下救回更多整段动作？现有实验只验证了前半部分的可测性。')
       +label('从 INTACT 复现中带来的问题')
       +para('根据本次研究提供的复现观察，加入 Forward 在 PushT 上明显改善泛化，RoboTwin 上没有稳定复现。这里把它作为待检验的研究动机。没有获得两次复现的原始日志，不能把该差异当成本次结果，也不能归因为某一种动力学。')
       +para('INTACT 用局部状态转移及未来目标约束共享的意图到动作映射。Dex5s 已有用于训练的世界模型，线上动作仍来自前馈策略。这里最直接的问题是可部署观测能否在必要的时刻支持有用的状态估计。')
       +label('下一阶段的三道检验')
       +rows([('先分清缺口','锁定整段动作、物理世界和强度三种留出。等量比较当前观测、短历史、随机特征、冻结隐层和真速度。分开计分无接触、换指、冲击后 20 至 100 ms。用笔中心和轴向两个目标防止挑指标。'),
              ('再检验目标','未来获准训练后，固定架构、时序编码、数据、配对划分、种子与算力。分别关闭或加入动作条件前向目标，另做打乱动作和等宽无训练特征对照。训练和评测都避免将真实物理参数泄露到线上。'),
              ('最后回到控制','预先指定新世界和新动作的整段成功率、起始保持失败率、扰动后净增益。比较不同训练种子的配对结果。加入来自独立成功示范且训练从未使用的动作，给出可行性基准。')])
       +label('事先写下能否定方案的结果')
       +note('若打乱动作后效果不变，不能称为动作条件动力学收益。若收益只在同动作或单一相位出现，不能主张表征可迁移。若真值读出明显领先，但可用历史和训练目标都无改善，应先检查传感时序。预测改善而任务不改善时，撤回控制增益主张。')
       +cite('研究背景　'+link('https://arxiv.org/abs/2607.26056','INTACT 论文')+'　·　'+link('https://github.com/zju3dv/INTACT-JEPA','INTACT 项目')+'　·　'+link('https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/'+UNIT,'Unitree 发布版本')))

@chapter(46,'复现与数据','从逐次结果追到一次推理','交付　·　README.md、DATA.md、SHA256SUMS、tables/analysis.json、tables/recorded.json、gen/reproduce.py','trajectory_index')
def reproducibility_page():
    z=read(tables/'analysis.json')
    v=read(tables/'recorded.json')
    k=read(tables/'pinned.json')
    assert z['unstable']==z['overflow']==0
    def counts(tag,name):
        a=v[tag]
        return [name]+[n(a[f]) for f in ('worlds','trajectories','trace_ticks','h3_full_ticks','h12_full_ticks')]
    return (lead(f'本次扩展包含 {n(z["finished"])} 个模拟设置、{n(z["arms"])} 个设置与控制组组合，共 {n(z["first_episodes"])} 个首回合、{n(z["decision_ticks"])} 个有效控制步。相同世界被多个条件复用。计数不包含上轮试验和本轮另行录制的示范库。')
       +triple([('c',n(z['gpu_counts']['NVIDIA GeForce RTX 5090']),'双 5090　首回合'),('a',n(z['gpu_counts']['NVIDIA GeForce RTX 4070 Ti SUPER']),'桌面 WSL　首回合'),('b','0 / 0','失稳 / 缓冲溢出')])
       +label('实际保存覆盖　·　各行互有重叠')
       +table('分组|首回合|完整轨迹|有记录的步|末层步|前两层步',[
            counts('all','全部'),counts('online_C','在线 C'),counts('mass','质量确认'),counts('dense','动力学密集批')],'tight')
       +sub('完整轨迹从保持开始，保留首次终止步。末层每步保留，前两层每五步保留一次，均为半精度。额外的离散时刻末层有效记录共 '+n(v['all']['h3_snapshot_ticks'])+' 个，可能与轨迹重叠，不重复累加。')
       +rows([('找一次试验','tables/trials.csv 按 job、arm、clip、row 定位。跨档配对还须核对种子、背景及干预。data_index.csv 列出覆盖，trajectory_index.csv 给出轨迹文件和列号。'),
              ('看一段轨迹','在完整目录运行 python gen/read_dataset.py。默认取 150 g、动作 001、组 C。training_windows.py 分开返回可见历史、未来真值和审计信息。不要将终止后的缓存用于学习。'),
              ('重新计算','核对 SHA256SUMS，再运行 python gen/reproduce.py。统计分析只需要 CPU、NumPy 和 pandas。复跑物理仿真需单独安装锁定的 Linux 环境，接触分叉会造成微小得分差异。')])
       +label('直接提取配对样本')
       +para('两个版本都有 paired_examples.npz。十个物理或传感条件、十段动作、每段十个预定时刻，其中 984 个时刻保有有效历史。paired_example.py 读取 20、100、200 ms 后的真值，future_folds.csv 为以后按完整动作分组提供起点。','sub')
       +label('锁定版本')
       +para('Unitree '+tt(k['unitree'][:12])+'　·　Isaac Lab '+tt(k['isaaclab'][:12])+'　·　Newton '+tt(k['newton'][:12])+'<br>PyTorch 2.11.0 cu130　·　MuJoCo Warp 3.15.0　·　Warp 1.17.0','sub')
       +sub('原检查点 SHA256　'+tt(k['checkpoint'])))



@chapter(2,'结果导读','扣掉标称优势，哪些条件更需要在线调整','九轴初筛　·　pilot_curves.csv、pilot_pairs.csv、pilot_vs_base.csv。表中各行是选取的代表点。','pilot_vs_base background_family')
def overview():
    p=T('pilot_vs_base')
    bg=row(T('background_family'),profile='bg',mass=225,metric='background')
    assert (bg.original,bg.modified,bg.n)==(428,244,640)
    q=T('pilot_curves')
    choices=[('mass',75,'质量 75 g'),('mass',150,'质量 150 g'),('mass',350,'质量 350 g'),
       ('diameter',12,'直径 12 mm'),('diameter',21,'直径 21 mm'),('length',410,'长度 410 mm'),
       ('com',50,'质心 +50 mm'),('mu',.05,'摩擦 0.05'),('mu',2,'摩擦 2.0'),
       ('slide',-52,'握笔 −52 mm'),('slide',52,'握笔 +52 mm'),('thumb',10,'拇指 +10°'),
       ('delay',30,'延迟 600 ms'),('pulse',12,'外力 12 倍')]
    info=[]
    for family,x,name in choices:
        vals=[row(q,arm=g,factor=family,x=x).rate for g in 'ABC']
        u=row(p,contrast='delta(C-B)',factor=family,x=x)
        assert abs((vals[2]-vals[1])-108/320-u['diff'])<1e-6
        info.append([name]+[pct(t) for t in vals]+[points(vals[2]-vals[1]),
                     b(points(u['diff']),'c' if u.lo>0 else 'b' if u.hi<0 else 'a'),ci(u)])
    def nav(i,j,txt):
        return link('#p'+str(i),f'{i:02d}–{j:02d}　{txt}')
    return (lead('种子 10021 的同一批 320 个世界，标准条件下 C 比 B 多完成 108 次，即 33.75 个百分点。将各档的 C−B 再减去这 33.75 点，可见改变一个因素后，在线优势是扩大还是缩小。')
       +table('单项变化|A|B|C|C−B|优势变化|配对 95% 区间',info,'tight',mark=[1,6,12,13])
       +sub('左侧为完成率，右侧三列单位均为百分点。绿色表示优势显著扩大，棕色为显著缩小。区间按完整世界分层重采样，未校正筛选，供发现问题。首屏的标准笔数字来自两批新的质量复核。')
       +para('150 g 时优势扩大主要因为固定回放失效。350 g 时两者都接近下限，差值缩小。12 倍施力的差几乎不变，要隔离受力后的纠偏，需从完全相同的指令前缀切换，见第 30 页。')
       +note('质量边界随背景移动。225 g 时，单独改变质量的 C 完成 428/640。再让尺寸、质心和两种滑动摩擦在公开范围内变化，只完成 244/640，下降 28.75 点。20 项探索性对比校正区间为 '+ci(bg,'family_lo','family_hi',n=2)+' 点。详见第 33 页和 background_family.csv。')
       +label('按问题阅读')
       +table('设计与控制|物理与失效|表征与数据',[
           [nav(3,6,'设计和历史'),nav(20,21,'轻重与载荷'),nav(34,36,'架构与可读性')],
           [nav(7,11,'质量与评分'),nav(22,26,'握姿、尺寸与地面'),nav(37,40,'动力学与负对照')],
           [nav(12,17,'时钟和折返'),nav(27,31,'延迟和冲击'),nav(41,44,'冲击与通道')],
           [nav(18,19,'实时纠偏'),nav(32,33,'复核与背景'),nav(45,47,'后续、复现与重置')]],'wrap trim'))


@chapter(16,'等行程复核','短程折返可以完成，减速的作用很小','返程　·　distance.md、path_common.csv、path_effects.csv、path_travel.csv、tracking_scores.csv','tracking_scores path_effects')
def distance_page():
    t=T('path_common')
    v=Canvas(235,'反向的速度不同，达到相同路程时的存活率')
    fig.headline(v,'折返行程占原后半段的比例　·　种子 19271',[('全速',C),('半速',LINK),('四分之一速',B)])
    g=Panel(v,(44,44,612,155),[0,5,10,15,20,25,30,35,40,45,50],xformat=lambda x:str(x)+'%',band=(25,25),guide=(.5,))
    for rate,color in [(-1,C),(-.5,LINK),(-.25,B)]:
        x=T('path_travel').query('seed==19271 and speed==@rate and percent<=50').sort_values('percent')
        g.series(zip(x.percent,x.rate),color,r=0)
        for d in range(5,min(50,int(-rate*100))+1,5):
            g.v.dot(g.x(d),g.y(row(x,percent=d).rate),color,2.4)
    summary=[]
    for s in (19061,19271):
        e=row(T('path_effects'),seed=s,rounding='ceil')
        summary.append([s,*[int(row(t,seed=s,speed=v).upper) for v in [-1,-.5,-.25]],points(e['diff'],2),ci(e,'family_lo','family_hi',n=2)])
    h=row(T('tracking_scores'),offset=0,speed=-.25)
    return (lead('四分之一速沿原路返回约 59 到 110 个参考帧，随后已到本段的时间上限。问另外两种速度到达该位置时是否仍有效。这样能分清减速与行程缩短各自能解释多少。')
          +panel(v.finish('travel'),'横轴按每个动作的原后半段长度归一化。转动到中点以前的失败也计入分母。四分之一速只走到 25%，半速只走到 50%。全速此后无存活。')
          +label('折返 25% 行程时的存活数　·　每格 640 次')
          +table('种子|全速|半速|四分之一速|最慢减全速（点）|校正区间',summary,'compact',mark=[1])
          +sub('19061 为发现批次。19271 为独立复核，三项检验同时校正，完整区间落在预设的 ±5 个百分点内。等行程取首次越过相位的帧，改用前一帧的整数下界结果相同。')
          +label('真正跟着转了多少')
          +para(f'独立复核中 {n(h.complete)} 次四分之一速折返完成。与在分岔处冻结实际笔姿相比，{n(h.better_rotation)} 次的角度均方根误差更小。两种误差的中位数为 {val(h.median_rms_deg)}° 和 {val(h.median_frozen_rms_deg)}°。这些样本中真实笔轴相对分岔点的最大转角中位数为 {val(h.median_peak_motion_deg)}°。')
          +note(f'同时有 {n(h.frozen_pass)} 次即使笔姿完全不变，位置和角度误差也不会越界。这是几何计算，未模拟静止时是否会掉笔。若将两条容差减半并要求全程满足，实际轨迹中只剩 {n(h.strict_all)}/640 次通过。'))

@chapter(17,'改变折返点','失效并不总发生在同一处手势','路径位置　·　shift_curves.csv、shift_effects.csv、shift_worlds.csv、shift_clips.csv、path_analysis.py','shift_effects')
def location_page():
    ss=T('shift_curves')
    w=T('shift_effects').query('scope=="common"')
    q=T('shift_clips').query('scope=="common"')
    details=[];score=[]
    for c in CLIPS:
        a=row(q,clip=c,offset=24); b0=row(q,clip=c,offset=48)
        details.append([f'{c:03d}',int(a.n),val(a.original_distance),val(a.new_distance),
                   val(b0.new_distance),val(a.effect),val(b0.effect)])
    for shift in [24,48]:
        e=row(w,offset=shift)
        score.append([shift,val(e.mae_travel,2),val(e.mae_phase,2),val(e.effect,2),
                         ci(e,'family_lo','family_hi',scale=1,n=2),int(e.new_censored)])
    return (lead('分岔沿原路径后移 0、24、48 帧。全速继续时分别完成 '+
            '、'.join(str(int(row(ss,offset=t,speed=1).success)) for t in (0,24,48))+
            ' 次，每组 640 次。全速反向三次都没有完成。比较同一世界从各个分岔点起能走多远。')
        +label('两条预测规则　·　单位为原动作的相位帧')
        +para('第一条假设每个世界能折返的距离不变。第二条假设总在原路径的同一位置失效，因此后移 24 帧，预计能多走 24 帧。按每个世界的原折返结果预测，比较绝对误差。')
        +table('后移量|固定行程误差|固定位置误差|前者减后者|校正区间|达到截点',score,'compact')
        +sub('分母为三次折返都活过各自分岔的 '+n(w.n.iloc[0])+' 个世界。路程按平滑映射算，预设上限 170 帧，超过计 170。负差更支持固定行程，正差更支持固定位置。')
        +label('动作内的中位失效距离与平均误差差')
        +table('动作|配对数|原距离|后移 24|后移 48|误差差 24|误差差 48',details,'tight',mark=[0,4,7])
        +sub('前面三列距离为各动作的中位数，最后两列按配对世界先算误差差再平均。共同子集与每组独立计算的全部 64 行会有差别。')
        +note('后移 48 帧时，固定行程整体更接近结果，但仍有约 39 帧平均误差。动作 005、006、007 更接近固定位置。两种简单规则都不足以概括不同接触历史造成的分叉。'))


@chapter(9,'重笔复核','80% 可靠率附近，平均成绩和单次成败有何差别','重笔　·　upper_edge.md、edge_rates.csv、edge_pairs.csv、edge_limits.csv、edge_repeat_trace.csv','edge_rates edge_pairs edge_worlds edge_limits')
def edge_page():
    rates=T('edge_rates')
    z=rates[~rates.repeat].sort_values('mass')
    main=z[z.mass>35]
    w=T('edge_pairs')
    r=row(T('edge_reversals'),clip=0)
    repeat=row(w,kind='identical')
    clips=T('edge_clips')
    selected=clips[(clips.mass==185)&~clips['repeat']]
    assert len(selected)==10 and (selected.rate<.80).sum()==4
    inputs=T('edge_repeat_inputs'); sample=T('edge_repeat_trace')
    assert (inputs.sha256==inputs.repeat_sha256).all() and len(inputs)==32
    assert (sample.first_after==0).sum()==8 and (sample.first_raw>0).all()
    end=row(w,kind='span')
    limits=T('edge_limits')
    def segment(k):
        u=limits[limits.method==k]
        if (u['index']==0).any():return '未夹定'
        return '、'.join(f'{j.lower_mass:g}–{j.upper_mass:g} g' for j in u.itertuples())
    v=fig.Canvas(210,'重笔完成率的区间与同世界相邻质量之间的双向翻转')
    v.text(3,12,'完成率与同时区间（%）',fig.INK,13,True)
    v.text(357,12,'每增加 5 g，成败如何改变（%）',fig.INK,13,True)
    lo=min(.66,main.bound_lo.min()-.01)
    hi=max(.90,main.bound_hi.max()+.01)
    p=fig.Panel(v,(36,41,276,137),list(main.mass),yticks=[.7,.75,.8,.85,.9],ylim=(lo,hi),
                fmt=lambda u:f'{100*u:.0f}',guide=(.8,))
    p.series(zip(main.mass,main.rate),fig.C,zip(main.bound_lo,main.bound_hi),r=3.1)
    a=w[w.kind=='adjacent'].copy()
    a['lost']=a.worse/a.n
    a['gained']=a.better/a.n
    h=np.ceil(a[['lost','gained']].max().max()*50)*.02
    h=max(.04,h)
    p=fig.Panel(v,(390,60,275,118),list(a.second_mass),yticks=np.linspace(0,h,4),
                ylim=(0,h*1.08),fmt=lambda y:val(100*y,1))
    p.series(zip(a.second_mass,a.lost),fig.B,r=3)
    p.series(zip(a.second_mass,a.gained),fig.C,r=3)
    v.legend(386,37,[('成功转失败',fig.B),('失败转成功',fig.C)],122)
    rows1=[]
    for _,t in z.iterrows():
        rows1.append((str(int(t.mass)),n(t.success),pct(t.rate,2),ci(t,'sim_lo','sim_hi',n=2),
                      ci(t,'bound_lo','bound_hi',n=2),str(int(t.hold_fail)),str(int(t.tilt))))
    return (lead('新种子 19621，每档同一批 2,560 个世界。按 5 g 定位，80% 的实测跨越落在 '+segment('observed')+'。八档同时校正后，Wilson 区间对应 '+segment('wilson')+'，保守界对应 '+segment('exponential')+'。')
        +panel(v.finish('upper-edge'),'横轴单位均为 g。左图误差线为更保守的指数界，虚线标出 80%。右图横轴取两档中较重的一档，分母均为 2,560。')
        +table('质量 g|成功数|完成率|Wilson（%）|指数界（%）|保持失败|角度越界',rows1,'tight')
        +sub('八档合计错误率控制在 5%。指数界允许各段成功概率不同，假定世界独立，用二值相对熵反解每侧尾概率 0.05/16。表内失败原因可能重合。')
        +para('185 g 的十段均值高于 80%，其中四段却没有达到 80%。动作 001 的 256 次全部完成，006 仅完成 115 次。这里给出的是十段等权平均在离散网格上的跨越范围，不能保证单段表现。','indent')
        +label('同一世界加重，有时反而完成了')
        +para(f'170 到 200 g 共 {n(r.n)} 个世界，其中 {n(r.an_increase)} 个至少出现一次由败转胜。只比两端，{n(end.worse)} 个由胜转败，{n(end.better)} 个反向翻转。平均变化为 {points(end["diff"],2)} 个百分点。')
        +note(f'185 g 的 32 个输入数组逐字节相同。复跑有 {n(repeat.switched)} 次翻转（{pct(repeat.switched_rate,2)}），总成绩仅变 {points(repeat["diff"],2)} 点。十条逐帧样本的首步动作全部相同，其中八条的模拟状态在第一步后已有差别。复跑只检查数值分叉，不能把所有翻转归给质量。'))


@chapter(44,'读出与纠偏','预测误差集中在最难救回的世界','分层　·　rescue.md、rescue_metrics.csv、rescue_scores.csv、rescue_overlap.csv、rescue_strata.csv','rescue_metrics rescue_scores rescue_overlap')
def rescue_results():
    m=T('rescue_metrics')
    h=T('rescue_scores')
    a=T('rescue_overlap')
    d=h[h.ms==20]
    def metric(g,f='diff_obs'):return row(m,group=g,feature=f)
    def line(g,f):return row(d,group=g,feature=f)
    groups=[('risk','全部在险'),('replay_ok','S 完成'),('replay_fail','S 失败'),('saved','S 败、L 成'),('both_fail','S 与 L 都败')]
    pairs=['diff_obs','diff_hidden','velocity']
    table1=[]
    for k,l in groups:
        o=metric(k)
        table1.append((l,n(o.n),val(o.base_rms,2),pct(o.sq_share),*[pct(metric(k,f).skill) for f in pairs]))
    tot=metric('risk')
    v=fig.Canvas(121,'样本数与零预测平方误差份额，不重叠的三个分组')
    groups2=[('replay_ok','S 完成',fig.LINK),('saved','S 败、L 成',fig.C),('both_fail','S 与 L 都败',fig.B)]
    for j,(key,title,col) in enumerate(groups2):
        x=120+j*180
        v.rect(x,5,10,10,col,2)
        v.text(x+17,10,title,col,12.4,True)
    for k,(field,title) in enumerate([('n','世界数占比'),('sq_share','误差占比')]):
        y=40+47*k
        x=120
        v.text(1,y,title,fig.INK,12.6,True)
        for group,_,col in groups2:
            frac=metric(group)[field]/(tot.n if field=='n' else 1)
            width=544*frac
            v.rect(x,y-9,width,18,col)
            v.text(x+width/2+(-8 if k==1 and group=='replay_ok' else 4 if k==1 and group=='saved' else 0),y+22,pct(frac),col,11.3,True,'middle')
            x+=width
    t2=[]
    for method,caption in [('raw','全部'),('magnitude','位移分层'),('magnitude_clip','再按动作')]:
        vals=[]
        for group in ('saved','both_fail'):
            rc=row(a,strata=method,group=group,feature='diff_obs')
            rr=row(a,strata=method,group=group,feature='diff_hidden')
            vals.extend([n(rc.included),val(rc.base_rms,1),pct(rc.skill),pct(rr.skill)])
        t2.append([caption,*vals])
    u=line('saved','hidden_minus_obs')
    return (lead('12 倍力冲击后 20 ms，611 个共同在险世界中，107 个在实际纠偏 L 和回放 S 下均失败。它们占零预测平方误差的 '+pct(metric('both_fail').sq_share)+'。这使总体预测分数更接近最难一组。')
       +panel(v.finish('rescue-error'),'用同世界、同方向和同相位的独立全程在线 C 记录做预测。L 与 C 在 '+n(u.different)+' 个仅 L 救回的世界、全部在险中的 '+n(line('risk','diff_obs').different)+' 个世界成败不一致。')
       +table('事后分层|个数|位移 mm|误差占比|观测差分|末层差分|真速度',table1,'tight',mark=[3,4])
       +sub('位移为额外运动的均方根。右三列是相对零预测的平方误差降幅。使用 6 倍力校准和留动作测试。末两行细分 S 失败，不能重复加总。')
       +label('粗略对齐位移大小之后，两组的差距是否还在')
       +table('加权口径|救回数|mm|观测|末层|同败数|mm|观测|末层',t2,'tight')
       +sub('按位移模长的两倍区间分层，再与动作号交叉。保留两组都有样本的层，按重叠程度给两组相同总权重。mm 表示加权均方根。层内位移仍有差异。')
       +para('49 个救回世界中，末层相对于观测的分数差为 '+points(u.skill)+' 点，逐点区间 '+ci(u)+'。细分后共同覆盖只有 25 和 39 个世界。事后分组只做诊断，不能用于部署。')
       +note('若未来训练 Forward，建议把可救回比例、各运动尺度的误差和真实任务成败并列。少数剧烈失败能主导预测损失，降低这部分损失未必增加成功次数。'))


@chapter(31,'反馈时机','受力之后，晚一些恢复反馈还能救回多少','时机　·　onset.md、onset_rates.csv、onset_effects.csv、onset_audit.csv、onset_worlds.csv','onset_effects onset_rates')
def onset_page():
    q=T('onset_effects')
    z=T('onset_rates')
    picked=q[(q.population=='risk')&(q.ms>20)]
    main=z[z.population=='risk']
    v=fig.Canvas(223,'延迟启用纠偏的净增益与提前开启的额外收益')
    order=[40,60,100,200,400,600]
    bottom=min(-.02,picked.family_lo.min()-.004)
    top=max(.08,picked.family_hi.max()+.004)
    lo=np.floor(bottom/.03)*.03
    hi=np.ceil(top/.03)*.03
    for j,(subtitle,key,color) in enumerate([('当时开启与始终回放相比','gain',fig.C),
                                         ('20 ms 开启与当时开启相比','early',fig.B)]):
        v.text(j*343+3,13,subtitle,fig.INK,13,True)
        p=fig.Panel(v,(j*343+36,39,277,143),order,log=True,
              yticks=np.arange(lo,hi+.001,.03),ylim=(lo,hi),guide=(0,),fmt=lambda r:val(r*100,0))
        w=picked[picked.test==key].sort_values('ms')
        p.series(zip(w.ms,w.net),color,zip(w.family_lo,w.family_hi),r=3.25)
    rows1=[]
    for g in ['L','G2','G3','G5','G10','G20','G30','S']:
        a=row(main,arm=g)
        u=row(q,arm=g,test='gain',population='risk')
        d=row(q,arm=g,test='early',population='risk')
        v0=row(q,arm=g,test='gain',population='all')
        rows1.append([str(int(a.ms)) if g!='S' else '回放到底',n(a.pulse),n(a.zero),
                 n(a.failed_before) if g!='S' else '—',points(u.net,2),points(d.net,2),points(v0.net,2)])
    a=row(picked,test='gain',ms=600)
    h=row(picked,test='early',ms=600)
    back=row(T('onset_overlap'),population='risk',ms=600)
    assert (picked.query("test=='gain'").family_lo>0).all()
    assert list(picked[(picked.test=='early')&(picked.family_lo>0)].ms)==[600]
    assert back.rescued_early==49 and back.still_passed==21
    return (lead('把在线纠偏的第一步从 20 ms 推迟到不同时间。此前沿用同世界未受力录制，开启后一直使用完整策略。这里延迟的是接管时间，相机仍按标准时序工作。')
      +panel(v.finish('onset-gain'),'横轴是首次在线的时间（ms，对数刻度），纵轴为成功率净差（百分点）。均扣除无外力时相同干预的差异。六个时间共十二项同时校正。')
      +table('启用 ms|受力成功|无外力成功|启用前败|相对回放|早启优势|全组净增',rows1,'tight')
      +sub('三列计数沿用 611 个共同在险世界，未等到开启就失败的试次仍计入。后三列为百分点。全组净增使用 640 个世界，和始终回放相比。')
      +label('脉冲已经结束，启用反馈仍然有用')
      +rows([('对比回放','六档的净增益下界都高于零。到 600 ms 才接管，脉冲已结束 300 ms，仍增加 '+points(a.net,2)+' 点，区间 '+ci(a,'family_lo','family_hi',n=2)+'。最早接管救回的 49 个世界中，有 21 个此时接管也成功。'),
             ('对比早启','20 ms 相对 600 ms 增加 '+points(h.net,2)+' 点，区间 '+ci(h,'family_lo','family_hi',n=2)+'。与 40 至 400 ms 各档的差异区间均跨零，不能证明第一步的反应不可替代，也不能判为等效。')])
      +note('第 27 页的 600 ms 是持续的相机延迟。这里仅延后接管，接管后使用正常观测。600 ms 接管组有初始浮点差异，见第 47 页。各时间复用同一批世界，增益不能相加。'))


@chapter(10,'评分敏感性','转完一段动作，能否也转得足够准','容差　·　tolerance.md、precision_grid.csv、precision_duration.csv、precision_matched.csv','precision_grid precision_matched')
def tolerance_page():
    q=T('precision_grid')
    h=T('precision_duration')
    p=T('precision_matched')
    def counts(low,high):
        return n(low) if low==high else n(low)+'–'+n(high)
    def point(m,ds,angle,g='C'):
        z=row(q,mass=m,pos_mm=ds,tilt_deg=angle,arm=g)
        assert z.n==1280
        return counts(z.minimum,z.maximum)
    v=fig.Canvas(234,'标准质量与 150 g 重笔在不同位置和角度门槛下的完成率')
    for j,m in enumerate((35,150)):
        x=344*j
        v.text(x+2,13,f'{m} g　·　C 完成率（%）',fig.INK,13.5,True)
        v.text(x+3,40,'角度',fig.MUTED,11.3)
        for t,a in enumerate([65,55,45,35,30,25,20]):
            y=52+t*25
            v.text(x+33,y+11,str(a)+'°',fig.MUTED,11.8,False,'end')
            for i,b1 in enumerate([15,20,25,30,35,40,55]):
                l=x+42+41*i
                r=row(q,arm='C',mass=m,pos_mm=b1,tilt_deg=a).rate_min
                if t==0:v.text(l+20,40,str(b1),fig.MUTED,11.6,True,'middle')
                v.rect(l,y,39,23,fig.tint(fig.C,r),1.5)
                v.text(l+19.5,y+11,'0' if r==0 else '<1' if r<.01 else val(r*100,0),
                       'white' if r>.62 else fig.INK,11.7,True,'middle')
                if a==30 and b1==25:v.add(f'<rect x="{l-1}" y="{y-1}" width="41" height="25" stroke="{fig.B}" fill="none" stroke-width="2.4"/>')
    tab=[]
    for m in (5,35,150,225,350):
        u=row(h,mass=m,arm='C',steps=5)
        tab.append([str(m),point(m,55,65),point(m,40,45),point(m,25,65),point(m,55,30),point(m,25,30),
                    counts(u.lower,u.upper)])
    f=row(p,mass=150,metric='avg_axis_deg')
    g=row(p,mass=150,metric='max_deg')
    s=row(T('precision_runs'),mass=150,arm='C')
    assert s.median_run_lower==s.median_run_upper==8 and not s.any_hold
    return (lead('官方容差下，150 g 笔的 C 完成率为 87.9%。只把允许的位置偏差从 55 mm 收到 25 mm，已降到 20% 左右。同时把轴角从 65° 收到 30°，只剩 5.4%。')
       +panel(v.finish('tolerance'),'列为中心误差门槛（mm），行为轴角门槛。颜色与数字取可确认完成比例，棕框为 25 mm、30°。右上角是官方结果。')
       +label('C 完成数　·　每格共 1,280 次')
       +table('质量 g|55 / 65|40 / 45|25 / 65|55 / 30|25 / 30|连续 5 步',tab,'compact',mark=[1,2])
       +sub('列名依次为 mm 和度。前五列要求每个控制步都满足，末列在 25 mm、30° 下连续 5 步超任一限值才判新增失败。原有失败都仍计失败。半精度读数恰好压线时给出两侧计数，范围只代表量化误差。')
       +label('误差主要集中在转动中的短时偏离')
       +para('150 g 的 1,125 次官方成功中，最长连续超限的中位数为 8 步，90 分位为 28 步，保持期均无超限。按控制周期，8 步约 160 ms。若连续 10 步才判新增失败，仍只完成 632–634 次。')
       +para(f'在 35 与 150 g 均成功的 {n(f.n)} 对中，重笔运动期平均轴角误差高 {val(f["diff"],2)}°，每回合最大轴角误差的均值却高 {val(g["diff"],2)}°，配对区间 {ci(g,scale=1,n=2)}°。')
       +note('这些阈值用于检验结论对评分的依赖，不代表实物标准。严格要求下连标准笔也会受损。25 mm、30° 时，35 g 的 B 仍有 370–371 次，C 为 757–760 次。'))


@chapter(23,'握姿与动作','沿笔轴移动，哪个方向更好取决于动作','起点　·　grip_direction.csv、grip_time.csv、grip_effects.csv、independent_tests.csv','grip_direction grip_time grip_effects independent_tests')
def grip_directions():
    q=T('grip_direction')
    f=T('grip_time')
    v=Canvas(230,'同一方向的起始偏移在保持段和转动中改变相对优势')
    v.legend(410,12,[('沿轴负向',C),('沿轴正向',B)],125)
    v.text(0,12,'重置后前 6 秒　·　仍在任务中的比例',INK,13,True)
    for j,m in enumerate([45,52]):
        left=40+j*342
        v.text(left,39,f'偏移 ±{m} mm',INK,12.5,True)
        p=Panel(v,(left,58,284,141),list(range(7)),yticks=[0,.25,.5,.75,1],band=(0,.98))
        subtab=f[(f.seed==10139)&(f.offset_mm==m)].sort_values('elapsed_ms')
        for key,color in [('minus',C),('plus',B)]:
            p.series(zip(subtab.elapsed_ms/1000,subtab[key]/subtab.n),color,r=0,weight=1.85)
    def z(seed,mm,clip=0):return row(q,seed=seed,offset_mm=mm,clip=clip)
    t=[]
    for c in CLIPS:
        a=z(10021,45,c);b=z(10139,45,c);d=z(10139,52,c)
        t.append([f'{c:03d}',f'{n(a.minus_success)} / {n(a.plus_success)}',
            n(b.minus_success),n(b.plus_success),points(b.delta),n(d.minus_success),n(d.plus_success),points(d.delta)])
    x=z(10139,45); y=z(10139,52)
    assert x.minus_success==449 and x.plus_success==342 and x.only_plus==150
    assert x.minus_first1s_motion_fail==57 and x.plus_first1s_motion_fail==15
    assert y.minus_first100ms_fail==0 and y.plus_first100ms_fail==77
    return (lead('负向偏移 45 mm 时，整段多完成 107/640 次。但在转动刚满一秒时，负向反而多失败了 42 次。只看开局，或只看一种动作，都可能得出相反判断。')
       +panel(v.finish('grip-direction'),'C 组，独立种子 10139，每条线的分母始终为 640。横轴为重置后的秒数，色带为 0.98 秒起始保持。±45 mm 时，转动满一秒分别已有 57 与 15 次失败。')
       +label('每段完成数　·　负向减正向的完成率差用百分点表示')
       +table('动作|初筛 ±45 负 / 正|−45|+45|差值|−52|+52|差值',t,'tight',mark=[0,3])
       +sub('初筛每格 32 次，复核每格 64 次。单位 mm，符号按各段首帧笔的有向长轴。统计中保留了起始保持失败。逐段和时段拆分为探索性分析。')
       +para('±45 mm 时，共 257 次仅负向完成，150 次仅正向完成。001 的负向完成数为零，正向为 62。005 在负向全部完成，正向全部失败。两种相反的模式都已在独立初筛中出现。')
       +note('±52 mm 更接近 55 mm 的官方位置上限。正向前 100 ms 失败 77 次，负向为 0。缩至 ±45 mm 后两向前 100 ms 均无失败，最终不对称仍然存在。不能把平均方向差全部归给开局就越界。'))

@chapter(47,'重置复核','把四种控制放到相同的记录起点','复核　·　reset_check.md、reset_inputs.csv、reset_pairs.csv、reset_prior.csv、strict_effects.csv、strict_rates.csv','strict_effects strict_rates reset_pairs')
def reset_page():
    s=T('strict_effects')
    r=T('strict_rates')
    z=T('reset_pairs')
    prior=T('reset_prior')
    x=row(prior,mass=35,seed=10139,contrast='C-B')
    y=row(prior,mass=35,seed=10131,contrast='C-B')
    assert x.identical_start and not y.identical_start and len(s)==8
    mass_pairs=z[(z.scope=='mass')&(z.seed!=20771)]
    assert len(mass_pairs)==102 and mass_pairs.array_equal.all()
    assert row(z,job='v10139_delay30',arm='B',ref_job='v10139_delay30',ref_arm='C').array_equal
    assert row(z,job='branch18541_pulse12',arm='L',ref_job='branch18541_pulse12',ref_arm='S').array_equal
    assert not row(z,job='onset18541_pulse12',arm='G30',ref_job='branch18541_pulse12',ref_arm='S').array_equal
    strict=z[(z.seed==20771)&(z.arm!='R')&(z.ref_arm!='R')]
    assert len(strict)==16 and strict.array_equal.all()
    assert r[r.arm!='R'].same_as_A.all()
    def total(m,g):
        return n(row(r,mass=m,arm=g).success)
    tab=[[m,*(total(m,g) for g in 'ABCMR')] for m in (35,150)]
    comp=[]
    for m in (35,150):
        for key in ('B-A','C-B','C-M','M-B'):
            u=row(s,mass=m,contrast=key)
            comp.append((m,key.replace('-',' − '),f'{u.better} / {u.worse}',points(u["diff"],2),
                    ci(u,'family_lo','family_hi',n=3) if not u.degenerate else '单点，见下'))
    assert round(row(s,mass=35,contrast='C-M')['diff']*100,2)==21.41
    motions=T('strict_clips').query('mass==35').pivot(index='clip',columns='arm',values='success')
    assert (motions.C>motions.M).all() and (motions.M>motions.B).sum()==6
    gain=row(s,mass=35,contrast='M-B')
    text='区间下限高于零。' if gain.family_lo>0 else '未确认原批次中的优势。' if gain.family_hi>=0 else '方向与上次相反。'
    zero=100*(-math.expm1(math.log(.05/8)/640))
    return (lead('最初 294 个设置均通过事先设置的容差。进一步按字节比较，发现同进程首次与后续重置的笔位姿存在浮点差异。新批次把四个主要对照都排在首次重置之后，逐项验证保存的初始值。')
       +label('原有证据对重置顺序有多敏感')
       +para('手部、笔速度和传感偏置相同。笔中心单坐标差最大约 '+val(z.pos_max_m.max()*1e6,4)+' μm，四元数分量差至多 1.2 × 10⁻⁷。质量确认的两批中，同一控制组跨质量的 102 对输入全部相同。')
       +para('35 g 时 10131 先运行 C，A 和 B 起点逐字节相同，C−B 为 '+points(y["diff"],2)+' 点。10139 先运行 A，B 和 C 起点逐字节相同，C−B 为 '+points(x["diff"],2)+' 点。设备和种子也变了，不能把二者差值归因于运行顺序。')
       +label('独立复核　·　种子 20771，每格 640 次，单列计分')
       +table('质量 g|A 参考|B 固定|C 在线|M 均值|R 另选',tab,'tight')
       +sub('均先跑 R。35 g 余下顺序 C、A、B、M，150 g 顺序 M、B、A、C。四组的 64 维初态、163 维观测和掌系笔姿在两档全部逐字节相同。R 仅作描述，模拟器未导出的缓存未核对。')
       +table('质量 g|对比|仅左 / 仅右成功|配对差（点）|八项校正区间',comp,'tight',mark=[1,5])
       +sub('每项按动作对完整世界配对重采样 50,000 次。若两侧成败全相同，区间退化。在二项参照下，此时不一致率的八项校正单侧上界为 '+val(zero,2)+'%。')
       +note('35 g 时，M 相对 B 为 '+points(gain["diff"],2)+' 点，'+text+'分动作看，M 在六段高于 B，C 在十段都高于 M。150 g 时，两种固定回放都失效。两档的初始数组和成败见 strict_records.npz。')
       +label('另两项闭环检验的起点')
       +para('600 ms 相机延迟时，B 与 C 起点逐字节相同。12 倍脉冲下，20 ms 接管与持续回放的起点也相同。无冲击对照有重置尾差，但两组均完成 611/611。推迟到 600 ms 才接管的受力分支有尾差，单个世界的差异仍可能受数值分叉影响。'))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=ROOT)
    ap.add_argument('--tables',type=Path)
    ap.add_argument('--prior',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--draft',action='store_true')
    a=ap.parse_args()
    t=a.tables or a.data/'tables'
    build(a.data,t,a.prior or a.data/'prior',a.out or t/'study.html',a.draft)



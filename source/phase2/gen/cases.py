"""Encode measured matched worlds for the offline 3D viewer. No physical resimulation."""
from pathlib import Path
import json,argparse
import numpy as np
from design import ROOT,CLIPS,LENS
from collect import npz,read,csv
from build_replay import shape,quantize,fk,rotate,unit
from floor_geometry import clearance,vertical,MOUNT,LIFT
from stats import IDS,contrast
import pandas as pd

# Every presented stroke is the first row of its clip. Clips show particular failures
# selected after observing the results, not an unbiased draw of outcomes.
def selections():
    base='s10021_base'
    def c(key,title,arm='C'): return key,arm,title
    yield ('长笔与桌面',5,'gap',1,'三组均运行实时策略。后两组长度相同，只有安装高度相差 25 厘米。观察触发地面判据时手指是否仍与笔接触。',
          [c(base,'230 mm'),c('s10021_length410','410 mm'),c('lift10021_length410','410 mm · 抬高')])
    yield ('质量外推',9,'tilt',2,'相同的闭环策略分别控制三种均质圆柱。重笔越过误差阈值后，画面停在它的首个终止帧。',
           [c(base,'35 g'),c('s10021_mass150','150 g'),c('s10021_mass350','350 g')])
    yield ('固定回放与反馈',1,'tilt',1,'150 克笔，依次为零残差、标准条件成功预录、实时策略。三组均保留低层关节伺服。',
           [c('s10131_mass150','A · 零残差','A'),c('s10131_mass150','B · 固定回放','B'),c('s10131_mass150','C · 实时策略')])
    yield ('粗笔与握姿',4,'pos',1,'三组均运行实时策略。第 3 组使用无初始穿透的握姿，关节目标与笔的初始位姿不变。画面为显示网格，不能用来判定穿透深度。',
           [c(base,'16 mm'),c('s10021_diameter24','24 mm'),c('clear10021_diameter24','24 mm · 改握姿')])
    yield ('非常长的笔',7,'gap',1,'三组均运行实时策略。地面约束与笔中心跌落共用一个官方标志。这里可以检查抬高安装座后是否仍发生触桌。',
           [c(base,'230 mm'),c('s10021_length550','550 mm'),c('lift10021_length550','550 mm · 抬高')])
    yield ('移除实时观测',2,'pos',1,'150 克笔。第 1 组用实时观测。第 2 组回放同一世界 35 克时的整条动作。第 3 组只替换网络收到的笔观测，其余输入保持在线。',
           [c('s10131_mass150','实时闭环'),c('y10131_mass150','整条回放','S'),c('y10131_mass150','替换笔观测','Y')])
    yield ('视觉延迟',5,'tilt',2,'每组采用同一实时策略，仅改变视觉读出延迟。三组保留同一串突发丢帧，实际图像年龄可能高于标称值。',
           [c(base,'20 ms'),c('s10021_delay5','100 ms'),c('s10021_delay30','600 ms')])
    yield ('轴向质心',2,'pos',2,'同一实时策略下只改变轴向质心，端部色带只用于区分笔的朝向。',
           [c('s10021_comm90','−90 mm'),c(base,'居中'),c('s10021_com90','+90 mm')])
    yield ('时间重排',2,'tilt',0,'相同的变速参考，速度倍率 0.6 至 1.4。第 1 组按原时间回放，第 2 组按新时钟重采样相同原始残差，第 3 组依靠实时策略。',
           [c('clockP40_10021_base','B · 原时钟','B'),c('clockP40_10021_base','T · 对齐相位','T'),c('clockP40_10021_base','C · 实时策略')])

    yield ('自重与转动惯量',9,'pos',0,'笔质量均为 350 克。第 2 组只把横向惯量降至 35 克均质笔的水平。第 3 组只用竖直向上的恒力抵消部分重量，净载荷相当于 35 克。三组都用实时策略。',
           [c('s10131_mass350','原始 350 g'),c('splitM350W350I35L230_10131_mass350','减小惯量'),c('splitM350W35I350L230_10131_mass350','减轻载荷')])
    yield ('相机中的笔',5,'tilt',1,'三组画面显示真实仿真状态，相机只获得虚拟笔的信号。第 1 组拍摄静止首帧，后两组拍摄沿参考运动的笔。后两组只改变读取延迟。手部反馈始终在线。',
           [c('ghost1_10139_mass35','静止 · 20 ms','V'),c('ghost1_10139_mass35','参考 · 20 ms','U'),c('ghost30_10139_mass35','参考 · 600 ms','U')])
    yield ('外力冲击',6,'pos',2,'每组实时控制。后两组施力方向和时刻相同，标注为峰值相对自重的倍数。曲线金色区间标明 300 毫秒衰减脉冲，画面停在各自结束帧。',
           [c(base,'无外力'),c('s10021_pulse12','12 倍脉冲'),c('s10021_pulse30','30 倍脉冲')])
    yield ('摩擦的两端',1,'tilt',2,'只改变手部硅胶接触面的滑动摩擦系数。对比位置误差与笔轴夹角，观察不同的终止原因。三组都用实时策略。',
           [c('s10021_mu0p05','低摩擦 0.05'),c(base,'标称 0.503'),c('s10021_mu2','高摩擦 2.0')])

    rev='turnReverse_19051_base'
    yield ('折返指令',4,'tilt',2,'三种控制在同一折返参考上运行。金色竖线是分岔时刻。1 继续回放旧时钟，2 按相位重排，3 用实时策略。三种方法都未完成这组折返任务。',
           [c(rev,'B · 原时钟','B'),c(rev,'T · 对齐相位','T'),c(rev,'C · 实时策略')])
    yield ('转向和停留',2,'tilt',2,'金色竖线前的参考一致。三组均运行实时策略。经过中点后分别停留、继续、沿来路返回。青色参考按每组真实目标单独绘制。',
           [c('paceP0_19061_base','保持中点'),c('paceP100_19061_base','继续正向'),c('paceN100_19061_base','中点折返')])
    yield ('短距离返回',4,'tilt',0,'三组均为反向，速度降低的同时行程缩短。请比较各组走过相同参考距离时的误差，不能把更高的整段完成率都归因于放慢速度。',
           [c('paceN100_19061_base','全速折返'),c('paceN50_19061_base','半速折返'),c('paceN25_19061_base','四分之一速')])
    yield ('四分之一速',6,'tilt',2,'金色竖线前的参考一致。三组均运行实时策略。1 全速折返，2 和 3 在中点后以四分之一速正向、反向运动。减速也同时缩短了行程。',
           [c('paceN100_19061_base','全速折返'),c('paceP25_19061_base','慢速正向'),c('paceN25_19061_base','慢速折返')])

    for number,note,watch in [
        (1,'动作 001 的第 0 行在 −45 mm 时失败，在 +45 mm 时完成。与动作 005 的例子对照。',2),
        (5,'动作 005 在 −45 mm 时完成，+45 mm 在转动中失败。第一组 +52 mm 在保持期间就失败。',0)]:
        yield ('沿轴移动 · '+str(number).zfill(3),number,'pos',watch,
               '三组只改变起始笔位置。第 3 组减第 2 组对应报告中的负向减正向。'+note,
               [c('ind10139_slide52','+52 mm'),c('ind10139_slide45','+45 mm'),c('ind10139_slidem45','−45 mm')])
    for n,clip,metric,focus,title,note in [
        (5,6,'tilt',1,'轻笔与笔视觉','换掉笔视觉后中途失败，换掉手部输入仍可完成。'),
        (150,5,'tilt',2,'重笔与手部反馈','换掉手部输入后失败，换掉笔视觉仍可完成。'),
        (5,4,'tilt',2,'轻笔的反例','在本例中，换掉手部输入后失败，换掉笔视觉仍可完成。轻笔总体成绩的次序不适用于每个动作。')]:
        job='channel18541_mass'+str(n)
        yield (title,clip,metric,focus,str(n)+' 克笔。用同一世界 35 克时的观测替换一路输入，其他输入在线。第 3 组减第 2 组是 X−Y，未扣去标称差。'+note,
               [c(job,'C · 完整策略'),c(job,'Y · 替换笔视觉','Y'),c(job,'X · 替换手部','X')])

def pack(root,mesh,links,z,jid,arm,title):
    p=root/'runs'/jid
    meta=read(p/'meta.json')
    n=meta['per_clip']
    w=npz(p/'worlds.npz');d=npz(p/(arm+'_trials.npz'))
    c=CLIPS.index(z)
    row=c*n
    u=npz(p/(arm+'_trace.npz'))
    ex=int(np.flatnonzero(u['world']==row)[0]);end=int(u['last'][ex]);sl=slice(0,end+1)
    assert d['last_tick'][row]==end
    a=u['after'][sl,ex].astype('d')
    poses=fk(mesh,meta['joint_names'],a[:,:22],links)
    pen=a[:,44:51]
    ref=npz(p/'reference.npz')['pen_pose'][:LENS[c]+49,c].astype('d')
    e=np.linalg.norm(pen[:,:3]-ref[sl,:3],axis=-1)*100.
    x=rotate(unit(pen[:,3:]),np.array([1.,0.,0.]))
    y=rotate(unit(ref[sl,3:]),np.array([1.,0.,0.]))
    tilt=np.degrees(np.arccos(np.clip((x*y).sum(-1),-1.,1.)))
    assert abs(d['end_pos'][row]-e[-1])<.001
    assert abs(d['end_tilt'][row]-tilt[-1])<.1
    assert abs(d['avg_pos_cm'][row]-e.mean())<.001
    assert abs(d['avg_tilt_deg'][row]-tilt.mean())<.08
    length=float(w['length_mm'][row]);diameter=float(w['diameter_mm'][row]);lift=LIFT if jid.startswith('lift') else 0
    bottom=clearance(pen,length,lift,diameter/2)
    zvalue=vertical(pen)[0]-MOUNT[2]
    flags=[]
    if d['pen_pos_limit'][row]:flags.append('位置越界')
    if d['pen_tilt_limit'][row]:flags.append('倾角越界')
    if d['dropped'][row]:flags.append('地面判据' if zvalue[-1]>-.0699 else '掉笔')
    if d['unstable'][row]:flags.append('数值异常')
    if d['time_out'][row]:flags.append('超时')
    success=bool(d['success'][row])
    assert success==bool(not flags)
    population=[]
    for k in (slice(row,row+n),slice(None)):
        population.append(dict(n=len(d['success'][k]),success=int(d['success'][k].sum()),
                               survival=float(d['survival'][k].mean())))
    data=dict(title=title,source=jid,controller=arm,stop=end,success=success,reason='、'.join(flags) or '完整通过',
        length=length,diameter=diameter,mass=float(w['mass_g'][row]),lift=lift,
        gap=np.rint(bottom*100).astype(int).tolist(),
        contacts=u['contact'][sl,ex].sum(axis=-1).astype(int).tolist(),
        age=(u['age'][sl,ex]*20).astype(int).tolist(),pos=np.rint(e*1000).astype(int).tolist(),
        tilt=np.rint(tilt*100).astype(int).tolist(),population=population,
        eff=np.rint(u['eff'][sl,ex].astype('d')*10000).astype(int).ravel().tolist(),
        poses=quantize(np.concatenate([poses,pen[:,None]],axis=1)))
    return data,ref,meta,d

def build(root,out,mesh_file,license_file,partial=False):
    mesh=npz(mesh_file)
    links=sorted(set(mesh['links'].tolist()))
    shapes=[shape(mesh[f'v{i}'],mesh[f'f{i}'],links.index(link),rubber)
                for i,(link,rubber) in enumerate(zip(mesh['links'],mesh['rubber']))]
    cases=[];rows=[]
    for category,z,metric,focus,comment,tasks in selections():
        if partial and any(not (root/'runs'/t[0]/'complete.json').is_file() for t in tasks): continue
        arms={};states={};r0=None
        fork=49+LENS[CLIPS.index(z)]//2 if tasks[0][0].startswith(('pace','turn')) else None
        for g,task in zip('ABC',tasks):
            d,ref,m,t=pack(root,mesh,links,z,*task)
            if r0 is not None:
                assert m['seed']==seed and m['per_clip']==n
                if not np.array_equal(r0,ref):
                    assert fork and task[0].startswith('pace') and np.array_equal(r0[:fork+1],ref[:fork+1])
                    d['own_ref']=quantize(ref[:,None])
            seed,n=m['seed'],m['per_clip']
            if r0 is None:r0=ref
            arms[g]=d;states[g]=t['success']
            rows.append(dict(category=category,clip=z,seed=seed,row=0,panel='ABC'.index(g)+1,job=task[0],arm=task[1],
                             end_frame=d['stop']-49,reason=d['reason'],success=d['success']))
        index=pd.MultiIndex.from_arrays([np.full(n*10,seed),np.repeat(CLIPS,n),np.tile(np.arange(n),10)],names=IDS)
        q=pd.DataFrame(states,index=index)
        c=q.index.get_level_values('clip')==z
        pairs=[contrast(a.C,a.B) for a in (q.loc[c],q)]
        t=arms['ABC'[focus]]['stop']
        if arms['ABC'[focus]]['success']:
            t=min(v['stop'] for v in arms.values())
        pulse=[]
        for job,g,_ in tasks:
            f=root/'runs'/job/'pulse.npz'
            if f.exists():pulse.append(int(npz(f)['onset_tick'][n*CLIPS.index(z)]))
        assert not pulse or len(set(pulse))==1
        cases.append(dict(fork=fork,onset=pulse[0] if pulse else None,c='%03d'%z,title=category,seed=seed,id=n*CLIPS.index(z),
                     length=max(x['length'] for x in arms.values()),frames=len(r0),ref=quantize(r0[:,None]),
                     arms=arms,focus=t,comment=comment,preferred=metric,pairs=pairs))
    _,_,up=vertical(np.asarray([0.,0.,0.,0.,0.,0.,1.]))
    blob=dict(shapes=shapes,n=len(links),cases=cases,joints=m['joint_names'],up=up.tolist(),palm=MOUNT[2])
    body=Path(__file__).with_name('cases_template.html').read_text()
    body=body.replace('##METRICS##',Path(__file__).with_name('case_metrics.js').read_text())
    data=json.dumps(blob,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    assert body.count('##DATA##')==1
    body=body.replace('##DATA##',data).replace('##LICENSE##',license_file.read_text())
    out.write_text(body)
    csv(out.with_suffix('.csv'),rows)
    print('Cases',len(cases),out.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--mesh',type=Path)
    p.add_argument('--license',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'Dex5s-OOD-cases.html')
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    build(a.data,a.out,a.mesh or a.data/'meta/hand.npz',a.license or a.data/'meta/UNITREE-LICENSE',a.partial)


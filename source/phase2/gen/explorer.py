"""Write the self-contained offline scientific curve explorer."""
from pathlib import Path
import json,argparse
import pandas as pd
import numpy as np
from design import ROOT,CLIPS,NOMINAL,LIMITS
from stats import FACTOR_ORDER

TITLES=dict(mass='质量',diameter='直径',length='长度',com='轴向质心',
            mu='滑动摩擦',slide='初始笔位',thumb='初始拇指角',delay='观测延迟',pulse='外部扰动')
AXES=dict(mass='质量（g）',diameter='直径（mm）',length='长度（mm）',com='质心偏移（mm）',
            mu='硅胶滑动摩擦系数',slide='沿笔轴初始偏移（mm）',thumb='初始拇指滚转偏移（°）',
            delay='固定视觉延迟（ms）',pulse='峰值线力（笔重的倍数）')
UNITS=dict(mass=' g',diameter=' mm',length=' mm',com=' mm',mu='',slide=' mm',thumb='°',delay=' ms',pulse=' 倍')
NOTES=dict(
 mass='训练配置为 20–75 g。质量变化时按同一均质圆柱同步更新转动惯量。两组确认样本和初筛样本独立。',
 diameter='训练直径为 14.5–18.5 mm。沿用固定首帧，粗笔起点可与手指相交。报告另列无穿透起点的复核。',
 length='训练长度为 195–255 mm。默认手掌离桌面约 95 mm，长笔可能触桌。报告另列抬高安装座的对照。',
 com='沿笔局部 X 轴移动质心，训练配置为 ±35 mm。几何中心和外形不变，质心惯量沿用模拟器设置。',
 mu='仅改 21 个硅胶碰撞几何的滑动系数。训练在 0.3–0.7 间有 64 个格点，金属系数固定约 0.202。',
 slide='相对每段首帧只沿笔轴平移，正负号以笔的局部 X 轴为准。参考重置范围至 ±20 mm，合成扩展至 ±35 mm，并经过几何筛选。',
 thumb='只改变初始拇指滚转关节，笔和整段参考不动。标记区间是 27 个训练锚点的实测跨度，不能当成独立均匀随机化范围。',
 delay='只改相机固定读出延迟。训练配置为 20 ms，仍叠加突发丢帧。横轴表示固定部分，实际图像年龄可能更长。',
 pulse='每回合只施加一次随机方向、持续 300 ms 的衰减线力。训练峰值范围为 1–2 倍笔重，完整训练还含力矩等扰动。曲线包含受力前已失败的世界。')
STUDIES=dict(confirm='质量确认',verification='独立复核',pilot='初筛')
DOMAIN=dict(ID='训练范围内',OOD_high='高于训练范围',OOD_low='低于训练范围',
            extended_start='合成扩展范围',inside_measured_span='落在锚点跨度内',
            beyond_measured_span='超出锚点跨度',fixed_delay_shift='固定延迟偏移',
            sham='不施力',inside_bounds='范围内的非格点')
SCORES=['n','success','rate','wilson_lo','wilson_hi','survival','hold_fail','position','tilt',
        'drop','simultaneous','unstable','ground_certified','drop_with_gap','fail_never_air']
PAIRS=['n','diff','lo','hi','better','worse','equal','degenerate']

def subset(row,keys):
    return {k:(bool(row[k]) if isinstance(row[k],(bool,np.bool_)) else
               int(row[k]) if isinstance(row[k],(np.integer,int)) else round(float(row[k]),7)) for k in keys}

def bundle(folder):
    by_k={}
    for study in STUDIES:
        path=folder/(study+'_curves.csv')
        if not path.exists(): continue
        cards={}
        for extra in ('','clip_'):
            data=pd.read_csv(folder/(study+('_clips.csv' if extra else '_curves.csv')))
            paired=pd.read_csv(folder/(study+'_'+extra+'pairs.csv'))
            def get(r):
                f=str(r['factor']);val=float(r['x']);mul=20 if f=='delay' else 1
                v=cards.setdefault(f,{}).setdefault(val,dict(x=round(val*mul,8),
                    domain=DOMAIN[r['domain']],base=bool(r['baseline']),cohorts={}))
                c=str(int(r['clip'])) if extra else 'all'
                return v['cohorts'].setdefault(c,{})
            for r in data.to_dict('records'): get(r)[r['arm']]=subset(r,SCORES)
            for r in paired.to_dict('records'):
                if r['contrast']!='C-A': get(r)[r['contrast']]=subset(r,PAIRS)
        for f,q in cards.items():
            stream=by_k.setdefault(f,{})
            stream[study]=[q[k] for k in sorted(q)]
            for level in stream[study]:
                assert len(level['cohorts'])==11
                assert all(set(v)=={'A','B','C','C-B','B-A'} for v in level['cohorts'].values())
                for d in level['cohorts'].values():
                    assert abs(d['C']['rate']-d['B']['rate']-d['C-B']['diff'])<1e-6
    meta={}
    factor_order=FACTOR_ORDER[:-2]+['thumb']+FACTOR_ORDER[-2:]
    for k in factor_order:
        if k not in by_k: continue
        band=LIMITS.get(k,(-11.725,4.587))
        if k=='delay':band=(20,20)
        meta[k]=dict(title=TITLES[k],axis=AXES[k],unit=UNITS[k],note=NOTES[k],
                     levels=by_k[k],band=band)
    return dict(metadata=meta,order=CLIPS,study=STUDIES)

def build(folder,path):
    content=bundle(folder)
    import world_export
    content['worlds']=world_export.build(folder,content['metadata'])
    content['tolerance']=world_export.tolerance(folder)
    data=json.dumps(content,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    source=Path(__file__).with_name('explorer.html').read_text()
    for kind in ('js','html','css'):
        code=Path(__file__).with_name('world_panel.'+kind).read_text(encoding='utf8')
        tag='@@WORLD_'+kind.upper()+'@@'
        if kind!='css':code+='\n'+Path(__file__).with_name('score_panel.'+kind).read_text(encoding='utf8')
        assert source.count(tag)==1
        source=source.replace(tag,code)
    assert source.count('@@DATA@@')==1
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(source.replace('@@DATA@@',data),encoding='utf-8')
    print('Explorer',path,path.stat().st_size)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tables',type=Path,nargs='?',default=ROOT/'tables')
    p.add_argument('output',type=Path,nargs='?',default=ROOT/'Dex5s-OOD.html')
    opts=p.parse_args()
    build(opts.tables,opts.output)


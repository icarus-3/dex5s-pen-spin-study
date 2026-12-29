"""Offline validation of the published recipe against both simulation installations."""
from pathlib import Path
import sys,json,hashlib,argparse,shutil
from collect import read,sha,csv,write,CHECKPOINT
from design import ROOT,CLIPS
from features import Actor

UNIT='0f39c6abad551d3d796b335b89b9449cfda1da9d'
LAB='e4df255fc38a2d1faf995774cfc4efbdf3b7936e'
NEWTON='71eeba16a717d4dcf0b9dd7056a7b6f863054dc3'
MJW='55bfdc244254624d61c228d70d4fd4dc0d2d6af60af40c6e8ed16e47315e2ea6'
LIB='src/unitree_dex5s_pen_spin/'
PEN=LIB+'tasks/pen_spin/'
EXTRA={
    'hand/physics/joint_friction.py':'8f0998e42a310ca8c54241b7aee2646826701cc3cf232773d89e5ebe74d45980',
    'hand/sim/assets/dex5s_friction.py':'e605b84a1fe07ef669f0ed27aa47a42573465084297c53c18bd7e4d5d8c2f94a',
    'rl/buffer.py':'f3119926e5ddb492c18564e4160036950b7981d1421dd7f926cecf2e761c3493',
    'hand/parameters.py':'81e8195c67174829d85a57b1781866639d2147c490af882a94c4bd37073635ad',
    'assets/pen.py':'4a66883bbe44ab733611ba5192f01c643addf3daaf3be272f839f86abb7d3de1',
    'tasks/pen_spin/mdp/transitions.py':'2a00a280f1242ff450195a4f086edb7501380e9426fd717331d21639eee1f94c',
    'rl/pen.py':'51dcac3271a09bf450a2aa15b50026d290345fda881b0c1351790249457aed9f'}
FIELDS=[
 ('关节干摩擦','Newton 原生动态关节参数不可用。手部插件用基于速度的 Stribeck 曲线计算当前限值。',LIB+'hand/sim/assets/dex5s_friction.py',34,59),
 ('每步更新','在物理子步写入手部干摩擦上限。',PEN+'dex5s_tracking.py',84,91),
 ('训练入口','质量 20–75 g，直径 14.5–18.5 mm。两者均由 config.json 覆盖环境默认值。','config.json',1,20),
 ('质量、直径','按克与毫米导入到 startup 随机化。',PEN+'training.py',61,70),
 ('名义圆柱','35 g、16 mm、230 mm。',LIB+'assets/pen.py',11,14),
 ('长度与质心','长度 195–255 mm。局部 X ±35 mm，Y、Z 各 ±0.4 mm。',PEN+'config/environment.py',104,145),
 ('接触与训练起点','训练专用接触混合、锚点库和课程。',PEN+'training.py',73,106),
 ('手部滑动摩擦','硅胶 0.3–0.7，金属 0.1–0.3，名义 0.5 和 0.2。','config.json',111,121),
 ('滑动系数离散化','上下界之间的 64 个等距值。',LIB+'hand/physics/contact_materials.py',28,50),
 ('摩擦离散数','默认 64 档。',LIB+'hand/parameters.py',28,35),
 ('旋转阻力','基础扭转 0.005 m，滚动 0.0001 m，尺度 0.5 至 2。',PEN+'dex5s_profile.py',42,44),
 ('扭转分布','默认在 0.0025–0.01 m 对数均匀抽样。训练模式以独立随机序列替换 95% 世界，范围 0.0001–0.0006 m。',PEN+'dex5s_profile.py',262,289),
 ('随机握姿','参考起点轴向 ±20 mm，两侧各 ±8 mm，绕轴 ±20°、偏摆 ±6°。合成范围依次为 ±35 mm、±20 mm、±180° 和 ±10°。含几何筛选及课程。','config.json',87,110),
 ('指垫形状','10 块指垫采用 0.97、0.985、1、1.015、1.03 五档网格缩放。',PEN+'dex5s_domain_randomization.py',16,19),
 ('求解器','掌与拇指、其余手指分组随机化接触时间常数、阻尼和阻抗。',PEN+'dex5s_domain_randomization.py',67,93),
 ('手部质量与惯量','质量与惯量尺度各 0.4–1.5，附加惯量尺度 0.75–1.3。',PEN+'dex5s_domain_randomization.py',96,118),
 ('视觉噪声','偏置 ±8 mm、±0.05 rad，抖动 ±2 mm、±0.015 rad。',PEN+'config/policy.py',33,43),
 ('视觉丢帧','固定 1 tick，真实物理仿真丢帧起始 0.05，模型内 rollout 0.03，持续概率 0.78，上限 40 tick。',PEN+'config/policy.py',44,48),
 ('关节观测噪声','位置与速度噪声半宽分别 0.012 和 0.04。',PEN+'config/policy.py',17,18),
 ('外力与力矩','训练时对笔施加峰值 1–2 倍自重线力和角加速度尺度 375 的力矩，还对手指施力。',PEN+'config/environment.py',75,96),
 ('终止阈值','笔中心与参考位置误差和方向误差的终止条件。',PEN+'config/environment.py',214,233),
 ('地面标志','按约束类型识别笔与地面。持续触发或中心低于手掌时置 dropped。',PEN+'dex5s_profile.py',144,201),
 ('地面阈值','连续三步或低于掌心 70 mm。',PEN+'dex5s_tracking.py',80,80),
 ('部署残差','滤波并加在参考关节角上，扣除编码器偏置。',PEN+'mdp/actions.py',84,102),
 ('评测入口','使用 configure_tracking，不加载训练专用起点库和课程。d0 关闭随机外扰及冻结。','evaluate.py',14,46),
 ('十段动作','recipe 只选 pen_spin 分组，发布数据在该目录有十段。','data/recipe.json',1,6),
 ('留出定义','配置中 10% 的 holdout 按回放池环境索引划分，不能识别未见动作。',LIB+'rl/buffer.py',6,15)]
def prepare(root,out,copy_from=None):
    x=read(root/'meta/cloud.json')
    y=read(root/'meta/windowspc.json')
    for k in 'keys checkpoint iteration embedded merged joints tensors source_sha256 ia_lock'.split():
        assert x[k]==y[k],k
    for z in [x,y]:
        assert z['repos']['unitree']['commit']==UNIT and z['repos']['IsaacLab']['commit']==LAB
        assert z['versions']['mujoco-warp']=='3.15.0'
    assert x['keys']==['config','joint_names','iteration','actor_ema']
    assert x['checkpoint']==CHECKPOINT and x['iteration']==16000
    evidence=root/'meta/unitree_source'
    extra=read(root/'meta/source_supplement.json')
    assert extra['commit']==UNIT and extra['site']=='windowspc'
    assert extra['source_sha256']=={LIB+k:v for k,v in EXTRA.items()}
    assert not (extra['source_sha256'].keys() & x['source_sha256'].keys())
    assert len(x['source_sha256'])==36 and len(EXTRA)==7
    rows=[]
    for k,h in sorted({**x['source_sha256'],**extra['source_sha256']}.items()):
        q=evidence/k
        if copy_from is not None:
            assert sha(copy_from/k)==h,k
            q.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(copy_from/k,q)
        assert sha(q)==h,k
        both=k in x['source_sha256']
        rows.append(dict(file=k,sha256=h,commit=UNIT,verified_hosts=2 if both else 1,
              source='cloud.json + windowspc.json' if both else 'source_supplement.json',
              cloud_record=both,wsl_record=True,archived_copy_checked=True))
    full=read(evidence/'config.json')
    assert all(full[k]==v for k,v in x['embedded'].items())
    assert dict(full,**x['embedded'])==x['merged']
    assert full['dex5s_domain_randomization'] and full['dex5s_wm_contact_context']
    assert full['dex5s_start_library_sha256']==sha(evidence/'data/starts.json')
    assert full['pen_mass_range_g']==[20.,75.] and full['pen_diameter_range_mm']==[14.5,18.5]
    assert full['dex5s_low_torsion_fraction']==.95 and full['dex5s_low_torsion_range_m']==[.0001,.0006]
    assert read(evidence/'data/recipe.json')['groups']==['pen_spin']
    files=sorted(p.name for p in (evidence/'data/pen_spin').glob('*.npz'))
    assert files==[f'clip_{i:03d}.npz' for i in CLIPS]
    Actor(root/'actor.npz')
    out.mkdir(exist_ok=True,parents=True)
    csv(out/'provenance.csv',rows)
    csv(out/'config_sources.csv',[dict(key=k,value=json.dumps(v,ensure_ascii=False),embedded=k in x['embedded']) for k,v in full.items()])
    points=[]
    for name,description,filename,first,last in FIELDS:
        source=(evidence/filename).read_text().splitlines()
        assert first<=last<=len(source),(filename,first,last,len(source))
        points.append(dict(field=name,content=description,file=filename,first=first,last=last,
            url='https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/'+UNIT+'/'+filename+'#L%d-L%d'%(first,last)))
    csv(out/'domain.csv',points)
    write(out/'pinned.json',dict(unitree=UNIT,isaaclab=LAB,newton=NEWTON,checkpoint=CHECKPOINT,
          step=x['iteration'],embedded_fields=len(x['embedded']),recipe_fields=len(full),motions=files,
          solver_path='mujoco_warp/_src/collision_core.py',solver_sha256=MJW))
    return len(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'tables')
    p.add_argument('--copy-from',type=Path)
    a=p.parse_args()
    print(prepare(a.data,a.out,a.copy_from),'source files verified')


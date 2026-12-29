"""Non-sensitive software and checkpoint inventory. No simulator, internet or training."""
from pathlib import Path
import argparse,sys,subprocess,json,platform,hashlib
from importlib import metadata
import torch
from design import ROOT
from export_net import SHA,CHECKPOINT_SHA,KEYS

UNITREE='0f39c6abad551d3d796b335b89b9449cfda1da9d'
LAB='e4df255fc38a2d1faf995774cfc4efbdf3b7936e'
BASE=ROOT/'unitree'
S='src/unitree_dex5s_pen_spin/'
T=S+'tasks/pen_spin/'
SOURCES=['evaluate.py','data/recipe.json','data/starts.json','config.json','requirements.txt',
           S+'rl/policy.py',S+'rl/runner.py',S+'rl/networks.py',S+'hand/physics/contact_materials.py',
           *[T+s+'.py' for s in ('training','config/environment','config/policy','config/constants',
           'dex5s_starts','dex5s_tracking','dex5s_profile','dex5s_domain_randomization',
           'mdp/commands','mdp/events','mdp/pose_tracker','mdp/observations','mdp/terminations',
           'mdp/actions','mdp/curriculum','mdp/pulses','mdp/metrics')]]

def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()

def inventory():
    files=SOURCES+[str(p.relative_to(BASE)) for p in sorted((BASE/'data/pen_spin').glob('clip_*.npz'))]
    path=BASE/'checkpoints/ref_model.pt'
    assert sha(path)==CHECKPOINT_SHA
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    rec=json.loads((BASE/'config.json').read_text())
    assert sorted(ckpt)==sorted(['actor_ema','joint_names','iteration','config'])
    assert ckpt['iteration']==16000 and list(ckpt['actor_ema'])==KEYS
    assert all(rec[k]==v for k,v in ckpt['config'].items())
    assert len(ckpt['config'])==10
    assert sha(BASE/'data/starts.json')==rec['dex5s_start_library_sha256']
    cfg={**rec,**ckpt['config']}
    packages={}
    for name in ('torch','mujoco','mujoco-warp','warp-lang','newton','isaaclab','isaaclab-newton',
                 'usd-core','numpy','scipy','cloudpickle','rich','viser','tensorboard','wandb'):
        try: packages[name]=metadata.version(name)
        except metadata.PackageNotFoundError: packages[name]=None
    repos={}
    for name,commit in [('unitree',UNITREE),('IsaacLab',LAB)]:
        d=ROOT/name
        if (d/'.git').exists():
            current=subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()
            assert current==commit
            changed=subprocess.check_output(['git','-C',str(d),'status','--porcelain','--untracked-files=no'],text=True)
            repos[name]=dict(commit=commit,checkout=True,tracked_changes=len(changed.splitlines()))
        else: repos[name]=dict(commit=commit,checkout=False)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total',
                                  '--format=csv,noheader'],text=True).splitlines()
    a=ckpt['actor_ema']
    assert a['net.0.weight'].shape==(512,163)
    assert a['net.6.weight'].shape==(22,128)
    return dict(repos=repos,checkpoint=CHECKPOINT_SHA,iteration=ckpt['iteration'],keys=list(ckpt),
        embedded=ckpt['config'],recipe_file='config.json',merged=cfg,joints=list(ckpt['joint_names']),
        tensors={k:list(x.shape) for k,x in a.items()},versions=packages,python=platform.python_version(),
        os=platform.system(),kernel=platform.release(),cuda=torch.version.cuda,gpus=gpu,
        source_sha256={k:sha(BASE/k) for k in files},ia_lock=sha(ROOT/'IsaacLab/uv.lock'))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    record=inventory()
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
    print(record['repos'],record['versions'],record['gpus'])


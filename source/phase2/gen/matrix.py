"""Finite, restartable study matrix. A row is one independent simulator launch."""
import argparse,os,subprocess,sys,time,json
from pathlib import Path
from design import ROOT,NOMINAL


def cell(seed,factor,value,n,arms='C B A',*,tag=None,background='nominal',traces=1,
         probe=False,series=False,yoke=None,save=False,epa=64):
    suffix=f'{factor}{value:g}'.replace('-','m').replace('.','p') if factor!='base' else 'base'
    name=(tag or 's')+str(seed)+'_'+suffix
    p=["--seed",str(seed),"--per-clip",str(n),"--factor",factor,"--level",str(value),
       "--background",background,"--traces",str(traces),"--epa",str(epa),"--groups",*arms.split()]
    if probe: p+=['--probe']
    if series: p+=['--series']
    if save: p+=['--keepfactual']
    if yoke: p+=['--yoked',yoke]
    return name,p


def plan(stage):
    if stage=='mass':
        yield cell(10021,'base',0,32,probe=True,series=True,save=True)
        for x in (75,150,20,5,350,100,10,225,55):
            yield cell(10021,'mass',x,32,probe=True)
    else:
        from experiments import other
        yield from other(stage)


def pipeline(tasks,root,logs,bank,oldbank):
    root=root.resolve();logs=logs.resolve()
    root.mkdir(exist_ok=True,parents=True);logs.mkdir(parents=True,exist_ok=True)
    for key,opt in tasks:
        out=root/key
        if (out/'complete.json').exists():
            print('EXISTS',key,flush=True)
            continue
        if '--yoked' in opt:
            i=opt.index('--yoked')+1
            src=root/opt[i]
            if not (src/'complete.json').exists(): raise FileNotFoundError(src)
            opt[i]=str(src)
        script='grip.py' if opt[opt.index('--factor')+1]=='thumb' else 'run.py'
        if key.startswith('clear'): script='clearance.py'
        if key.startswith('split'): script='split.py'
        if key.startswith('lift'): script='mount.py'
        if key.startswith('v10139_length'): script='ground_detail.py'
        if key.startswith('shadow17371_'): script='shadow.py'
        if key.startswith('lag'): script='heavy_delay.py'
        if key.startswith('bend'): script='path_shift.py'
        if key.startswith('pace'): script='signed_speed.py'
        if key.startswith('turn'): script='turn.py'
        if key.startswith('branch'): script='prefix.py'
        if key.startswith('onset18541_'): script='onset.py'
        if key.startswith('ghost'): script='dummy_vision.py'
        if key.startswith('clock'): script='retime.py'
        if key.startswith('bg10131'): script='bg.py'
        if key=='bg10131_mass350': script='bg350.py'
        if key.startswith('z10131'): script='previous.py'
        if key in {'s10131_base','s10131_mass20','s10131_mass55','s10131_mass75','s10131_mass5','s10131_mass150'}:
            script='history_capture.py'
        cmd=[sys.executable,'-u',str(ROOT/'gen'/script),'--bank',str(bank.resolve()),
             '--oldbank',str(oldbank.resolve()),'--out',str(out),*opt]
        print('BEGIN',time.strftime('%FT%T%z'),key,flush=True)
        with open(logs/(key+'.log'),'w') as f:
            r=subprocess.run(cmd,cwd=ROOT/'unitree',stdout=f,stderr=subprocess.STDOUT,check=False)
        if r.returncode or not (out/'complete.json').exists():
            print('\n'.join((logs/(key+'.log')).read_text(errors='replace').splitlines()[-35:]),flush=True)
            raise RuntimeError(key)
        m=json.loads((out/'complete.json').read_text())
        print('END',time.strftime('%FT%T%z'),key,
              {k:v['summary']['success'] for k,v in m['arms'].items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--stop',type=int)
    p.add_argument('--show',action='store_true')
    p.add_argument('--keys',nargs='+')
    p.add_argument('--root',type=Path,default=ROOT/'runs')
    p.add_argument('--logs',type=Path,default=ROOT/'logs')
    p.add_argument('--bank',type=Path,default=ROOT/'bank')
    p.add_argument('--oldbank',type=Path,default=ROOT/'results/bank')
    a=p.parse_args()
    rows=list(plan(a.stage))
    if a.keys:
        d=dict(rows); rows=[(key,d[key]) for key in a.keys]
    rows=rows[a.start:a.stop:a.stride]
    if a.show:
        for i,row in enumerate(rows): print(i,*row)
    else: pipeline(rows,a.root,a.logs,a.bank,a.oldbank)


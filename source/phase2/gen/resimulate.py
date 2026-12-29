"""List or replay a finite set of frozen-policy experiments. Output goes to a separate directory."""
import argparse,csv,os,subprocess,sys,json
from pathlib import Path
from matrix import ROOT,plan,pipeline

def grid():
    ref=ROOT/'tables/jobs.csv'
    with ref.open(encoding='utf-8-sig') as f: schedule=list(csv.DictReader(f))
    phases=list(dict.fromkeys(x['stage'] for x in schedule))
    opts={j:(s,v) for s in phases for j,v in plan(s)}
    for row in schedule:
        s,v=opts[row['job']]
        assert s==row['stage'] and v==row['argv'].split(),row['job']
    return opts

def choose(opts,names,stages,all_jobs=False):
    carried={}
    def add(k):
        if k in carried:return
        s,v=opts[k]
        # The phase audits independently check the actual reference against the pilot.
        if k.startswith(('clock','turn','pace','bend')): add('s10021_base')
        if '--yoked' in v:
            req=v[v.index('--yoked')+1]
            add(req)
        carried[k]=v.copy()
    if names:
        for key in names:add(key)
    for s in stages:
        if not any(s==k[0] for k in opts.values()):raise KeyError('Unknown stage '+s)
    for key,(s,v) in opts.items():
        if all_jobs or s in stages:add(key)
    return list(carried.items())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',nargs='+',default=[])
    p.add_argument('--stages',nargs='+',default=[])
    p.add_argument('--all',action='store_true',help='Select all job groups and the old-study bridge')
    p.add_argument('--execute',action='store_true',help='Run the requested list on an available CUDA device')
    p.add_argument('--dest',type=Path,default=ROOT/'resimulation')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Do not disable assertions.')
    opts=grid()
    todo=choose(opts,a.jobs,a.stages,a.all)
    if not todo:
        if a.execute:p.error('Select --jobs, --stages or --all')
        for stage in sorted(set(v[0] for v in opts.values())):
            print(stage,sum(r[0]==stage for r in opts.values()))
        return
    if not a.execute:
        for name,opt in todo: print(name,*opt)
        if a.all:print('cross (earlier-study check)')
        print('Dry run:',len(todo),'settings')
        return
    dest=a.dest.resolve()
    if dest==ROOT or any(dest.is_relative_to(ROOT/n) for n in ('gen','abc','bank','runs','meta','geometry',
             'results','prior','logs','tables','unitree','IsaacLab')):
        raise ValueError('Use an isolated rerun folder.')
    src=ROOT/'unitree'
    assert (src/'evaluate.py').is_file() and (src/'checkpoints/ref_model.pt').is_file()
    import hashlib
    original=src/'checkpoints/ref_model.pt'
    with original.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    assert digest==json.loads((ROOT/'tables/pinned.json').read_text())['checkpoint']
    os.environ['PYTHONPATH']=os.pathsep.join([str(ROOT/'gen'),str(ROOT/'abc'),
          str(src/'src'),str(src),os.environ.get('PYTHONPATH','')]).rstrip(os.pathsep)
    os.environ['PYTHONUNBUFFERED']='1'
    bank=ROOT/'bank'
    old=ROOT/'results/bank'
    runs=dest/'runs';logs=dest/'logs'
    if a.all and not (runs/'cross'/'complete.json').exists():
        logs.mkdir(parents=True,exist_ok=True)
        with (logs/'cross.log').open('w') as file:
            subprocess.run([sys.executable,str(ROOT/'gen/crosscheck.py'),'--bank',str(old),
                 '--out',str(runs/'cross'),'--seed','8123','--per-clip','128','--groups','B','C',
                 '--disturbance','0','--examples','1'],cwd=src,stdout=file,stderr=subprocess.STDOUT,check=True)
    pipeline(todo,runs,logs,bank,old)
    # Directories read by the offline analyser are shared read-only.
    for name in ['actor.npz','bank','geometry','meta','prior','results']:
        place=dest/name
        if not place.exists(): place.symlink_to(ROOT/name,target_is_directory=(ROOT/name).is_dir())
        assert place.resolve()==(ROOT/name).resolve()
    print('Completed',len(todo),'settings in',dest)

if __name__=='__main__':main()


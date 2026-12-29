"""Two finite queues, identical CLI to the 'pace' stage in matrix.py."""
import sys,subprocess
from pathlib import Path
from signed_math import code,SPEEDS
from design import ROOT
from matrix import cell
if __name__=='__main__':
    i=int(sys.argv[1]);assert i in (0,1)
    for v in SPEEDS[i::2]:
        job,cmd=cell(19061,'base',0,64,'C',tag=code(v),traces=2,series=True)
        out=ROOT/'runs'/job
        if (out/'complete.json').is_file():continue
        print('BEGIN',job,flush=True)
        with open(ROOT/'logs'/(job+'.log'),'w') as f:
            subprocess.run([sys.executable,'-u',str(ROOT/'gen/signed_speed.py'),'--bank',str(ROOT/'bank'),
                '--oldbank',str(ROOT/'results/bank'),'--out',str(out),*cmd,'--speed',str(v)],
                cwd=ROOT/'unitree',stdout=f,stderr=subprocess.STDOUT,check=True)
        assert (out/'complete.json').is_file()
        print('END',job,flush=True)


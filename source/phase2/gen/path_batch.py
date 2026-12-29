"""Finite batch launcher equivalent to matrix.py distance."""
import sys,subprocess
from design import ROOT
import path_phase
if __name__=='__main__':
    side=int(sys.argv[1]);assert side in (0,1)
    for job,opt in list(path_phase.settings())[side::2]:
        out=ROOT/'runs'/job
        if (out/'complete.json').is_file():continue
        print('BEGIN',job,flush=True)
        with open(ROOT/'logs'/(job+'.log'),'w') as f:
            subprocess.run([sys.executable,'-u',str(ROOT/'gen/path_shift.py'),'--bank',str(ROOT/'bank'),
                 '--oldbank',str(ROOT/'results/bank'),'--out',str(out),*opt],
                 cwd=ROOT/'unitree',stdout=f,stderr=subprocess.STDOUT,check=True)
        assert (out/'complete.json').is_file()
        print('END',job,flush=True)


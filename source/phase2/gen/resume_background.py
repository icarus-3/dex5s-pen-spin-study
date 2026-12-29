"""Resume the interrupted background batch, using bg350 for this setting only."""
from pathlib import Path
import sys,subprocess
from design import ROOT
from finish import batches
from matrix import pipeline
if __name__=='__main__':
    todo=batches()[0][4]
    key,opt=next((j,o) for j,o in todo if j=='bg10131_mass350')
    dst=ROOT/'runs'/key
    if not (dst/'complete.json').exists():
        print('BEGIN',key,flush=True)
        with (ROOT/'logs'/(key+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-u',str(ROOT/'gen/bg350.py'),'--bank',str(ROOT/'bank'),
                    '--oldbank',str(ROOT/'results/bank'),'--out',str(dst),*opt],cwd=ROOT/'unitree',
                    stdout=log,stderr=subprocess.STDOUT,check=True)
        assert (dst/'complete.json').exists()
        print('END',key,flush=True)
    pipeline(todo,ROOT/'runs',ROOT/'logs',ROOT/'bank',ROOT/'results/bank')

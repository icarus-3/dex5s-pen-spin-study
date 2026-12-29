"""A latency sweep with a second fixed mass. Keep the clock and the camera process identical."""
from pathlib import Path
import argparse,sys
import design,run
from abc_eval import sha,write_json

def main(a,delay):
    assert a.seed==10139 and a.factor=='mass' and a.level==150 and a.groups==['C']
    assert delay in (2,3,5,8,12,20,30) and a.out.name=='lag%d_10139_mass150'%delay
    setup=design.settings
    def heavy(k,x):
        assert k=='mass' and x==150
        return dict(setup(k,x),delay=float(delay))
    design.settings=heavy
    a.out.mkdir(exist_ok=True,parents=True)
    write_json(a.out/'lag.json',dict(delay=delay,mass_g=a.level,script=sha(Path(__file__))))
    run.main(a)

if __name__=='__main__':
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--lag',required=True,type=int)
    extra,rest=p.parse_known_args()
    sys.argv[1:]=rest
    main(run.parse(),extra.lag)


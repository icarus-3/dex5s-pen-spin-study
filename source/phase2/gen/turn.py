"""Reuse the coherent time-change controller on the matched return-path challenge."""
import sys,argparse
from pathlib import Path
import retime,turn_math,retime_support,run
from abc_eval import write_json,sha
if __name__=='__main__':
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--sign',type=int,choices=(-1,1),required=True)
    part,tail=p.parse_known_args()
    sys.argv[1:]=tail
    a=run.parse()
    assert a.out.name==turn_math.code(part.sign)+'19051_base'
    assert a.per_clip==64 and a.seed==19051
    a.out.mkdir(exist_ok=True,parents=True)
    write_json(a.out/'turn.json',dict(turn=sha(Path(__file__)),retime_support=sha(Path(retime_support.__file__))))
    retime.clocks=turn_math
    retime.main(a,part.sign)

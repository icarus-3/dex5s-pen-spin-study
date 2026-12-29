"""Additional C-only controls. Reuse the frame remapping and contact recomputation verbatim."""
from pathlib import Path
import sys,argparse
import retime,signed_math,protocol,run
from abc_eval import sha,write_json
if __name__=='__main__':
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--speed',type=float,choices=signed_math.SPEEDS,required=True)
    opts,tail=p.parse_known_args()
    sys.argv[1:]=tail
    a=run.parse()
    assert a.seed==19061 and a.per_clip==64 and a.groups==['C'] and a.series
    assert a.out.name==signed_math.code(opts.speed)+'19061_base'
    retime.clocks=signed_math
    class Rate(protocol.Protocol):
        def __init__(self,env,ctl,b,actor,point):
            _,series=retime.retime(env,b,opts.speed)
            super().__init__(env,ctl,b,actor,point)
            doc={s:sha(Path(__file__).with_name(s+'.py')) for s in
                 ['retime','retime_support','turn_math','signed_speed','signed_math']}
            write_json(a.out/'pace.json',dict(**doc,speed=opts.speed,summary=series,
                                              contacts=b.motion.reference_contact_signature))
    protocol.Protocol=Rate
    run.main(a)

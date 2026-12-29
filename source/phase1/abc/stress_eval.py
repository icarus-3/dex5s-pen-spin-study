"""Matched perturbation-strength series. No change to the first pulse experiment."""
import sys
from pathlib import Path
import packed_eval
from pulse_eval import PulseStudy
from abc_eval import sha, write_json
import stress_design as plan


class StrengthStudy(PulseStudy):
    def __init__(self,ctl,batch):
        super().__init__(ctl,batch)
        self.baseforce=self.force
        note=dict(groups=plan.ORDER,levels=plan.LEVELS,script=sha(Path(__file__)),
                  design=sha(Path(plan.__file__)),command=sys.argv,
                  protocol=sha(Path(__file__).with_name("stress_protocol.md")))
        write_json(batch.args.out/"series.json",note)

    def start(self,env,group,obs):
        ratio=plan.factor(group)
        assert ratio in (0,1,2,4,8)
        self.force=self.baseforce*ratio
        # Base class only reads this tag to decide whether to enable the pulse.
        # Keep the full unique group name for the action and logging paths.
        tag="O" if group=="O" else group[0]+("1" if ratio>0 else "0")
        super().start(env,tag,obs)
        assert self.enabled==(ratio>0)


if __name__=="__main__":
    args=packed_eval.parser().parse_args()
    assert args.disturbance==0 and args.seed==9209 and args.per_clip==128
    args.groups=list(plan.ORDER)
    args.magnitude=1.5
    packed_eval.launch(args,StrengthStudy)


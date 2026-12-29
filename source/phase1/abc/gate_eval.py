"""Exploratory switches at frame zero. All arms keep PD control.

B    independent reference-specific tape on every tick
C    native live policy on every tick
BC   exactly B's 49 negative frames, live from frame 0
CB   exactly C's own 49 negative frames, B from frame 0
H    B hold, then maintain the filtered residual of frame -1
Z    B hold, then zero raw residual (official low-pass remains)
Lag  B hold, then the same moving tape delayed 100 ms, clamped at frame 0
"""
from pathlib import Path
import sys

import torch

import packed_eval
from abc_eval import digest, save_npz, sha, write_json

HOLD = 49
LAG = 5
ARMS = ("B","C","H","BC","Z","CB","Lag")


class GateStudy:
    def __init__(self, ctl, batch):
        self.batch=batch
        p=batch.args.out
        s=(HOLD,batch.n,22)
        self.start_raw=torch.empty(s, device=batch.gpu)
        self.start_eff=torch.empty_like(self.start_raw)
        self.err_raw=torch.empty(batch.ticks, device=batch.gpu)
        self.err_eff=torch.empty_like(self.err_raw)
        self.after_raw=torch.empty_like(self.err_raw)
        self.after_eff=torch.empty_like(self.err_raw)
        self.fixed=batch.tile(batch.filt[HOLD-1])
        assert self.fixed.abs().max().item() <= .600001
        write_json(p/"gate.json",dict(script=sha(Path(__file__)),args=sys.argv,hold=HOLD,
                                      lag=LAG,groups=list(ARMS)))
        self.active=batch.active.repeat_interleave(batch.reps,dim=1)

    def start(self, env, group, obs):
        self.err_eff.zero_()
        self.err_raw.zero_()
        self.after_raw.zero_()
        self.after_eff.zero_()

    def act(self, env, group, actor, obs, i):
        b=self.batch
        if i < HOLD:
            if group=="C":
                a=actor(obs)
                self.start_raw[i].copy_(a)
            elif group=="CB":
                a=self.start_raw[i]
            else:
                a=b.tile(b.raw[i])
            target=self.start_raw[i] if group in ("C","CB") else b.tile(b.raw[i])
            self.err_raw[i]=(a-target).abs().amax()
            return a
        if group in ("BC","C"):
            return actor(obs)
        if group in ("B","CB"):
            return b.tile(b.raw[i])
        if group=="H":
            return self.fixed*2
        if group=="Z":
            return b.zero
        if group=="Lag":
            return b.tile(b.raw[max(HOLD,i-LAG)])
        raise ValueError(group)

    def after(self, env, group, i, eff):
        b=self.batch
        if i<HOLD:
            if group=="C":
                self.start_eff[i].copy_(eff)
            target=self.start_eff[i] if group in ("C","CB") else b.tile(b.filt[i])
            self.err_eff[i]=(eff-target).abs().amax()
            return
        target=None
        if group=="H":
            target=self.fixed
        if group=="Z":
            target=self.fixed*(.7**(i-HOLD+1))
        if target is not None:
            self.after_eff[i]=((eff-target).abs().amax(-1)*self.active[i]).amax()
        if group in ("B","CB","Z","H","Lag"):
            if group=="Z":
                intended=b.zero
            elif group=="H":
                intended=self.fixed*2
            elif group=="Lag":
                intended=b.tile(b.raw[max(HOLD,i-LAG)])
            else:
                intended=b.tile(b.raw[i])
            applied=env.action_manager.get_term("joint_pos").raw_actions
            self.after_raw[i]=(applied-intended).abs().amax()

    def finish(self, env, group, out):
        if group=="C":
            save_npz(out/"C_hold.npz",raw=self.start_raw,filtered=self.start_eff)
        record=dict(hold_raw_max_error=float(self.err_raw.max()),
                    hold_eff_max_error=float(self.err_eff.max()),
                    moving_raw_max_error=float(self.after_raw.max()) if group not in ("C","BC") else None,
                    moving_eff_max_error=float(self.after_eff.max()) if group in ("Z","H") else None,
                    own_C_sha=digest(self.start_raw) if group in ("C","CB") else None)
        assert record["hold_raw_max_error"]==record["hold_eff_max_error"]==0
        assert record["moving_raw_max_error"] in (0,None)
        if record["moving_eff_max_error"] is not None:
            assert record["moving_eff_max_error"] < 1e-6
        write_json(out/(group+"_gate.json"),record)
        return record


if __name__=="__main__":
    args=packed_eval.parser().parse_args()
    args.groups=list(ARMS)
    packed_eval.launch(args,GateStudy)


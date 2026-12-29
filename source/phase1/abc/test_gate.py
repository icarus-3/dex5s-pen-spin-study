"""Exercise the switch protocol including every negative reference frame on CPU."""
from types import SimpleNamespace as NS
import torch
from gate_eval import GateStudy, HOLD, LAG, ARMS
from packed_eval import ClipBatch
from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.transitions import filtered_residual


def test_gate_controls(tmp_path):
    b=ClipBatch.__new__(ClipBatch)
    b.args=NS(out=tmp_path)
    b.n,b.m,b.reps,b.ticks,b.gpu=6,2,3,82,torch.device("cpu")
    b.raw=torch.randn((b.ticks,b.m,22),generator=torch.Generator().manual_seed(13))
    b.filt=torch.zeros_like(b.raw)
    b.active=torch.ones(b.ticks,b.m,dtype=torch.bool)
    b.zero=torch.zeros(b.n,22)
    def step(x,y):
        return filtered_residual(x,y,.3,.5,(-.6,.6))
    for i in range(b.ticks):
        b.filt[i]=step(b.raw[i],b.filt[i-1])
    q=GateStudy(None,b)
    live=lambda v:v*.7351
    actual={}
    for g in ARMS:
        q.start(None,g,None)
        eff=b.zero
        series=[]
        for i in range(b.ticks):
            obs=torch.arange(132).reshape(6,22)*.02 +i*.001
            if g=="CB": # A different observation cannot change C's recorded prefix.
                obs=obs-1
            a=q.act(None,g,live,obs,i)
            eff=step(a,eff)
            env=NS(action_manager=NS(get_term=lambda k:NS(raw_actions=a)))
            q.after(env,g,i,eff)
            series.append(a.clone())
        actual[g]=torch.stack(series)
        q.finish(None,g,tmp_path)
    assert HOLD==49
    assert LAG==5
    for g in ("Z","H","B","BC","Lag"):
        assert torch.equal(actual[g][:HOLD],actual["B"][:HOLD])
    assert torch.equal(actual["CB"][:HOLD],actual["C"][:HOLD])
    assert torch.equal(actual["CB"][HOLD:],actual["B"][HOLD:])
    assert torch.equal(actual["BC"][HOLD:],actual["C"][HOLD:])
    assert (actual["Z"][HOLD:]==0).all()
    assert (actual["H"][HOLD:]==2*b.tile(b.filt[48])).all()
    assert torch.equal(actual["Lag"][54:],actual["B"][49:-5])
    assert (actual["Lag"][49:54]==actual["B"][49]).all()



def test_mass_override_leaves_original_config(monkeypatch):
    import mass_eval
    cfg={"pen_mass_range_g":[20.,75.],"another_setting":11}
    monkeypatch.setattr(mass_eval,"upstream_evaluation_config",lambda c,args:c)
    for grams in (25.,47.5,70.):
        x=mass_eval.with_mass(cfg,NS(grams=grams))
        assert x["pen_mass_range_g"]==[grams,grams] and x["another_setting"]==11
    assert cfg["pen_mass_range_g"]==[20.,75.]


"""Lightweight checks for multi-clip scheduling, group assignment and pulse timing."""
import numpy as np
import torch
from types import SimpleNamespace as NS
from packed_eval import ClipBatch
from pulse_eval import schedule


def test_interleaved_sources_and_channel_gating():
    b = ClipBatch.__new__(ClipBatch)
    b.m, b.reps, b.n = 2, 3, 6
    b.raw = torch.arange(4*2*22).reshape(4,2,22).float()
    b.joint = torch.arange(4*2*44).reshape(4,2,44).float()
    b.pen = torch.arange(4*2*6).reshape(4,2,6).float()
    b.mean = b.raw * .5
    b.zero = torch.zeros((6,22))
    b.alt = torch.arange(4*2*3*22).reshape(4,2,3,22).float()
    b.alt_index = torch.tensor([[2,0,1],[0,2,1]])
    b.alt_clip = torch.arange(2)[:, None]
    obs = torch.full((6,163), -100.)
    for i in range(4):
        assert b.action("A", None, None, i).abs().sum() == 0
        assert torch.equal(b.action("B", None, None, i), b.raw[i].repeat_interleave(3, 0))
        assert torch.equal(b.action("M", None, None, i), b.mean[i].repeat_interleave(3, 0))
        assert torch.equal(b.action("C", lambda x: x, obs, i), obs)
        x = b.action("P", lambda x:x, obs, i)
        y = b.action("J", lambda x:x, obs, i)
        assert torch.equal(x[:,135:141], b.pen[i].repeat_interleave(3,0))
        assert torch.equal(y[:,91:135], b.joint[i].repeat_interleave(3,0))
        assert torch.equal(x[:,:135], obs[:,:135])
        assert torch.equal(x[:,141:], obs[:,141:])
        assert torch.equal(y[:,135:], obs[:,135:])
        assert torch.equal(y[:,:91], obs[:,:91])
        assert (obs == -100).all()
        alt = b.action("R", None, None, i)
        for j in range(6):
            assert torch.equal(alt[j], b.alt[i, j//3, b.alt_index[j//3,j%3]])


def test_reproducible_pulse_and_timing():
    args = (17, ["a", "b"], [500, 601], 12, 9.81)
    a, b = schedule(*args), schedule(*args)
    assert np.array_equal(a["acceleration"], b["acceleration"])
    for j in range(2):
        h = np.bincount(a["quarter"][j*12:(j+1)*12])
        assert h.tolist() == [0,4,4,4]
    for j in range(24):
        ticks = np.flatnonzero(np.linalg.norm(a["acceleration"][:,j], axis=1))
        assert ticks[0] == a["onset_frame"][j] + 49
        assert ticks.size == 15 and ticks[-1]-ticks[0] == 14
        assert np.isclose(np.linalg.norm(a["acceleration"][ticks[0],j]), 9.81*1.5)
        assert np.all(np.diff(np.linalg.norm(a["acceleration"][ticks,j], axis=1)) < 0)



def test_all_force_labels_and_switches():
    """Exercise the real strength-to-pulse dispatch without a physics backend."""
    from stress_eval import StrengthStudy
    import stress_design
    s=StrengthStudy.__new__(StrengthStudy)
    s._added=True
    s.baseforce=torch.arange(24,dtype=torch.float32).reshape(4,2,3)*.005
    original=s.baseforce.clone()
    seen=set()
    for label in stress_design.ORDER:
        s.start(None,label,None)
        peak=0 if label=="O" else int(label[1:])/10
        seen.add(peak)
        assert s.enabled==(peak>0)
        assert torch.equal(s.force,original*(peak/1.5))
        assert torch.equal(s.baseforce,original)
    assert seen=={0,1.5,3,6,12}


def test_pulse_switch_happens_after_onset_and_only_six_inputs_change(monkeypatch):
    from unitree_dex5s_pen_spin.backend import runtime
    from stress_eval import StrengthStudy
    # Use three different onsets. The actor maps pen, hand and last-action
    # channels to separate outputs, so accidental gating is detectable.
    s=StrengthStudy.__new__(StrengthStudy)
    s.n=3
    s.t=7
    s.onset=torch.tensor([1,2,4])
    s.raw=torch.empty(s.t,s.n,22)
    s.pen_obs=torch.empty(s.t,s.n,6)
    s.force_in_composer=torch.empty(s.t,s.n,3)
    s.prefix_equal=torch.empty(s.t)
    s.enabled=False
    env=NS(scene={"object":object()})
    monkeypatch.setattr(runtime,"external_wrench_w",lambda obj:torch.zeros(s.n,1,6))
    def actor(x):
        return torch.cat([x[:,135:141],x[:,95:103],x[:,-8:]],dim=1)
    for i in range(s.t):
        original=torch.arange(s.n*163).reshape(s.n,163).float()+i
        own=s.act(env,"O",actor,original,i).clone()
        changed=original+1000.
        for label in ("S0","L0","Y0","S15","L60","Y120"):
            actual=s.act(env,label,actor,changed,i)
            want=actor(changed).clone()
            if label.startswith("Y"):
                want[:,:6]=own[:,:6]
            if label.startswith("S"):
                want[:]=own
            want[i<=s.onset]=own[i<=s.onset]
            assert torch.equal(actual,want)
            assert torch.equal(changed,original+1000.)
            assert torch.equal(s.raw[i],own)
            assert s.prefix_equal[i]==0.


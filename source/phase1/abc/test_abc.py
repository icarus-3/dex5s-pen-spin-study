"""Small, deterministic CPU tests for the evaluation harness."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from abc_eval import TERMS, action_for, score, select_tape, load_tape, reset_seed_for


def test_first_endpoint_and_simultaneous_failure():
    f = np.arange(-2, 3)
    flags = np.zeros((len(f), 5, len(TERMS)), bool)
    flags[-1, :, TERMS.index("clip_completed")] = True
    flags[0, 0, TERMS.index("pen_pos_limit")] = True
    flags[3, 1, TERMS.index("pen_tilt_limit")] = True
    flags[4, 2, TERMS.index("dropped")] = True
    flags[2, 3, TERMS.index("unstable")] = True
    timeout, term = flags[:, :, :2].any(-1), flags[:, :, 2:].any(-1)
    ones = np.ones_like(term, dtype="f")
    d = score(f, 3, flags, term, timeout, ones, ones, ones)
    assert d["end_frame"].tolist() == [-2, 1, 2, 0, 2]
    assert d["success"].tolist() == [False, False, False, False, True]
    assert d["unstable"].tolist() == [False, False, False, True, False]
    assert d["hold_failure"].tolist() == [True, False, False, False, False]
    assert np.allclose(d["survival"], [0, 1/3, 2/3, 0, 1])
    assert np.isfinite(d["pos_cm"]).sum(0).tolist() == [1, 4, 5, 3, 5]
    assert np.array_equal(d["rms_resid_rad"], np.ones(5))


def test_A_B_never_query_network_and_B_uses_absolute_tick():
    def forbidden(*args):
        raise AssertionError("live inference is forbidden for A/B")

    src = NS(raw=torch.arange(7 * 22).view(7, 22).float())
    zero = torch.zeros(3, 22)
    for i in range(7):
        a = action_for("A", forbidden, None, i, NS(n=3), src, zero)
        b = action_for("B", forbidden, None, i, NS(n=3), src, zero)
        assert (a == 0).all()
        assert torch.equal(b, src.raw[i].repeat(3, 1))


def test_yoked_sensors_leave_reference_and_action_live():
    obs = torch.arange(2 * 163).view(2, 163).float()
    src = NS(pen_obs=torch.ones(1, 6) * -1, joint_obs=torch.ones(1, 44) * -2)
    for g in ["C", "P", "J", "PJ"]:
        got = action_for(g, lambda x: x, obs, 0, NS(n=2), src, None)
        expected = obs.clone()
        if "P" in g:
            expected[:, 135:141] = -1
        if "J" in g:
            expected[:, 91:135] = -2
        assert torch.equal(got, expected)
        assert (obs >= 0).all()


def test_real_medoid_no_test_leakage_and_timeline(tmp_path):
    t = 6
    x = torch.tensor([-.9, .3, .8, .4])[None, :, None].expand(t, 4, 22).clone()
    r = NS(raw=x, eff=x * .25, targets=x * 2, sensor=torch.zeros(t, 4, 50),
           frames=np.arange(-2, 4), ref=torch.zeros(t, 22), initial=torch.zeros(4, 3),
           data={"success": np.array([True, True, True, False])})
    meta = select_tape("clip_001", r, 999, tmp_path)
    assert meta["row"] == 1
    assert set(meta["alt_rows"]) == {0, 2}
    tape = load_tape(tmp_path, "clip_001", 998, "cpu")
    assert torch.equal(tape.raw, x[:, 1])
    with pytest.raises(AssertionError):
        load_tape(tmp_path, "clip_001", 999, "cpu")
    assert reset_seed_for(42, "clip_001") != reset_seed_for(42, "clip_002")
    assert reset_seed_for(137, "clip_001") != reset_seed_for(42, "clip_001")


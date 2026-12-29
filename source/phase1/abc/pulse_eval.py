"""Matched mid-motion pulse tests using each world's own successful clean plan.

O    live unperturbed rollout for choosing a feasible trajectory in each world.
S0/1 same-world, open-loop plan recorded in O.
L0/1 switch to a live actor after the first pulse tick.
Y0/1 same switch, but the six pen features remain on O's unperturbed stream.
Suffix 0 = sham, 1 = controlled decaying force on the pen only.
"""
import math
import sys

import numpy as np
import torch
import warp as wp

import packed_eval
from abc_eval import as_numpy, digest, save_npz, sha, write_json
from pathlib import Path


def schedule(seed, names, lengths, reps, gravity, magnitude=1.5, width=15):
    """Balanced onset quarters per clip, isotropic world-frame directions."""
    n = reps * len(names)
    t = max(lengths) + 49
    rng = np.random.default_rng([seed, 6729])
    phase = np.concatenate([rng.permutation(reps) % 3 + 1 for _ in names])
    frame = (np.repeat(lengths, reps) * phase) // 4
    tick = frame + 49
    directions = rng.standard_normal((n, 3))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    dticks = np.arange(t)[:, None] - tick[None]
    profile = np.where((dticks >= 0) & (dticks < width),
                       .02 ** (dticks.clip(0, width)/width), 0.)
    accel = profile[:, :, None] * directions[None] * (magnitude * gravity)
    assert (frame > 0).all() and (frame+width < np.repeat(lengths, reps)).all()
    return dict(quarter=phase, onset_frame=frame, onset_tick=tick, direction=directions.astype("f"),
                acceleration=accel.astype("f"), magnitude=magnitude, gravity=gravity, width=width)


class PulseStudy:
    def __init__(self, ctl, batch):
        self.ctl, self.batch = ctl, batch
        self.enabled = False
        self.device = batch.gpu
        self.n = batch.n
        self.t = batch.ticks
        self.raw = torch.empty(self.t, self.n, 22, device=self.device)
        self.eff = torch.empty_like(self.raw)
        self.pen_obs = torch.empty(self.t, self.n, 6, device=self.device)
        sched = schedule(batch.args.seed, batch.names, batch.length, batch.reps,
                         ctl.pen._pen.gravity, batch.args.magnitude)
        self.onset = torch.as_tensor(sched["onset_tick"], device=self.device)
        self.mass = ctl.pen._pen.mass().reshape(self.n, 1)
        self.force = torch.as_tensor(sched["acceleration"], device=self.device) * self.mass
        self.torque = torch.zeros_like(self.force[0])[:, None, :]
        save_npz(batch.args.out/"pulse.npz", **sched, mass_kg=self.mass, force=self.force)
        write_json(batch.args.out/"intervention.json",
                   dict(script=sha(Path(__file__)), sha=digest(self.force), args=sys.argv))
        self.applied = torch.empty_like(self.force)
        self.action_dev = torch.empty(self.t, self.n, device=self.device)
        self.prefix_equal = torch.empty(self.t, device=self.device)
        self.eff_equal = torch.empty_like(self.prefix_equal)
        self.force_in_composer = torch.empty_like(self.force)
        self._added = False

    def start(self, env, group, obs):
        self.enabled = group.endswith("1")
        if not self._added:
            # Read the solver's applied wrench after physics and before next-step events.
            self.actual = wp.to_torch(env._physics_bridge.solver.mjw_data.xfrc_applied)
            self.body = int(env._physics_bridge.wrench_body_ids["object"][0])
            def audit_force():
                self.applied[self.i].copy_(self.actual[:, self.body, :3])
            env.reward_callbacks.append(audit_force)
            self._added = True

    def act(self, env, group, actor, obs, i):
        from unitree_dex5s_pen_spin.backend.runtime import external_wrench_w
        self.i = i
        if self.enabled:
            self.ctl.pen._pen.apply(self.force[i, :, None, :], self.torque)
        self.force_in_composer[i].copy_(external_wrench_w(env.scene["object"])[:, 0, :3])
        if group == "O":
            self.raw[i].copy_(actor(obs))
            self.pen_obs[i].copy_(obs[:, -28:-22])
            a = self.raw[i]
        elif group[0] == "S":
            a = self.raw[i]
        elif group[0] in ("L", "Y"):
            live = obs
            if group[0] == "Y":
                live = obs.clone()
                live[:, -28:-22] = self.pen_obs[i]
            a = torch.where((i > self.onset)[:, None], actor(live), self.raw[i])
        else:
            raise ValueError(group)
        prefix = (i <= self.onset) if not group.startswith("S") else torch.ones_like(self.onset, dtype=torch.bool)
        self.prefix_equal[i] = ((a - self.raw[i]).abs().amax(-1) * prefix).amax()
        return a

    def after(self, env, group, i, eff):
        if group == "O":
            self.eff[i].copy_(eff)
        diff = eff - self.eff[i]
        prefix = (i <= self.onset) if not group.startswith("S") else torch.ones_like(self.onset, dtype=torch.bool)
        self.eff_equal[i] = (diff.abs().amax(-1) * prefix).amax()
        self.action_dev[i].copy_(diff.square().mean(-1).sqrt())

    def finish(self, env, group, out):
        expected = self.force if self.enabled else torch.zeros_like(self.force)
        mask = torch.arange(self.t, device=self.device)[:, None] - self.onset[None, :]
        y = (self.applied - expected).abs()
        result = dict(peak_applied_N=float(self.applied.norm(dim=2).max()),
                      composer_max_error_N=float((self.force_in_composer - expected).abs().max()),
                      solver_max_error_N=float(y.max()), solver_rmse_N=float(y.square().mean().sqrt()),
                      composer_sha=digest(self.force_in_composer), solver_sha=digest(self.applied),
                      raw_prefix_max_error=float(self.prefix_equal.max()),
                      filtered_prefix_max_error=float(self.eff_equal.max()),
                      baseline_raw_sha=digest(self.raw), baseline_filtered_sha=digest(self.eff),
                      baseline_pen_sha=digest(self.pen_obs))
        print("PULSE", group, result, flush=True)
        save_npz(out/(group+"_response.npz"), rms_delta_rad=self.action_dev)
        write_json(out/(group+"_pulse.json"), result)
        assert result["raw_prefix_max_error"] == result["filtered_prefix_max_error"] == 0
        assert result["composer_max_error_N"] < 1e-5
        assert result["solver_max_error_N"] < 1e-4
        return result


if __name__ == "__main__":
    p = packed_eval.parser()
    p.add_argument("--magnitude", type=float, default=1.5)
    args = p.parse_args()
    if args.disturbance != 0:
        p.error("Pulses are isolated from all training disturbances.")
    args.groups = ["O", "S1", "L0", "Y1", "S0", "L1", "Y0"]
    packed_eval.launch(args, PulseStudy)


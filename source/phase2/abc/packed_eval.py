"""GPU batch of disjoint clip strata for the Dex5s A/B/C comparison.

One startup world per independent trial, reused across controllers. All groups
use the same reset seed and simulation step count. No user files are modified.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

import abc_eval as base
from abc_eval import (CHECKPOINT, CHECKPOINT_SHA, TERMS, as_numpy, context, digest, initial_state,
                      load_policy, load_tape, physics, save_npz, score, sha, write_json)
from evaluate import evaluation_config


class ClipBatch:
    def __init__(self, env, ctl, args):
        self.gpu, self.n = ctl.device, ctl.n
        self.reps = args.per_clip
        self.args = args
        self.motion = ctl.motion
        self.names = [Path(c).name for c in ctl.motion.clip_ids]
        if args.clips:
            assert set(args.clips) <= set(self.names)
            self.names = [c for c in self.names if c in args.clips]
        self.m = len(self.names)
        assert self.m * self.reps == self.n
        self.all_ids = [list(map(lambda p: Path(p).name, ctl.motion.clip_ids)).index(c) for c in self.names]
        self.ids = torch.tensor(self.all_ids, device=self.gpu, dtype=torch.long).repeat_interleave(self.reps)
        self.starts = ctl.motion._trajectory_starts[self.all_ids]
        self.length = as_numpy(ctl.motion._trajectory_ends[self.all_ids] - self.starts)
        self.ticks = int(self.length.max()) + 49
        self.active = torch.arange(self.ticks, device=self.gpu)[:, None] < (
            torch.as_tensor(self.length, device=self.gpu)[None, :] + 49)
        self.reset_seed = 20_000_000 + args.seed * 100 + args.replicate
        self.slices = [slice(j*self.reps, (j+1)*self.reps) for j in range(self.m)]
        self.example_ids = torch.arange(self.n, device=self.gpu).view(self.m, self.reps)[:, :args.examples].flatten()
        self.load_sources()

    def load_sources(self):
        x = self.args
        self.sources = [load_tape(x.bank, c, x.seed, self.gpu) for c in self.names]

        def padded(key):
            parts = []
            for rec in self.sources:
                a = getattr(rec, key)
                parts.append(torch.cat([a, a[-1:].expand(self.ticks-len(a), -1)]))
            return torch.stack(parts, 1)

        self.raw = padded("raw")
        self.filt = padded("filtered")
        self.joint = padded("joint_obs")
        self.pen = padded("pen_obs")
        self.mean = padded("action_mean")
        self.ref = padded("ref")
        self.alt_rows = []
        if "R" in x.groups:
            alts, indices = [], []
            for c, sl in zip(self.names, self.slices):
                with np.load(x.bank/"alternates"/(c+".npz"), allow_pickle=False) as z:
                    rows, raw = z["rows"], z["raw"]
                assert len(rows) and len(rows) == raw.shape[1]
                rng = np.random.default_rng([x.seed, int(c[-3:]), 831])
                assignment = rng.permutation(self.reps) % len(rows)
                self.alt_rows.append(rows[assignment])
                indices.append(assignment)
                pad = np.pad(raw, ((0, self.ticks-len(raw)), (0, 0), (0, 0)), "edge")
                alts.append(pad)
            self.alt = torch.tensor(np.stack(alts, 1), device=self.gpu)
            self.alt_index = torch.as_tensor(np.stack(indices), device=self.gpu)
            self.alt_clip = torch.arange(self.m, device=self.gpu)[:, None]
        for j, (rec, length) in enumerate(zip(self.sources, self.length)):
            assert len(rec.raw) == length+49
            assert torch.equal(rec.frame, torch.arange(-49, int(length), device=self.gpu))
            times = torch.arange(-49, int(length), device=self.gpu).clamp_min(0)
            assert torch.equal(self.motion._frames["joint_pos"][self.starts[j]+times], rec.ref)
            assert torch.equal(self.raw[:length+49, j], rec.raw)
        self.zero = torch.zeros(self.n, 22, device=self.gpu)

    def reset(self, env):
        self.motion.playback_clip = self.ids
        random.seed(self.reset_seed)
        np.random.seed(self.reset_seed)
        torch.manual_seed(self.reset_seed)
        obs, _ = env.reset()
        assert torch.equal(self.motion.trajectory_ids, self.ids)
        assert bool((self.motion.time_steps == -49).all())
        assert np.array_equal(as_numpy(self.motion.trajectory_lengths), np.repeat(self.length, self.reps))
        return obs["policy"]

    def tile(self, vec):
        return vec[:, None].expand(self.m, self.reps, -1).reshape(self.n, -1)

    def action(self, group, actor, obs, i):
        if group == "A":
            return self.zero
        if group == "B":
            return self.tile(self.raw[i])
        if group == "C":
            return actor(obs)
        if group == "R":
            return self.alt[i, self.alt_clip, self.alt_index].reshape(self.n, 22)
        if group == "M":
            return self.tile(self.mean[i])
        if group in ("P", "J", "PJ"):
            inp = obs.clone()
            if "P" in group:
                inp[:, -28:-22] = self.tile(self.pen[i])
            if "J" in group:
                inp[:, -72:-28] = self.tile(self.joint[i])
            return actor(inp)
        raise ValueError(group)

    def manifest(self):
        return dict(ticks=self.ticks, clips=self.names, lengths=self.length.tolist(),
                    world_clip_ids=as_numpy(self.ids).tolist(), reset_seed=self.reset_seed,
                    donors=[dict(row=src.row, sha=src.sha) for src in self.sources])


def audit_initial(env, ctl, batch, obs):
    assert torch.count_nonzero(ctl.a.processed_action) == 0
    assert not ctl.a._has_target.any()
    assert torch.count_nonzero(obs[:, -22:]) == 0
    assert obs.shape[-1] == sum(ctl.layout.values())
    init = initial_state(env, ctl).clone()
    assert torch.isfinite(init).all() and torch.isfinite(obs).all()
    assert not torch.count_nonzero(ctl.pen._force) and not torch.count_nonzero(ctl.tips._force)
    return init, obs.clone()


def spool_events(ctl, batch):
    # Force values in world coordinates are independent random draws. The
    # associated torques also use the live orientations (official mechanics).
    t, n, device = batch.ticks, batch.n, batch.gpu
    return NS(force=torch.empty(t, n, 18, device=device),
              freeze=torch.empty(t, n, 22, device=device, dtype=torch.bool),
              age=torch.empty(t, n, device=device, dtype=torch.int16),
              frame=torch.empty(t, n, device=device, dtype=torch.int16),
              phase_error=torch.empty(t, device=device),
              raw_error=torch.empty(t, device=device), filter_error=torch.empty(t, device=device))


def paired_assert(primary, candidate):
    check = {}
    for key in ("initial", "obs0"):
        a, b = getattr(primary, key), getattr(candidate, key)
        check[key + "_max_abs"] = float((a-b).abs().max())
    for key in ("forces_sha", "freeze_sha", "camera_age_sha", "frame_sha", "rng_end_sha", "worlds_sha"):
        check[key] = primary.info[key] == candidate.info[key]
    check["matched"] = bool(check["initial_max_abs"] < 1e-6 and check["obs0_max_abs"] < 1e-5
                            and all(v for k,v in check.items() if k.endswith("_sha")))
    return check


def stat_residuals(eff, success, limit):
    # Split energy into squared phase mean and cross-world deviations.
    success = torch.as_tensor(success, device=eff.device)
    a = eff[:limit, success].double()
    if a.shape[1] < 1:
        return {}
    mu = a.mean(1)
    sd = a.std(1, correction=0)
    return dict(mean_eff=mu.float(), sd_eff=sd.float(), n_success=int(a.shape[1]))


def begin_trace(batch):
    ex = len(batch.example_ids)
    if ex == 0:
        return {}
    def empty(w, rows=ex):
        return torch.empty(batch.ticks, rows, w, device=batch.gpu)
    return dict(q=empty(22), pen=empty(7), cmd=empty(22), ref_pen=empty(7, batch.m),
                action=empty(22), qref=batch.ref, pen_obs=empty(6), eff=empty(22))


@torch.no_grad()
def simulate(env, actor, ctl, batch, group, out, intervention=None):
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.observations import pen_pose_in_palm

    start = time.monotonic()
    device, n, t = batch.gpu, batch.n, batch.ticks
    obs = batch.reset(env)
    init, obs0 = audit_initial(env, ctl, batch, obs)
    if intervention is not None:
        intervention.start(env, group, obs)
    ev = spool_events(ctl, batch)
    trace = begin_trace(batch)
    ex = batch.example_ids
    # Pre-selected row 0, each clip. Read body poses from Newton, never infer
    # hand motion from commands. This branch adds no RNG draws or state writes.
    links = None
    if batch.args.poses:
        assert batch.args.examples >= 1
        links = torch.empty(t, batch.m, len(env.scene["robot"].body_names), 7, device=device)
    eff = torch.empty(t, n, 22, device=device)
    p = torch.empty(t, n, device=device)
    tilt = torch.empty_like(p)
    flags = torch.empty(t, n, len(TERMS), device=device, dtype=torch.bool)
    terminated = torch.empty(t, n, device=device, dtype=torch.bool)
    timeout = torch.empty_like(terminated)
    for i in range(t):
        ev.frame[i].copy_(ctl.motion.time_steps)
        ev.age[i].copy_(ctl.camera._age)
        ev.phase_error[i] = (ctl.motion.joint_pos - batch.tile(batch.ref[i])).abs().amax()
        if intervention is None:
            action = batch.action(group, actor, obs, i)
        else:
            action = intervention.act(env, group, actor, obs, i)
        if trace:
            trace["ref_pen"][i].copy_(ctl.motion.object_pose[::batch.reps])
            trace["action"][i].copy_(action[ex])
            trace["pen_obs"][i].copy_(obs[ex, -28:-22])
        next_obs, _, terminated[i], timeout[i], _ = env.step(action)
        obs = next_obs["policy"]
        for j, key in enumerate(TERMS):
            flags[i, :, j].copy_(ctl.terms.get_term(key))
        eff[i].copy_(ctl.a.processed_action)
        p[i].copy_(env.metrics_manager.values["pen_pos_err_cm"])
        tilt[i].copy_(env.metrics_manager.values["pen_tilt_err_deg"])
        ev.force[i, :, :3].copy_(ctl.pen._force.flatten(1))
        ev.force[i, :, 3:].copy_(ctl.tips._force.flatten(1))
        ev.freeze[i].copy_(ctl.a._mask_dofs)
        if trace:
            trace["pen"][i].copy_(pen_pose_in_palm(env)[ex])
            trace["q"][i].copy_(env.scene["robot"].data.joint_pos.torch[ex])
            trace["cmd"][i].copy_(ctl.a._targets[ex])
            trace["eff"][i].copy_(ctl.a.processed_action[ex])
        if links is not None:
            links[i].copy_(env.scene["robot"].data.body_link_pose_w.torch[::batch.reps])
        if group == "B":
            ev.raw_error[i] = (ctl.a.raw_actions - batch.tile(batch.raw[i])).abs().amax()
            # Ignore padded steps beyond the last frame of shorter clips.
            delta = (ctl.a.processed_action - batch.tile(batch.filt[i])).abs()
            ev.filter_error[i] = (delta.view(batch.m, -1).amax(1) * batch.active[i]).amax()
        if intervention is not None:
            intervention.after(env, group, i, eff[i])
        if i % 200 == 199:
            print("STEP", group, i+1, f"{time.monotonic()-start:.1f}s", flush=True)
    rng_end = torch.cuda.get_rng_state()
    assert torch.equal(ev.frame, torch.arange(-49, t-49, device=device)[:, None].expand(t, n))
    assert not ev.phase_error.max().item()
    assert torch.equal(ctl.motion.trajectory_ids, batch.ids)
    if group == "A":
        assert eff.abs().max().item() == 0
    if group == "B":
        assert not ev.raw_error.max().item() and not ev.filter_error.max().item()
    audits = base.summarize_events(ev, t)
    info = dict(group=group, seed=batch.args.seed, disturbance=batch.args.disturbance, n=n,
                initial_sha=digest(init), obs0_sha=digest(obs0), frame_sha=digest(ev.frame),
                rng_end_sha=digest(rng_end), worlds_sha=digest(*physics(env).values()),
                phase_maxerr=float(ev.phase_error.max()), **audits)
    if group == "A":
        info["eff_abs_max"] = float(eff.abs().max())
    if group == "B":
        info.update(raw_maxerr=float(ev.raw_error.max()), filter_maxerr=float(ev.filter_error.max()))
    if batch.args.disturbance == 0:
        assert info["force_nonzero"] == info["freeze_nonzero"] == 0
    else:
        assert info["force_nonzero"] > 0 and info["freeze_nonzero"] > 0
    if intervention is not None:
        info["intervention"] = intervention.finish(env, group, out)
    del ev
    totals = []
    p, tilt, flags, terminated, timeout = map(as_numpy, (p, tilt, flags, terminated, timeout))
    energy = as_numpy(eff.square().mean(-1))
    examples = batch.args.examples
    for j, (name, sl, length) in enumerate(zip(batch.names, batch.slices, batch.length)):
        s = int(length) + 49
        row = slice(j*examples, (j+1)*examples)
        d = score(np.arange(-49, length, dtype=np.int32), int(length), flags[:s, sl],
                  terminated[:s, sl], timeout[:s, sl], p[:s, sl], tilt[:s, sl], energy[:s, sl])
        if group == "R":
            d["alt_row"] = batch.alt_rows[j]
        folder = out / name / group
        save_npz(folder/"trials.npz", **d)
        if group == "C":
            save_npz(folder/"residual_stats.npz", **stat_residuals(eff[:, sl], d["success"], s))
        if trace:
            save_npz(folder/"trace.npz", **{
                k: (v[:s, j] if k in ("qref", "ref_pen") else v[:s, row]) for k, v in trace.items()
            })
        if links is not None:
            last = int(d["last_tick"][0]) + 1
            save_npz(folder/"poses.npz", body_pose_w=links[:last,j], body_names=env.scene["robot"].body_names,
                     row=0, pen_pose_palm=trace["pen"][:last,row.start], target_palm=trace["ref_pen"][:s,j],
                     tilt_deg=d["tilt_deg"][:last,0], pos_cm=d["pos_cm"][:last,0])
        summary = dict(clip=name, success=int(d["success"].sum()), n=batch.reps,
                       survival=float(d["survival"].mean()), hold_failure=int(d["hold_failure"].sum()),
                       unstable=int(d["unstable"].sum()), length=int(length), start_frame=-49)
        totals.append(summary)
        print(f"{name} {group:>2s} {summary['success']}/{batch.reps} "
              f"survival={summary['survival']:.4f} holdfail={summary['hold_failure']} "
              f"unstable={summary['unstable']}", flush=True)
    info.update(totals=totals, elapsed=round(time.monotonic()-start, 2),
                peak_torch_mb=round(torch.cuda.max_memory_allocated()/2**20, 1))
    save_npz(out / (group+"_initial.npz"), state=init, obs0=obs0)
    write_json(out / (group+"_audit.json"), info)
    print("DONE", group, sum(e["success"] for e in totals), "/", n,
          "seconds", info["elapsed"], "peak_MiB", info["peak_torch_mb"], flush=True)
    return NS(info=info, initial=init, obs0=obs0)


def launch(args, intervention_factory=None):
    import warp as wp
    from isaaclab.app import launch_simulation
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.curriculum import curriculum_progress

    assert sha(CHECKPOINT) == CHECKPOINT_SHA
    torch.manual_seed(args.seed)
    wp.set_device("cuda:0")
    actor, config = load_policy(CHECKPOINT, "cuda:0")
    args.num_envs = (len(args.clips) if args.clips else 10) * args.per_clip
    args.examples = min(args.per_clip, args.examples)
    cfg = evaluation_config(config, args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        raise FileExistsError(f"Completed run at {out}, choose another output directory.")
    with launch_simulation(cfg):
        env = cfg.class_type(cfg, device="cuda:0")
        try:
            ctl = context(env)
            batch = ClipBatch(env, ctl, args)
            # The official step() has cloned termination and timeout labels
            # before calling us. Do not allow a reset to change the RNG stream.
            def defer():
                env.reset_buf.zero_()
            env.reward_callbacks.append(defer)
            meta = dict(seed=args.seed, groups=args.groups, disturbance=args.disturbance, n=args.num_envs,
                        per_clip=batch.reps, control_hz=1/env.step_dt, physics_hz=1/env.physics_dt,
                        examples=args.examples, checkpoint=CHECKPOINT_SHA, gpu=torch.cuda.get_device_name(),
                        warp=wp.__version__, torch=torch.__version__, numpy=np.__version__, cmd=sys.argv,
                        scripts={p.name: sha(p) for p in (Path(__file__), Path(base.__file__))},
                        layout=ctl.layout, joints=list(ctl.motion.joint_names), **batch.manifest())
            write_json(out/"meta.json", meta)
            save_npz(out/"worlds.npz", **physics(env))
            print("START", args.seed, args.disturbance, args.groups, args.num_envs, batch.names, flush=True)
            control = None
            audits = {}
            intervention = intervention_factory(ctl, batch) if intervention_factory else None
            for group in args.groups:
                run = simulate(env, actor, ctl, batch, group, out, intervention)
                assert curriculum_progress(env, "disturbance_curriculum") == args.disturbance
                if control is None:
                    control = run
                else:
                    pair = paired_assert(control, run)
                    audits[control.info["group"] + "_" + group] = pair
                    print("PAIR", group, pair, flush=True)
                    write_json(out/"pairs.json", audits)
                    if not pair["matched"]:
                        raise RuntimeError("Unmatched external randomization or reset state")
            write_json(out/"complete.json", dict(groups=args.groups, pairs=audits))
            print("FINAL", str(out), flush=True)
        finally:
            env.close()


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-clip", type=int, default=128)
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--poses", action="store_true", help="Save actual first-row link poses for synchronized playback")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--disturbance", type=int, choices=(0,1), required=True)
    ap.add_argument("--groups", nargs="+", default=["C","A","B"], choices=list("ABCRMPJ")+["PJ"])
    ap.add_argument("--clips", nargs="+")
    return ap


if __name__ == "__main__":
    launch(parser().parse_args())


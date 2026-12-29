"""Paired first-episode ablations for unitreerobotics/unitree_dex5s_pen_spin.

Run from the upstream repo with PYTHONPATH=$PWD:$PWD/src. No upstream edits.
No robot interface is imported. See README.md for the run matrix.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from evaluate import evaluation_config
from unitree_dex5s_pen_spin.rl.policy import ROOT, load_policy

CHECKPOINT = ROOT / "checkpoints/ref_model.pt"
CHECKPOINT_SHA = "018508c1e7550b2ea663d0223692846260d2e5d2d5c5b5cb4c9301dc51c2bf2b"
TERMS = ("clip_completed", "time_out", "pen_pos_limit", "pen_tilt_limit", "dropped", "unstable")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def digest(*xs):
    h = hashlib.sha256()
    for x in xs:
        a = np.ascontiguousarray(as_numpy(x))
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_npz(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file, **{k: as_numpy(v) for k, v in data.items()})
    tmp.replace(path)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def obs_layout(env):
    mgr = env.observation_manager
    names = mgr.active_terms["policy"]
    dims = [math.prod(x) for x in mgr.group_obs_term_dim["policy"]]
    assert list(names) == ["motion", "joint_pos", "joint_vel", "object_pose", "last_action"]
    assert dims[1:] == [22, 22, 6, 22], dims
    return dict(zip(names, dims))


def physics(env):
    from unitree_dex5s_pen_spin.backend.runtime import geom_size

    pen = env.scene["object"]
    hand = env.scene["robot"]
    shaft = pen.geom_names.index("shaft")
    size = geom_size(env, pen, [shaft])[:, 0]
    return dict(
        mass_g=pen.data.body_mass.torch[:, 0] * 1000,
        diameter_mm=size[:, 0] * 2000,
        length_mm=size[:, 1] * 2000,
        com_mm=pen.data.body_com_pos_b.torch[:, 0] * 1000,
        mu=env.dex5s_sliding_context,
        sol=env.dex5s_solver_context,
        encoder_bias=env.encoder_bias,
        kp=hand.data.joint_stiffness.torch,
        kd=hand.data.joint_damping.torch,
        armature=hand.data.joint_armature.torch,
        hand_mass=hand.data.body_mass.torch,
        friction_static=env.dex5s_friction.static,
        friction_dynamic=env.dex5s_friction.dynamic,
    )


def select_tape(clip, roll, seed, out, n_alternates=16):
    # Mean squared distance to centroid and average squared distance to
    # all other successes induce exactly the same ordering. Never average
    # actions for the main replay. Break ties by lowest simulation row.
    valid = np.flatnonzero(roll.data["success"])
    if len(valid) == 0:
        raise RuntimeError("No successful donor in " + clip)
    eff = as_numpy(roll.eff)[:, valid].astype(np.float64)
    mean = eff.mean(axis=1, keepdims=True)
    dist = np.mean((eff - mean) ** 2, axis=(0, 2))
    idx = int(valid[dist.argmin()])
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(clip[-3:]), 4711]))
    other = np.delete(valid, dist.argmin())
    alt = rng.choice(other, min(len(other), n_alternates), replace=False)
    raw = as_numpy(roll.raw)
    # For a separate sensitivity control only, averaging AFTER scale/clip
    # and undoing the scale gives the mean of the filtered controls.
    avg = (np.clip(raw[:, valid] * .5, -.6, .6).mean(axis=1) * 2).astype("f")
    save_npz(
        out / "tapes" / (clip + ".npz"),
        clip=clip, seed=seed, row=idx, donor_successes=valid, alt_rows=alt,
        frame=roll.frames, raw=raw[:, idx], filtered=eff[:, dist.argmin()].astype("f"),
        joint_obs=roll.sensor[:, idx, :44], pen_obs=roll.sensor[:, idx, 44:],
        action_mean=avg, rms_to_mean=np.sqrt(dist), target=roll.targets[:, idx],
        ref=roll.ref, initial=roll.initial[idx], source_action_sha=digest(raw[:, idx]),
        ref_sha=digest(roll.ref), checkpoint_sha=CHECKPOINT_SHA,
    )
    save_npz(out / "alternates" / (clip + ".npz"), raw=raw[:, alt], rows=alt)
    return dict(row=idx, successes=len(valid), all_trials=raw.shape[1],
                avg_rms_rad=float(np.sqrt(dist.mean())), selected_rms_rad=float(np.sqrt(dist.min())),
                signal_rms_rad=float(np.sqrt(np.mean(eff ** 2))), alt_rows=alt.tolist(),
                raw_sha=digest(raw[:, idx]), filtered_sha=digest(roll.eff[:, idx]))


def reset_seed_for(seed, clip):
    return 10_000_000 + seed * 100 + int(clip[-3:])


def signed_clip_frame(motion):
    assert torch.all(motion.time_steps == motion.time_steps[0])
    return int(motion.time_steps[0])


def context(env):
    a = env.action_manager.get_term("joint_pos")
    assert a.cfg.alpha == .3 and a.cfg.scale == .5 and tuple(a.cfg.residual_clip) == (-.6, .6)
    assert set(TERMS) == set(env.termination_manager.active_terms)
    assert abs(env.step_dt - 0.02) < 1e-8
    obs = env.observation_manager
    camera_cfg = obs._group_obs_term_cfgs["policy"][obs.active_terms["policy"].index("object_pose")]
    return SimpleNamespace(
        a=a, camera=camera_cfg.func,
        pen=env.event_manager.get_term_cfg("pen_wrench_dr").func,
        tips=env.event_manager.get_term_cfg("fingertip_random_force").func,
        terms=env.termination_manager, motion=env.command_manager.get_term("motion"),
        device=env.device, n=env.num_envs, layout=obs_layout(env),
    )


def load_tape(root, clip, seed, device):
    path = root / "tapes" / (clip + ".npz")
    z = dict(np.load(path, allow_pickle=False))
    assert str(z["clip"]) == clip and int(z["seed"]) != seed
    assert str(z["checkpoint_sha"]) == CHECKPOINT_SHA
    assert int(z["row"]) in z["donor_successes"]
    assert digest(z["raw"]) == str(z["source_action_sha"])
    assert digest(z["ref"]) == str(z["ref_sha"])
    keys = ("frame", "raw", "filtered", "ref", "joint_obs", "pen_obs", "action_mean")
    return SimpleNamespace(**{k: torch.as_tensor(z[k], device=device) for k in keys},
                           row=int(z["row"]), sha=sha(path))


def initial_state(env, ctl):
    hand, obj = env.scene["robot"].data, env.scene["object"].data
    return torch.cat((hand.joint_pos.torch, hand.joint_vel.torch, obj.root_link_pose_w.torch,
                      obj.root_link_vel_w.torch, ctl.camera._bias_pos, ctl.camera._bias_quat), -1).clone()


def summarize_events(ev, t):
    return dict(steps=t, forces_sha=digest(ev.force[:t]), freeze_sha=digest(ev.freeze[:t]),
                camera_age_sha=digest(ev.age[:t]),
                force_nonzero=int((ev.force[:t] != 0).sum()),
                freeze_nonzero=int(ev.freeze[:t].sum()))


def compare_prefix(x, y):
    z = dict(initial_max_error=float((x.initial - y.initial).abs().max()),
             obs0_max_error=float((x.obs0 - y.obs0).abs().max()))
    t = min(len(x.frames), len(y.frames))
    for name in ("force", "freeze", "age"):
        z[name + "_same"] = torch.equal(getattr(x.ev, name)[:t], getattr(y.ev, name)[:t])
    z["frame_same"] = np.array_equal(x.frames[:t], y.frames[:t])
    z["ref_same"] = torch.equal(x.ref[:t], y.ref[:t])
    z["prefix"] = t
    z["matched"] = (z["initial_max_error"] < 1e-6 and z["obs0_max_error"] < 1e-5
                    and all(v for k, v in z.items() if k.endswith("_same")))
    return z


def action_for(group, actor, obs, i, ctl, src, zero):
    if group == "A":
        return zero
    if group == "B":
        return src.raw[i].expand(ctl.n, -1)
    if group == "C":
        return actor(obs)
    if group == "S":  # each world receives its own previously recorded command
        return src.raw[i]
    if group == "R":  # balanced assignment among alternate real successes
        return src.raw[i]
    if group == "M":  # mean of clipped commands, a synthetic sensitivity control
        return src.action_mean[i].expand(ctl.n, -1)
    if group in ("P", "J", "PJ"):
        # P replays only the pen, J only proprioception. Last action remains live.
        x = obs.clone()
        if "P" in group:
            x[:, -28:-22] = src.pen_obs[i]
        if "J" in group:
            x[:, -72:-28] = src.joint_obs[i]
        return actor(x)
    raise ValueError(group)


@torch.no_grad()
def rollout(env, actor, ctl, index, seed, group, src=None, record=False, trace_rows=0):
    """The only changed controller input is the action at env.step.

    reward_callbacks fire after the official termination and timeout buffers have
    been cloned. Keep those labels and defer in-step reset to the next trial batch.
    This avoids group-specific random draws from resets and allows auditing every
    common exogenous force, freeze mask and camera reading age. World-frame
    torque from a local lever arm can differ when the physical state diverges.
    """
    start = time.monotonic()
    n, device, motion = ctl.n, ctl.device, ctl.motion
    clip = Path(motion.clip_ids[index]).name
    motion.playback_clip = index
    rng_seed = reset_seed_for(seed, clip)
    random.seed(rng_seed)
    np.random.seed(rng_seed)
    torch.manual_seed(rng_seed)
    obs, _ = env.reset()
    obs = obs["policy"]
    obs0 = obs.clone()
    initial = initial_state(env, ctl)
    frame0 = signed_clip_frame(motion)
    length = int(motion.trajectory_lengths[0])
    steps = length - frame0
    assert frame0 == -49, frame0  # reset samples -50, then advances once
    if src is not None and hasattr(src, "frame"):
        assert src.frame.shape[0] == steps and torch.equal(
            src.frame, torch.arange(frame0, length, device=device))
    assert torch.count_nonzero(ctl.a.processed_action) == 0
    assert not ctl.a._has_target.any()
    assert obs.shape[-1] == sum(ctl.layout.values())

    def empty(*shape, dtype=torch.float32):
        return torch.empty(steps, *shape, device=device, dtype=dtype)

    frames_dev = empty(n, dtype=torch.int32)
    ev = SimpleNamespace(force=empty(n, 18), freeze=empty(n, 22, dtype=torch.bool),
                         age=empty(n, dtype=torch.int16))
    ref = empty(22)
    raw = empty(n, 22) if record else None
    sensor = empty(n, 50) if record else None
    targets = empty(n, 22) if record else None
    eff = empty(n, 22)
    pos = empty(n)
    tilt = empty(n)
    flags = empty(n, len(TERMS), dtype=torch.bool)
    terminated = empty(n, dtype=torch.bool)
    timeout = empty(n, dtype=torch.bool)
    zero = torch.zeros((n, 22), device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    traces = {}
    nr = min(n, trace_rows)
    if nr:
        traces = {"q": empty(nr, 22), "pen": empty(nr, 7), "cmd": empty(nr, 22),
                  "ref_pen": empty(7), "qref": empty(22), "action": empty(nr, 22)}
    for i in range(steps):
        frames_dev[i].copy_(motion.time_steps)
        ref[i].copy_(motion.joint_pos[0])
        a = action_for(group, actor, obs, i, ctl, src, zero)
        if record:
            raw[i].copy_(a)
            sensor[i].copy_(obs[:, -72:-22])
        ev.age[i].copy_(ctl.camera._age)
        if nr:
            traces["ref_pen"][i].copy_(motion.object_pose[0])
            traces["qref"][i].copy_(ref[i])
            traces["action"][i].copy_(a[:nr])
        next_obs, _, terminated[i], timeout[i], _ = env.step(a)
        obs = next_obs["policy"]
        for col, key in enumerate(TERMS):
            flags[i, :, col].copy_(ctl.terms.get_term(key))
        if record:
            targets[i].copy_(ctl.a._targets)
        if nr:
            from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.observations import pen_pose_in_palm
            traces["pen"][i].copy_(pen_pose_in_palm(env)[:nr])
            traces["q"][i].copy_(env.scene["robot"].data.joint_pos.torch[:nr])
            traces["cmd"][i].copy_(ctl.a._targets[:nr])
        eff[i].copy_(ctl.a.processed_action)
        pos[i].copy_(env.metrics_manager.values["pen_pos_err_cm"])
        tilt[i].copy_(env.metrics_manager.values["pen_tilt_err_deg"])
        ev.freeze[i].copy_(ctl.a._mask_dofs)
        ev.force[i, :, :3].copy_(ctl.pen._force.flatten(1))
        ev.force[i, :, 3:].copy_(ctl.tips._force.flatten(1))
        done |= terminated[i] | timeout[i]
        if i % 10 == 9 and done.all():
            break
    t = i + 1
    if not done.all():
        raise RuntimeError(f"{clip} has rows without termination at {t}")
    if not torch.equal(frames_dev[:t], torch.arange(frame0, frame0+t, device=device)[:, None].expand(t,n)):
        raise RuntimeError("Unequal or nonsequential reference phase")
    frames = np.arange(frame0, frame0+t, dtype=np.int32)
    ef = eff[:t]
    if group == "A":
        assert not torch.count_nonzero(ef)
    if group == "B":
        assert torch.equal(ef, src.filtered[:t, None].expand_as(ef))
    if src is not None and hasattr(src, "ref"):
        assert torch.equal(ref[:t], src.ref[:t])
    info = dict(group=group, seed=seed, reset_seed=rng_seed, clip=clip, n=n, length=length,
                frame0=frame0, ticks=t, initial_sha=digest(initial), obs0_sha=digest(obs0),
                events=summarize_events(ev, t), ref_sha=digest(ref[:t]), eff_sha=digest(ef))
    data = score(frames, length, as_numpy(flags[:t]), as_numpy(terminated[:t]), as_numpy(timeout[:t]),
                 as_numpy(pos[:t]), as_numpy(tilt[:t]), as_numpy(ef.square().mean(-1)))
    info.update(successes=int(data["success"].sum()), unstable=int(data["unstable"].sum()),
                survival=float(data["survival"].mean()), seconds=round(time.monotonic() - start, 2))
    print(f"{clip} {group:>2s} {info['successes']}/{n} survival={info['survival']:.4f} "
          f"unstable={info['unstable']} ticks={t} {info['seconds']:.1f}s", flush=True)
    return SimpleNamespace(data=data, raw=None if not record else raw[:t], sensor=None if not record else sensor[:t],
        targets=None if not record else targets[:t], eff=ef, initial=initial, obs0=obs0, ev=ev,
        ref=ref[:t], info=info, frames=frames, traces={k: v[:t] for k,v in traces.items()})


def score(frames, length, flags, terminated, timeout, pos, tilt, energy):
    """First termination only. Preserve individual flags, even simultaneous ones."""
    ended = terminated | timeout
    assert ended.any(0).all()
    first = ended.argmax(axis=0)
    rows = np.arange(len(first))
    last = (first, rows)
    d = {name: flags[last][:, j] for j, name in enumerate(TERMS)}
    d["terminated"] = terminated[last]
    d["timeout"] = timeout[last]
    assert np.array_equal(d["terminated"], d["dropped"] | d["pen_pos_limit"] | d["pen_tilt_limit"] | d["unstable"])
    assert np.array_equal(d["timeout"], d["time_out"] | d["clip_completed"])
    success = d["clip_completed"] & ~d["terminated"] & ~d["unstable"]
    end = frames[first]
    assert np.all(end[success] == length-1)
    survive = np.where(success, 1., np.maximum(end, 0)/length)
    d.update(success=success, survival=survive, end_frame=end, last_tick=first, hold_failure=end < 0,
             pos_end_cm=pos[last], tilt_end_deg=tilt[last])
    live = np.arange(len(frames))[:, None] <= first[None, :]
    for name, values in (("pos_cm", pos), ("tilt_deg", tilt), ("resid_energy", energy)):
        d["avg_" + name] = np.where(live, values, 0.).sum(0, dtype=np.float64)/(first+1)
    d["rms_resid_rad"] = np.sqrt(d.pop("avg_resid_energy"))
    d["pos_cm"] = np.where(live, pos, np.nan)
    d["tilt_deg"] = np.where(live, tilt, np.nan)
    d["frames"] = frames
    return d


def store_roll(folder, roll):
    save_npz(folder / "trials.npz", **roll.data)
    if roll.traces:
        save_npz(folder / "trace.npz", **roll.traces)
    write_json(folder / "audit.json", roll.info)


def audit_self(original, replay):
    pair = compare_prefix(original, replay)
    keep = original.data["success"]
    t = pair["prefix"]
    assert keep.any()
    assert pair["matched"], pair
    pair.update(
        donor_successes=int(keep.sum()),
        self_successes_of_successes=int(replay.data["success"][keep].sum()),
        raw_same=torch.equal(original.raw[:t], replay.raw[:t]),
        filtered_same=torch.equal(original.eff[:t], replay.eff[:t]),
        target_same=torch.equal(original.targets[:t], replay.targets[:t]),
        target_max_abs_diff=float((original.targets[:t] - replay.targets[:t]).abs().max()),
        prefix_target_sha=digest(original.targets[:t]), replay_target_sha=digest(replay.targets[:t]),
    )
    assert pair["raw_same"] and pair["filtered_same"] and pair["target_same"]
    # Physical replay can diverge even for bit-identical raw, smoothed and executed commands.
    for step in (0, 4, 9, 24, 48, 98, 148, 248, 448):
        if step >= t:
            continue
        diff = np.abs(original.data["pos_cm"][step, keep] - replay.data["pos_cm"][step, keep])
        ok = np.isfinite(diff)
        if ok.any():
            pair[f"pos_err_diff_{step}_cm"] = [int(ok.sum()), *np.quantile(diff[ok], [.5, .95, 1.]).tolist()]
    return pair


def record_one(env, actor, ctl, idx, args, clip):
    folder = args.out / "donors" / clip
    live = rollout(env, actor, ctl, idx, args.seed, "C", record=True, trace_rows=args.trace_rows)
    store_roll(folder / "C", live)
    selected = select_tape(clip, live, args.seed, args.out)
    write_json(folder / "selection.json", selected)
    if args.self_check:
        replay = rollout(env, actor, ctl, idx, args.seed, "S", live, record=True, trace_rows=args.trace_rows)
        store_roll(folder / "S", replay)
        checks = audit_self(live, replay)
        print("SELF", clip, checks, flush=True)
        write_json(folder / "self.json", checks)
    print("DONOR", clip, selected, flush=True)


def run_one(env, actor, ctl, idx, args, clip, folder):
    tape = load_tape(args.bank, clip, args.seed, env.device)
    alt = None
    if "R" in args.groups:
        z = np.load(args.bank / "alternates" / (clip + ".npz"))
        rows = z["rows"]
        rng = np.random.default_rng([args.seed, int(clip[-3:]), 831])
        uid = rng.permutation(env.num_envs) % len(rows)
        alt = SimpleNamespace(raw=torch.as_tensor(z["raw"][:, uid], device=env.device),
                              ref=tape.ref, frame=tape.frame, rows=rows[uid])
    first = None
    checks = {}
    for group in args.groups:
        source = alt if group == "R" else tape
        roll = rollout(env, actor, ctl, idx, args.seed, group, source, trace_rows=args.trace_rows)
        if group == "R":
            roll.data["alt_row"] = alt.rows
        roll.info["donor_row"] = tape.row
        roll.info["tape_sha"] = tape.sha
        if first is None:
            first = roll
        else:
            pair = compare_prefix(first, roll)
            checks[first.info["group"] + "_" + group] = pair
            if not pair["matched"]:
                write_json(folder / "mismatch.json", checks)
                raise RuntimeError(f"Pairing failed for {clip} {group}: {pair}")
        store_roll(folder / group, roll)
    write_json(folder / "pairs.json", checks)


def run(args):
    import warp as wp
    from isaaclab.app import launch_simulation
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.curriculum import curriculum_progress

    assert sha(CHECKPOINT) == CHECKPOINT_SHA
    torch.manual_seed(args.seed)
    device = "cuda:0"
    wp.set_device(device)
    actor, config = load_policy(CHECKPOINT, device)
    cfg = evaluation_config(config, args)
    args.out.mkdir(exist_ok=True, parents=True)
    with launch_simulation(cfg):
        env = cfg.class_type(cfg, device=device)
        try:
            ctl = context(env)
            # env.step has already cloned reset_terminated and reset_time_outs.
            # No scores from a finished row are used after its first endpoint.
            def defer_reset():
                env.reset_buf.zero_()
            env.reward_callbacks.append(defer_reset)
            meta = dict(seed=args.seed, n=args.num_envs, disturbance=args.disturbance, groups=args.groups,
                        checkpoint=sha(CHECKPOINT), script=sha(Path(__file__)), cmd=sys.argv,
                        control_hz=1/env.step_dt, physics_hz=1/env.physics_dt, obs_layout=ctl.layout,
                        joints=list(ctl.motion.joint_names), torch=torch.__version__, numpy=np.__version__,
                        warp=wp.__version__, gpu=torch.cuda.get_device_name(), clips=list(ctl.motion.clip_ids))
            write_json(args.out / "meta.json", meta)
            phy = physics(env)
            save_npz(args.out / "worlds.npz", **phy)
            print("START", meta, flush=True)
            for idx, key in enumerate(ctl.motion.clip_ids):
                clip = Path(key).name
                if args.clips and clip not in args.clips:
                    continue
                folder = args.out / clip
                if args.mode == "record":
                    record_one(env, actor, ctl, idx, args, clip)
                else:
                    run_one(env, actor, ctl, idx, args, clip, folder)
                assert curriculum_progress(env, "disturbance_curriculum") == args.disturbance
        finally:
            env.close()


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["record", "test"], required=True)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bank", type=Path)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--disturbance", type=int, choices=[0, 1], default=0)
    ap.add_argument("--trace-rows", type=int, default=0)
    ap.add_argument("--clips", nargs="+")
    ap.add_argument("--groups", nargs="+", default=["C", "A", "B"], choices=list("ABCRMPJ") + ["PJ"])
    args = ap.parse_args()
    if args.mode == "record" and args.disturbance:
        ap.error("Record from d0 only.")
    if args.mode == "test" and args.bank is None:
        ap.error("Provide --bank for test.")
    return args


if __name__ == "__main__":
    run(parse_args())


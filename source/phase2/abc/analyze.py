"""Aggregate first-episode results into human-readable CSV tables and audited JSON.

Python >=3.11, NumPy >=2, pandas >=2.2. Run directly on the bundled results.
No simulation, network, PyTorch or GPU dependency.
"""
import argparse
import functools
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

CLIPS = ["clip_%03d" % i for i in [1,2,4,5,6,7,8,9,10,11]]
ARMS = {"main":list("ABC"), "mechanism":list("BCPJRM"),
        "pulse":["O","S0","S1","L0","L1","Y0","Y1"],
        "gate":["B","C","H","BC","Z","CB","Lag"]}
IDS = ["seed", "clip", "row"]
KEYS = ["phase","d","seed","clip","row","group"]
BOOT_SEED = 20261228
CHECKPOINT = "018508c1e7550b2ea663d0223692846260d2e5d2d5c5b5cb4c9301dc51c2bf2b"


def read(path):
    return json.loads(path.read_text())


def write(path, x):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(x, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(*xs):
    h = hashlib.sha256()
    for x in xs:
        a = np.ascontiguousarray(x)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def csv(path, rec):
    path.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rec).to_csv(path, index=False, float_format="%.10g", encoding="utf-8-sig")


def numpy_dict(path):
    with np.load(path, allow_pickle=False) as fp:
        return {k: fp[k] for k in fp.files}


def validate_trials(z, length, n):
    # The official endpoint is the first timeout OR termination. Terminal
    # errors include the failing control step, never post-terminal samples.
    assert np.all(z["last_tick"] == z["end_frame"] + 49)
    assert (z["end_frame"] < length).all() and (z["end_frame"] >= -49).all()
    assert np.array_equal(z["hold_failure"], z["end_frame"] < 0)
    assert np.array_equal(z["timeout"], z["clip_completed"] | z["time_out"])
    assert np.array_equal(z["success"], z["clip_completed"] & ~z["terminated"] & ~z["unstable"])
    assert np.array_equal(z["terminated"], z["pen_pos_limit"] | z["pen_tilt_limit"] | z["dropped"] | z["unstable"])
    assert np.all(z["success"] | z["terminated"] | z["timeout"])
    assert np.all((z["end_frame"] == length-1) == z["clip_completed"])
    assert np.allclose(z["survival"], np.where(z["success"], 1., np.maximum(0,z["end_frame"])/length))
    assert np.all(z["pos_end_cm"][z["pen_pos_limit"]] > 5.49998)
    assert np.all(z["tilt_end_deg"][z["pen_tilt_limit"]] >= 64.9999)
    stable = ~z["unstable"]
    assert np.all(z["pos_end_cm"][~z["pen_pos_limit"] & stable] <= 5.50001)
    assert np.all(z["tilt_end_deg"][~z["pen_tilt_limit"] & stable] <= 65.0001)
    for key, axis in (("pos_cm", "pos_end_cm"), ("tilt_deg", "tilt_end_deg")):
        if key not in z:
            continue
        vals = z[key]
        assert vals.shape == (len(z["frames"]), n)
        assert np.array_equal(z["frames"], np.arange(-49, -49+len(vals)))
        mask = np.arange(len(vals))[:,None] <= z["last_tick"]
        assert np.array_equal(np.isfinite(vals[:,stable]), mask[:,stable])
        # No position/tilt crossing can precede the recorded first failure.
        before = (np.arange(len(vals))[:,None] < z["last_tick"]) & stable[None,:]
        limit = 5.50001 if key == "pos_cm" else 65.0001
        assert not np.any(before & (vals > limit))
        assert np.allclose(vals[z["last_tick"][stable], np.flatnonzero(stable)], z[axis][stable])
        assert np.allclose(np.nanmean(vals[:,stable], axis=0, dtype=np.float64), z["avg_"+key][stable])


def verify_bank(root):
    bank = root / "bank"
    meta = read(bank/"meta.json")
    assert meta["seed"] == 314159 and meta["checkpoint"] == CHECKPOINT
    rows = []
    for clip in CLIPS:
        dr = bank/"donors"/clip
        selection, check = read(dr/"selection.json"), read(dr/"self.json")
        for key in ("matched","raw_same","filtered_same","target_same","force_same","freeze_same","age_same"):
            assert check[key]
        assert check["target_max_abs_diff"] == 0
        src = numpy_dict(bank/"tapes"/(clip+".npz"))
        assert int(src["seed"]) == 314159 and str(src["clip"]) == clip
        idx = int(src["row"])
        assert idx == selection["row"] == src["donor_successes"][src["rms_to_mean"].argmin()]
        c, s = [numpy_dict(dr/g/"trials.npz") for g in "CS"]
        assert np.array_equal(np.flatnonzero(c["success"]), src["donor_successes"])
        assert int((c["success"] & s["success"]).sum()) == check["self_successes_of_successes"]
        assert digest(src["raw"]) == selection["raw_sha"] == str(src["source_action_sha"])
        assert digest(src["filtered"]) == selection["filtered_sha"]
        assert np.array_equal(src["frame"], np.arange(-49,len(src["raw"])-49))
        # Rebuild the EMA outside the simulator, from raw actions alone.
        a, y = src["raw"], np.zeros_like(src["filtered"])
        u = np.clip(.5*a, -.6, .6)
        for i in range(len(y)):
            y[i] = .7 * y[i-1] + .3 * u[i]
        assert np.max(np.abs(y-src["filtered"])) < 2e-7
        assert set(selection["alt_rows"]).issubset(set(src["donor_successes"]) - {idx})
        assert len(set(selection["alt_rows"])) == 16
        rows.append(dict(clip=clip, selected=idx, trials=len(c["success"]), donor_success=int(c["success"].sum()),
                         self_success=int((c["success"]&s["success"]).sum()), selected_self=int(s["success"][idx]),
                         signal_rms=selection["signal_rms_rad"], deviation_rms=selection["avg_rms_rad"],
                         chosen_deviation_rms=selection["selected_rms_rad"], target_max_error=check["target_max_abs_diff"],
                         ticks=len(src["raw"]), tape_sha=sha(bank/"tapes"/(clip+".npz"))))
    return rows


def verify_groups(where, meta):
    groups = meta["groups"]
    done = read(where/"complete.json")
    assert done["groups"] == groups and len(done["pairs"]) == len(groups)-1
    assert all(x["matched"] for x in done["pairs"].values())
    files = [read(where/(g+"_audit.json")) for g in groups]
    for name in ("forces_sha","freeze_sha","camera_age_sha","frame_sha","rng_end_sha","worlds_sha"):
        assert len(set(z[name] for z in files)) == 1
    first_init = numpy_dict(where/(groups[0]+"_initial.npz"))
    max_init, max_obs = 0., 0.
    for g, note in zip(groups, files):
        assert note["group"] == g and note["phase_maxerr"] == 0
        if g == "A":
            assert note["eff_abs_max"] == 0
        if g == "B":
            assert note["raw_maxerr"] == note["filter_maxerr"] == 0
        assert bool(note["force_nonzero"]) == bool(note["freeze_nonzero"]) == bool(meta["disturbance"])
        init = numpy_dict(where/(g+"_initial.npz"))
        assert digest(init["state"]) == note["initial_sha"] and digest(init["obs0"]) == note["obs0_sha"]
        max_init = max(max_init, float(np.abs(init["state"] - first_init["state"]).max()))
        max_obs = max(max_obs, float(np.abs(init["obs0"] - first_init["obs0"]).max()))
    assert max_init < 1e-6 and max_obs < 1e-5
    return dict(max_init=max_init, max_obs=max_obs, force_draws=files[0]["force_nonzero"],
                freeze_entries=files[0]["freeze_nonzero"], n=meta["n"], groups=groups,
                world_sha=files[0]["worlds_sha"], force_sha=files[0]["forces_sha"],
                episode_rng_sha=files[0]["rng_end_sha"]), dict(zip(groups, files))


def get_batch(root, where, kind, check_clips=True, allowed=None):
    meta = read(where/"meta.json")
    assert meta["checkpoint"] == CHECKPOINT and meta["seed"] != 314159
    assert meta["control_hz"] == 50 and meta["physics_hz"] == 200
    assert meta["layout"] == dict(joint_pos=22,joint_vel=22,last_action=22,motion=91,object_pose=6)
    if check_clips:
        assert meta["clips"] == CLIPS
    assert set(meta["groups"]) == set(ARMS[kind] if allowed is None else allowed)
    audit, audits = verify_groups(where, meta)
    d, s, n = meta["disturbance"], meta["seed"], meta["per_clip"]
    audit.update(phase=kind, d=d, seed=s)
    world = numpy_dict(where/"worlds.npz")
    assert digest(*world.values()) == audit["world_sha"]
    assert len(world["mass_g"]) == len(meta["clips"]) * n
    for name, lo, hi in (("mass_g",20,75), ("diameter_mm",14.5,18.5), ("length_mm",195,255)):
        assert world[name].min()+1e-5 >= lo and world[name].max()-1e-5 <= hi
    pulse = None
    if kind=="gate":
        switch=read(where/"gate.json")
        assert switch["hold"]==49 and switch["lag"]==5 and switch["groups"]==meta["groups"]
        gates={g:read(where/(g+"_gate.json")) for g in meta["groups"]}
        c=numpy_dict(where/"C_hold.npz")
        assert c["raw"].shape==c["filtered"].shape==(49,meta["n"],22)
        assert digest(c["raw"])==gates["C"]["own_C_sha"]==gates["CB"]["own_C_sha"]
        for g,r in gates.items():
            assert r["hold_raw_max_error"]==r["hold_eff_max_error"]==0
            if g not in ("C","BC"):
                assert r["moving_raw_max_error"]==0
            if g in ("H","Z"):
                assert r["moving_eff_max_error"]<1e-6
    if kind == "pulse":
        pulse = numpy_dict(where/"pulse.npz")
        pfiles = {g:read(where/(g+"_pulse.json")) for g in meta["groups"]}
        for name in ("baseline_raw_sha","baseline_filtered_sha","baseline_pen_sha"):
            assert len({f[name] for f in pfiles.values()}) == 1
        for g,f in pfiles.items():
            assert f["raw_prefix_max_error"] == f["filtered_prefix_max_error"] == 0
            assert f["solver_max_error_N"] < 1e-4 and f["composer_max_error_N"] < 1e-5
            assert (f["peak_applied_N"] > .001) == g.endswith("1")
        assert len({pfiles[g]["composer_sha"] for g in ["S1","L1","Y1"]}) == 1
        audit["solver_force_abs_error_N"] = max(f["solver_max_error_N"] for f in pfiles.values())
        audit["pulse_g"] = float(pulse["magnitude"])
        audit["pulse_ticks"] = int(pulse["width"])
    rows = []
    for j, (clip, length) in enumerate(zip(meta["clips"], meta["lengths"])):
        sl = slice(j*n,(j+1)*n)
        assert set(meta["world_clip_ids"][sl]) == {CLIPS.index(clip)}
        donor = meta["donors"][j]
        assert donor["sha"] == sha(root/"bank"/"tapes"/(clip+".npz"))
        for group in meta["groups"]:
            z = numpy_dict(where/clip/group/"trials.npz")
            validate_trials(z, length, n)
            record = audits[group]["totals"][j]
            assert record["clip"] == clip and record["n"] == n
            assert record["success"] == int(z["success"].sum())
            assert record["unstable"] == int(z["unstable"].sum())
            assert abs(record["survival"] - z["survival"].mean()) < 1e-7
            if group == "A":
                assert (z["rms_resid_rad"] == 0).all()
            assigned = np.full(n,-1)
            if group in ["B","P","J","PJ","H","BC","CB","Z","Lag"]:
                assigned[:] = donor["row"]
            if group == "R":
                assigned = z["alt_row"]
                valid_alts = read(root/"bank"/"donors"/clip/"selection.json")["alt_rows"]
                assert set(assigned) == set(valid_alts)
                assert np.ptp(np.unique(assigned,return_counts=True)[1]) <= 1
            desc = dict(phase=kind, d=d, seed=s, clip=clip, row=np.arange(n), world=j*n+np.arange(n),
                        group=group, length=length, reset_seed=meta["reset_seed"], donor_row=assigned,
                        mass_g=world["mass_g"][sl], diameter_mm=world["diameter_mm"][sl], length_mm=world["length_mm"][sl],
                        com_x_mm=world["com_mm"][sl,0], mu_silicone=world["mu"][sl,0], mu_metal=world["mu"][sl,1])
            if pulse:
                desc.update(quarter=pulse["quarter"][sl], onset_frame=pulse["onset_frame"][sl],
                            fx_dir=pulse["direction"][sl,0], fy_dir=pulse["direction"][sl,1], fz_dir=pulse["direction"][sl,2])
            for k,v in z.items():
                if k not in ("alt_row","frames") and v.ndim == 1:
                    assert len(v) == n
                    desc[k] = v
            rows.append(pd.DataFrame(desc))
    return pd.concat(rows, ignore_index=True), audit


def wilson(k,n):
    z = 1.959963984540054
    p = k/n
    den = 1 + z*z/n
    mid = (p+z*z/(2*n))/den
    w = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [max(0., mid-w), min(1., mid+w)]


def summarize(df):
    n = len(df)
    sub = df[~df.unstable]
    trials = len(sub)
    successes = int(sub.success.sum())
    lo, hi = wilson(successes,trials)
    result = dict(n=n, trials=trials, unstable=n-trials, successes=successes,
                  rate=successes/trials, wilson_low=lo, wilson_high=hi, all_rate=successes/n,
                  survival=float(sub.survival.mean()), median_survival=float(sub.survival.median()),
                  hold_failure=int(sub.hold_failure.sum()), failure_after_hold=int((~sub.success & ~sub.hold_failure).sum()),
                  position=int(sub.pen_pos_limit.sum()), tilt=int(sub.pen_tilt_limit.sum()), drop=int(sub.dropped.sum()),
                  overlap=int((sub[["pen_pos_limit","pen_tilt_limit","dropped"]].sum(axis=1)>1).sum()),
                  time_only=int((sub.time_out & ~sub.clip_completed & ~sub.terminated).sum()),
                  avg_pos_cm=float(sub.avg_pos_cm.mean()), avg_tilt_deg=float(sub.avg_tilt_deg.mean()),
                  avg_rms_rad=float(sub.rms_resid_rad.mean()), half=int((sub.survival >= .5).sum()),
                  entered=int((sub.end_frame >= 0).sum()))
    if successes:
        win = sub[sub.success]
        result.update(win_pos_cm=float(win.avg_pos_cm.mean()), win_tilt_deg=float(win.avg_tilt_deg.mean()))
    assert result["hold_failure"]+result["failure_after_hold"]+successes == trials
    return result


def survival_points(df):
    good = df[~df.unstable]
    n = len(good)
    return [int((good.end_frame >= 0).sum()), *[int((good.survival >= i/100).sum()) for i in range(1,101)]]


def tables(df):
    full, byclip, byseed, curves = [], [], [], {}
    for (d,g), arm in df.groupby(["d","group"]):
        full.append(dict(d=int(d), group=g, **summarize(arm)))
        curves.setdefault(str(d), {})[g] = {"all":survival_points(arm)}
        for clip, cell in arm.groupby("clip"):
            byclip.append(dict(d=int(d),group=g,clip=clip, length=int(cell.length.iloc[0]), **summarize(cell)))
            curves[str(d)][g][clip] = survival_points(cell)
        for seed, cell in arm.groupby("seed"):
            byseed.append(dict(d=int(d),group=g,seed=int(seed),**summarize(cell)))
    return dict(full=full, byclip=byclip, byseed=byseed, curves=curves)


@functools.lru_cache(maxsize=64)
def resample_weights(label, n, repeats, seed):
    """Make explicit resampled row counts, reusable across all arm contrasts.

    An integer PCG64 stream per physical stratum keeps the draws reproducible
    across different platforms. Drawing integer indices avoids floating-point
    rejection paths in multinomial samplers. Each replicate has exactly n rows.
    """
    salt=hashlib.sha256(f"{seed}|{label}|{n}".encode("utf-8")).digest()
    rng=np.random.Generator(np.random.PCG64(int.from_bytes(salt[:16],"little")))
    draws=np.empty((repeats,n),dtype=np.uint8 if n<256 else np.uint16)
    for start in range(0,repeats,500):
        k=min(500,repeats-start)
        indices=rng.integers(n,size=(k,n),dtype=np.int32)
        indices+=np.arange(k,dtype=np.int32)[:,None]*n
        counts=np.bincount(indices.ravel(),minlength=k*n).reshape(k,n)
        assert counts.max()<=np.iinfo(draws.dtype).max and (counts.sum(axis=1)==n).all()
        draws[start:start+k]=counts
    draws.setflags(write=False)
    return draws


def bootstrap(x, strata, repeats=10000, seed=BOOT_SEED):
    """World-paired bootstrap with a fixed count in each seed × motion stratum."""
    x=np.asarray(x,dtype=np.float64)
    strata=np.asarray(strata)
    if x.ndim==1:
        x=x[:,None]
    assert np.isfinite(x).all() and len(x)==len(strata)>0 and repeats>0
    acc=np.zeros((repeats,x.shape[1]),dtype=np.float64)
    for label in np.unique(strata):
        a=x[strata==label]
        n=len(a)
        if np.all(a==a[:1]):
            acc+=n*a[0]
        else:
            draws=resample_weights(str(label),n,repeats,seed)
            # Block matrix products avoid a large second copy of the draws.
            for start in range(0,repeats,1000):
                sl=slice(start,start+1000)
                acc[sl]+=draws[sl].astype(np.float64) @ a
    return np.percentile(acc/len(x),[2.5,97.5],axis=0)



def strata_for(index):
    return np.array([str(a)+"/"+str(b) for a,b,*_ in index])


def paired(df, pairs, repeats=10000):
    out=[]
    for d, view in df.groupby("d"):
        matrix = view.pivot(index=IDS,columns="group",values=["success","unstable","survival"])
        for high,low in pairs:
            a = matrix["success"][[high,low]]
            keep = ~matrix["unstable"][[high,low]].astype(bool).any(axis=1)
            assert not a.isna().any().any()
            av = a[keep].astype("int64")
            w = matrix["survival"][[high,low]][keep].astype("float64")
            reward = av[high]-av[low]
            step = w[high]-w[low]
            effects = np.column_stack([reward, step])
            ci = bootstrap(effects,strata_for(av.index),repeats)
            out.append(dict(d=int(d), contrast=high+"-"+low, n_pairs=len(av), excluded=int((~keep).sum()),
                            better=int((reward>0).sum()), worse=int((reward<0).sum()), both_success=int((av.sum(1)==2).sum()),
                            both_fail=int((av.sum(1)==0).sum()), net=float(reward.mean()), lo=float(ci[0,0]), hi=float(ci[1,0]),
                            survival_net=float(step.mean()), survival_lo=float(ci[0,1]), survival_hi=float(ci[1,1])))
    return out


def by_perturbation(df, repeats):
    # Same startup world in d0 and d1, different perturbation configurations.
    a = df.pivot(index=IDS, columns=["d","group"],values="success").astype(float)
    u = df.pivot(index=IDS, columns=["d","group"],values="unstable").astype(bool)
    a = a[~u.any(axis=1)]
    assert a.notna().all().all()
    diff = a[1] - a[0]
    for group in ("B","P","J","M","R"):
        if group in diff.columns:
            diff[f"(C-{group})1-(C-{group})0"] = diff.C - diff[group]
    ci = bootstrap(diff.to_numpy(),strata_for(diff.index),repeats)
    return [dict(group=g,n_pairs=len(diff),net=float(diff[g].mean()),lo=float(ci[0,k]),hi=float(ci[1,k]))
            for k,g in enumerate(diff.columns)]


def robustness_tables(df):
    result = []
    params = dict(mass_g=[19.99,38.333333,56.666667,75.01],
                  diameter_mm=[14.49,15.833333,17.166667,18.51],
                  length_mm=[194.99,215.,235.,255.01], com_x_mm=[-35.01,-11.666667,11.666667,35.01],
                  mu_silicone=[.29999,.433333,.566667,.70001])
    for param, edges in params.items():
        band = pd.cut(df[param], edges, labels=False)
        assert not band.isna().any()
        for (d, b, g), sub in df.groupby(["d",band,"group"]):
            cell = summarize(sub)
            result.append(dict(d=int(d),parameter=param, band=int(b),group=g,lower=float(edges[b]),upper=float(edges[b+1]),
                               trials=cell["trials"],successes=cell["successes"],rate=cell["rate"],survival=cell["survival"]))
    return result


def residual_energy(paths):
    rows = []
    for d in [0,1]:
        for clip in CLIPS:
            first, second, count = [], [], []
            for p in paths:
                if read(p/"meta.json")["disturbance"] != d:
                    continue
                z = numpy_dict(p/clip/"C"/"residual_stats.npz")
                count.append(int(z["n_success"]))
                # Exclude negative frames. Use a trial-weighted two-moment
                # reconstruction to combine successes across independent seeds.
                first.append(z["mean_eff"][49:].astype("d"))
                second.append(first[-1]**2 + z["sd_eff"][49:].astype("d")**2)
            mu = np.average(first,axis=0,weights=count)
            e2 = np.average(second,axis=0,weights=count)
            fixed_offset = float(np.mean(mu.mean(0)**2))
            mean_energy, total_energy = float(np.mean(mu**2)), float(e2.mean())
            row = dict(d=d, clip=clip, success=sum(count), steps=len(mu), rms_rad=math.sqrt(total_energy),
                       sd_rad=math.sqrt(max(total_energy-mean_energy,0.)), mean_share=mean_energy/total_energy,
                       offset_share=fixed_offset/total_energy, phase_share=(mean_energy-fixed_offset)/total_energy,
                       variable_share=(total_energy-mean_energy)/total_energy)
            assert abs(row["variable_share"] + row["offset_share"] + row["phase_share"] - 1) < 1e-8
            rows.append(row)
    return rows


def pulse_table(df, repeats, path):
    assert len(df.seed.unique()) == 1
    u = df.pivot(index=IDS,columns="group",values="unstable").astype(bool)
    y = df.pivot(index=IDS,columns="group",values="success").astype(float)
    f = df.pivot(index=IDS,columns="group",values="end_frame")
    onset = df[df.group == "O"].set_index(IDS).onset_frame.reindex(y.index)
    assert not y.isna().any().any()
    # The original successful plan is privileged. Any failure on the
    # first pulse tick itself is counted, even if no switch was possible.
    original = y.O.eq(1)
    before = f.ge(onset,axis=0).all(axis=1)
    eligible = original & before & ~u.any(axis=1)
    def one_table(mat):
        effects = mat[["S0","S1","L0","L1","Y0","Y1"]].copy()
        for g in ["S","L","Y"]:
            effects[g+"cost"] = mat[g+"0"] - mat[g+"1"]
        for a,b in [("L","S"),("L","Y"),("Y","S")]:
            effects[a+"1-"+b+"1"] = mat[a+"1"] - mat[b+"1"]
            effects[a+"0-"+b+"0"] = mat[a+"0"] - mat[b+"0"]
            effects[a+b+"_interaction"] = effects[b+"cost"] - effects[a+"cost"]
        ci = bootstrap(effects.to_numpy(),strata_for(mat.index),repeats)
        return [dict(metric=g,n=len(effects),count=int(effects[g].sum()),estimate=float(effects[g].mean()),
                     lo=float(ci[0,j]),hi=float(ci[1,j])) for j,g in enumerate(effects.columns)]
    pulse = dict(n=len(y), original=int(original.sum()), eligible=int(eligible.sum()),
                 pre_failure=int((original & ~before).sum()), unstable_any=int(u.any(axis=1).sum()),
                 full=one_table(y[eligible]), all_worlds=one_table(y[~u.any(axis=1)]),
                 half_sec=one_table(f.ge(onset+25,axis=0).astype(float)[eligible]),
                 one_sec=one_table(f.ge(onset+50,axis=0).astype(float)[eligible]))
    sub = df.set_index(IDS).join(eligible.rename("eligible"))
    bytime = []
    for (arm,quarter), group in sub[sub.eligible].groupby(["group","quarter"]):
        bytime.append(dict(arm=arm,quarter=int(quarter),n=len(group),success=int(group.success.sum()),
                           rate=float(group.success.mean())))
    pulse["bytime"] = bytime
    # Conditional on a common risk set for descriptive short-horizon responses.
    # Only interpret the final binary effects as primary pulse outcomes.
    response = []
    if (path/"L1_response.npz").exists():
        world_id = df[df.group == "O"].set_index(IDS).world.reindex(y.index)
        for g in ("S1","L1","Y1","L0","Y0"):
            v = numpy_dict(path/(g+"_response.npz"))["rms_delta_rad"]
            for k in (0,1,2,3,4,5,10,15,20,25,50):
                common = eligible & f.ge(onset+k,axis=0).all(axis=1)
                z = v[(onset[common]+49+k).astype(int).to_numpy(),world_id[common].astype(int).to_numpy()]
                if z.size:
                    response.append(dict(group=g,t_ms=k*20,n=int(z.size),rms_rad=float(np.mean(z))))
    pulse["responses"] = response
    return pulse, eligible


def main_run(root, out, repeats, phases=None):
    out.mkdir(parents=True, exist_ok=True)
    bank = verify_bank(root)
    csv(out/"donors.csv", bank)
    official = [read(root/"official"/f"d{d}.json") for d in (0,1)]
    result = dict(bootstrap_reps=repeats, bootstrap_seed=BOOT_SEED, official=official, bank=bank, audit=[])
    expected = dict(main={42,137,2026},mechanism={6061},pulse={6607},gate={7117})
    for kind in ARMS:
        if phases is not None and kind not in phases:
            continue
        if not (root/kind).is_dir():
            continue
        paths = sorted(p.parent for p in (root/kind).glob("s*_d*/complete.json"))
        if not paths:
            continue
        rows, meta, audits = [], [], []
        for path in paths:
            detail, check = get_batch(root,path,kind)
            result["audit"].append(check)
            audits.append(check)
            rows.append(detail)
            meta.append(read(path/"meta.json"))
        raw = pd.concat(rows,ignore_index=True).sort_values(KEYS).reset_index(drop=True)
        assert not raw.duplicated(KEYS).any()
        assert set(raw.seed.unique()) == expected[kind]
        levels = [0] if kind=="pulse" else [0,1]
        assert set(raw.d.unique()) == set(levels)
        assert len(paths) == len(levels)*len(expected[kind])
        assert raw.groupby(["d",*IDS]).size().eq(len(ARMS[kind])).all()
        assert raw.groupby(["d","seed","world"])["clip"].nunique().eq(1).all()
        assert len(set(a["world_sha"] for a in audits)) == len(expected[kind])
        assert all(len({a["world_sha"] for a in audits if a["seed"] == seed})==1 for seed in expected[kind])
        data = tables(raw)
        if kind == "main":
            data["pairs"] = paired(raw,[("B","A"),("C","B"),("C","A")],repeats)
            data["disturbance"] = by_perturbation(raw,repeats)
            data["physical"] = robustness_tables(raw)
            data["energy"] = residual_energy(paths)
            csv(out/"physics_bins.csv", data["physical"])
            csv(out/"residual_energy.csv",data["energy"])
            csv(out/"disturbance_effects.csv",data["disturbance"])
        if kind == "mechanism":
            data["pairs"] = paired(raw,[("C","B"),("C","P"),("C","J"),("C","R"),("C","M"),("P","B"),("J","B"),("M","B"),("R","B")],repeats)
            data["disturbance"] = by_perturbation(raw,repeats)
            csv(out/"mechanism_disturbance_effects.csv",data["disturbance"])
            alternatives = []
            for (d,clip,donor), sample in raw[raw.group=="R"].groupby(["d","clip","donor_row"]):
                alternatives.append(dict(d=int(d),clip=clip,donor=int(donor),**summarize(sample)))
            csv(out/"alternate_replays.csv", alternatives)
        if kind == "gate":
            data["pairs"] = paired(raw,[("BC","B"),("C","CB"),("C","BC"),("CB","B"),("B","H"),
                                          ("B","Z"),("B","Lag"),("C","B")],repeats)
        if kind == "pulse":
            data["pulse"],eligible=pulse_table(raw,repeats,paths[0])
            raw=raw.join(eligible.rename("eligible"),on=IDS)
            for key in ("full","all_worlds","half_sec","one_sec","bytime","responses"):
                csv(out/("pulse_"+("eligible" if key=="full" else key)+".csv"),data["pulse"][key])
        result[kind] = data
        csv(out/(kind+"_trials.csv"),raw)
        for k in ["full","byclip","byseed","pairs"]:
            if k in data:
                csv(out/(kind+"_"+k+".csv"),data[k])
        print(kind,[(s["d"],s["group"],s["successes"],s["trials"],round(s["survival"],4)) for s in data["full"]])
    write(out/"summary.json",result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--bootstrap",type=int,default=10000)
    a=ap.parse_args()
    main_run(a.root,a.out,a.bootstrap)


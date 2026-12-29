"""Secondary descriptive diagnostics. Run after analyze.py from the archive root."""
from pathlib import Path
import argparse
import re
import numpy as np
import pandas as pd
from analyze import CLIPS, IDS, read, write, csv, sha, digest, numpy_dict, paired, bootstrap, strata_for


def paired_details(df, reps):
    clip_effects, starts, seeds = [], [], []
    for (d, clip), a in df.groupby(["d", "clip"]):
        clip_effects.extend([dict(clip=clip,**e) for e in paired(a,[("C","B"),("B","A")],reps)])
    for (d, seed), a in df.groupby(["d","seed"]):
        seeds.extend([dict(seed=int(seed),**e) for e in paired(a,[("C","B"),("B","A")],reps)])
    for d, a in df.groupby("d"):
        win = a.pivot(index=IDS,columns="group",values="success").astype(float)
        unstable = a.pivot(index=IDS,columns="group",values="unstable").astype(bool)
        end = a.pivot(index=IDS,columns="group",values="end_frame")
        for g in ("ABC","BC"):
            labels=list(g)
            valid=~unstable[labels].any(axis=1)
            ready=end[labels].ge(0).all(axis=1)
            val=win[valid & ready][labels].copy()
            val["C-B"]=val.C-val.B
            ci=bootstrap(val.to_numpy(),strata_for(val.index),reps)
            starts.extend([dict(d=int(d), arms=g, group=j,n=int(len(val)),pool=int(valid.sum()),
                                count=int(val[j].sum()),rate=float(val[j].mean()),lo=float(ci[0,k]),hi=float(ci[1,k]))
                           for k,j in enumerate(val.columns)])
    return clip_effects, seeds, starts


def check_trace(root, p, meta, j, clip, g):
    tr=numpy_dict(p/clip/g/"trace.npz")
    ticks=meta["lengths"][j]+49
    action=tr["action"].astype("d")
    assert action.shape==(ticks,meta["examples"],22)
    assert np.isfinite(action).all()
    ema=np.zeros(action.shape[1:])
    maxerr=0.
    for k in range(ticks):
        ema=.7*ema+.3*np.clip(.5*action[k],-.6,.6)
        maxerr=max(maxerr,float(np.abs(ema-tr["eff"][k]).max()))
    assert maxerr<3e-7
    src=numpy_dict(root/"bank"/"tapes"/(clip+".npz"))
    assert np.array_equal(tr["qref"],src["ref"])
    start=j*meta["per_clip"]
    with np.load(p/"worlds.npz",allow_pickle=False) as w:
        bias=w["encoder_bias"][start:start+action.shape[1]]
    # Actual joint targets are either the filtered target after bias
    # correction or, during a freeze, the previous per-joint target.
    expected=tr["qref"][:,None,:]+tr["eff"]-bias[None]
    actual=tr["cmd"]
    assert np.isfinite(actual).all()
    assert np.array_equal(actual[0],expected[0])
    if meta["disturbance"]==0:
        assert np.array_equal(actual,expected)
    else:
        assert np.all((actual[1:]==expected[1:]) | (actual[1:]==actual[:-1]))
    if g=="A":
        assert not np.any(action)
    if g=="B":
        assert (action==src["raw"][:,None,:]).all()
        assert (tr["eff"]==src["filtered"][:,None,:]).all()
    if g in ("BC","H","Lag","Z"):
        assert (action[:49]==src["raw"][:49,None,:]).all()
    if g=="CB":
        own=numpy_dict(p/"C_hold.npz")["raw"]
        start=j*meta["per_clip"]
        assert np.array_equal(action[:49],own[:,start:start+action.shape[1]])
        assert (action[49:]==src["raw"][49:,None,:]).all()
    if g=="Z":
        assert not action[49:].any()
    if g=="Lag":
        assert (action[49:54]==src["raw"][49]).all()
        assert (action[54:]==src["raw"][49:-5,None,:]).all()
    if g=="H":
        assert (action[49:]==2*src["filtered"][48]).all()
    if g=="M":
        assert (action==src["action_mean"][:,None,:]).all()
    if g=="R":
        z=numpy_dict(root/"bank"/"alternates"/(clip+".npz"))
        assigned=numpy_dict(p/clip/g/"trials.npz")["alt_row"]
        for i in range(meta["examples"]):
            col=z["rows"].tolist().index(assigned[i])
            assert np.array_equal(action[:,i],z["raw"][:,col])
    return maxerr


def check_raw(root, srcdir, logs, summary):
    runs=[]
    assert sha(srcdir/"abc_eval.py")==read(root/"bank"/"meta.json")["script"]
    for a in summary["audit"]:
        code=f's{a["seed"]}_d{a["d"]}'
        kind=a["phase"]
        p=root/kind/code
        meta=read(p/"meta.json")
        for fname, expected in meta["scripts"].items():
            assert sha(srcdir/fname)==expected,f"Code mismatch in {fname}"
        if kind=="gate":
            assert read(p/"gate.json")["script"]==sha(srcdir/"gate_eval.py")
        if kind=="pulse":
            assert read(p/"intervention.json")["script"]==sha(srcdir/"pulse_eval.py")
            pulse=numpy_dict(p/"pulse.npz")
            assert digest(pulse["force"])==read(p/"intervention.json")["sha"]
            for arm in ("S1","Y1","L1"):
                target=pulse["force"]
                expected_sha=read(p/(arm+"_pulse.json"))["composer_sha"]
                assert expected_sha in (digest(target),digest(target+np.float32(0)))
            off=np.arange(pulse["force"].shape[0])[:,None]-pulse["onset_tick"]
            assert np.array_equal(pulse["onset_tick"],pulse["onset_frame"]+49)
            assert np.array_equal(pulse["onset_frame"],np.repeat(meta["lengths"],meta["per_clip"])*pulse["quarter"]//4)
            assert np.allclose(np.linalg.norm(pulse["direction"],axis=1),1)
            assert np.allclose(pulse["mass_kg"].ravel()*1000,numpy_dict(p/"worlds.npz")["mass_g"])
            shape=np.where((off>=0)&(off<pulse["width"]),.02**(off.clip(0)/pulse["width"]),0)
            mag=shape*pulse["magnitude"]*pulse["gravity"]*pulse["mass_kg"].ravel()
            assert np.allclose(mag[:,:,None]*pulse["direction"][None,:,:],pulse["force"],rtol=1e-6,atol=1e-7)
        max_err=max(check_trace(root,p,meta,j,c,g) for j,c in enumerate(CLIPS) for g in meta["groups"])
        item=dict(batch=kind+"_"+code,groups=meta["groups"],n=meta["n"],sample_rows=meta["examples"],trace_ema_max_abs=max_err)
        runs.append(item)
    warnings=[]
    for name in ["official0","official1","bank"]+[r["batch"] for r in runs]:
        path=logs/(name+".log")
        if not path.exists():
            continue
        text=path.read_text(errors="replace")
        assert not re.search("Traceback \\(most recent call last\\)",text)
        warnings.append(dict(batch=name,epa=text.count("Warning: EPA horizon"),bytes=path.stat().st_size))
    return runs,warnings


def diagnostics(top, root, out, logs):
    summary=read(out/"summary.json")
    main=pd.read_csv(out/"main_trials.csv",encoding="utf-8-sig")
    clips,seeds,ready=paired_details(main,summary["bootstrap_reps"])
    runs,warnings=check_raw(root,top,logs,summary)
    example=main.query('d==0 and seed==42 and world==256').sort_values('group')
    assert example.group.tolist()==list("ABC") and set(example["clip"])=={"clip_002"}
    case=example[["group","world","clip","mass_g","length_mm","diameter_mm","success","end_frame","pos_end_cm",
                  "tilt_end_deg","pen_pos_limit","pen_tilt_limit","dropped"]].to_dict("records")
    result=dict(clip_pairs=clips,seed_pairs=seeds,entered=ready,trace_checks=runs,solver_warnings=warnings,case=case)
    for name,rows in result.items():
        csv(out/(name+".csv"),rows)
    write(out/"diagnostics.json",result)
    print("Validated",len(runs),"batches and",len(clips),"clip contrasts")
    print("max EMA absolute difference",max(r["trace_ema_max_abs"] for r in runs))
    print("EPA warnings by run",[(w["batch"],w["epa"]) for w in warnings])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--logs",type=Path,default=Path("logs"))
    p.add_argument("--out",type=Path,default=Path("tables"))
    a=p.parse_args()
    diagnostics(Path(__file__).parent,a.root,a.out,a.logs)


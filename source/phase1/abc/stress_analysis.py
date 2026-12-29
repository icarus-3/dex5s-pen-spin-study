"""Validate the independent force series and estimate paired changes vs sham."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from analyze import (CLIPS, IDS, bootstrap, csv, digest, get_batch, numpy_dict, read, sha, strata_for, write)
from diagnostics import check_trace
import stress_design as plan


def estimates(y,eligible,repeats):
    z=y[eligible]
    assert len(z) and z.notna().all().all()
    effects={}
    for code in plan.CODES:
        for arm in "SLY":
            effects[code,arm]=z[arm+code]
        for a,b in (("L","S"),("L","Y"),("Y","S")):
            raw=z[a+code]-z[b+code]
            sham=z[a+"0"]-z[b+"0"]
            effects[code,a+b+"_raw"]=raw
            effects[code,a+b+"_adjusted"]=raw-sham
    data=np.column_stack(list(effects.values()))
    ci=bootstrap(data,strata_for(z.index),repeats)
    return [dict(g=int(code)/10,metric=label,n=len(z),count=int(data[:,j].sum()),
                 estimate=float(data[:,j].mean()),lo=float(ci[0,j]),hi=float(ci[1,j]))
            for j,(code,label) in enumerate(effects)]


def compare(root, out, logs, repeats):
    src=Path(__file__).parent
    p=root/"stress"/"s9209_d0"
    info=read(p/"series.json")
    assert info["script"]==sha(src/"stress_eval.py") and info["design"]==sha(src/"stress_design.py")
    assert info["protocol"]==sha(src/"stress_protocol.md")
    assert read(p/"intervention.json")["script"]==sha(src/"pulse_eval.py")
    assert tuple(info["levels"])==plan.LEVELS and tuple(info["groups"])==plan.ORDER
    meta=read(p/"meta.json")
    assert tuple(meta["groups"])==plan.ORDER and meta["disturbance"]==0 and meta["seed"]==9209
    assert meta["n"]==1280 and meta["per_clip"]==128
    for name,h in meta["scripts"].items():
        assert sha(src/name)==h
    df,a=get_batch(root,p,"stress",allowed=plan.ORDER)
    pulse=numpy_dict(p/"pulse.npz")
    assert digest(pulse["force"])==read(p/"intervention.json")["sha"]
    assert np.array_equal(pulse["onset_frame"],pulse["onset_tick"]-49)
    assert np.array_equal(pulse["onset_frame"],np.repeat(meta["lengths"],128)*pulse["quarter"]//4)
    assert pulse["width"]==15 and pulse["magnitude"]==1.5
    assert np.allclose(pulse["mass_kg"].reshape(-1)*1000,numpy_dict(p/"worlds.npz")["mass_g"])
    assert np.allclose(np.linalg.norm(pulse["direction"],axis=1),1)
    t=np.arange(meta["ticks"])[:,None]-pulse["onset_tick"]
    profile=np.where((t>=0)&(t<15),.02**(np.maximum(t,0)/15),0)
    expected=(profile*pulse["mass_kg"].ravel()*1.5*pulse["gravity"])[:,:,None]*pulse["direction"][None,:,:]
    assert np.allclose(expected,pulse["force"],rtol=1e-6,atol=1e-7)
    checks=[]
    first=read(p/"O_pulse.json")
    for g in plan.ORDER:
        note=read(p/(g+"_pulse.json"))
        ratio=plan.factor(g)
        for k in ("baseline_raw_sha","baseline_filtered_sha","baseline_pen_sha"):
            assert note[k]==first[k]
        assert note["raw_prefix_max_error"]==note["filtered_prefix_max_error"]==0
        assert note["solver_max_error_N"]<1e-4 and note["composer_max_error_N"]<1e-5
        if ratio>0:
            # The force composer canonicalizes IEEE -0.0 to +0.0.
            expected_force=pulse["force"]*np.float32(ratio)
            assert note["composer_sha"] in (digest(expected_force),digest(expected_force+np.float32(0)))
        else:
            assert note["peak_applied_N"]==0.
        delta=numpy_dict(p/(g+"_response.npz"))["rms_delta_rad"]
        assert np.all(delta[t<=0]==0.)
        if g.startswith("S") or g=="O":
            assert np.all(delta==0.)
        trace_err=max(check_trace(root,p,meta,j,c,g) for j,c in enumerate(CLIPS))
        checks.append(dict(group=g,peak_g=ratio*1.5,solver_max_error_N=note["solver_max_error_N"],
                           composer_max_error_N=note["composer_max_error_N"],peak_applied_N=note["peak_applied_N"],
                           sample_control_max_error_rad=trace_err))
    for k in ("quarter","onset_frame"):
        df[k]=pulse[k][df.world.to_numpy()]
    df["peak_g"]=df.group.map(lambda g:plan.factor(g)*1.5)
    df["mode"]=df.group.map(lambda g:g[:1])
    df["d"]=0
    y=df.pivot(index=IDS,columns="group",values="success").astype(float)
    u=df.pivot(index=IDS,columns="group",values="unstable").astype(bool)
    f=df.pivot(index=IDS,columns="group",values="end_frame")
    onset=df[df.group=="O"].set_index(IDS).onset_frame.reindex(y.index)
    original=y.O.eq(1)
    before=f.ge(onset,axis=0).all(axis=1)
    eligible=original & before
    stable=~u.any(axis=1)
    streams=dict(eligible=eligible,stable=eligible & stable,all_worlds=eligible|~eligible)
    outcome=dict(n=len(y),original=int(original.sum()),eligible=int(eligible.sum()),pre_failure=int((original&~before).sum()),
                 unstable_any=int((~stable).sum()),repeats=repeats,audit=a,checks=checks)
    discordance=[]
    for k,v in streams.items():
        outcome[k+"_results"]=estimates(y,v,repeats)
        csv(out/f"stress_{k}.csv",outcome[k+"_results"])
        audit={(e["g"],e["metric"]):e["count"] for e in outcome[k+"_results"]}
        sub=y[v]
        for code,g in zip(plan.CODES,plan.LEVELS):
            for first,second in ("LS","LY","YS"):
                x=sub[first+code].to_numpy(dtype=bool)
                z=sub[second+code].to_numpy(dtype=bool)
                better=int((x & ~z).sum())
                worse=int((~x & z).sum())
                net=better-worse
                sham=audit[0.,first+second+"_raw"]
                assert net==audit[g,first+second+"_raw"]
                assert net-sham==audit[g,first+second+"_adjusted"]
                discordance.append(dict(sample=k,g=g,contrast=first+"-"+second,n=len(sub),better=better,worse=worse,
                       both_success=int((x & z).sum()),both_fail=int((~x & ~z).sum()),net_count=net,
                       sham_net_count=sham,adjusted_count=net-sham))
    csv(out/"stress_discordance.csv",discordance)
    outcome["discordance"]=discordance
    outcome["epa"]=(logs/"stress_s9209_d0.log").read_text(errors="replace").count("Warning: EPA horizon")
    write(out/"stress.json",outcome)
    csv(out/"stress_checks.csv",checks)
    df=df.join(eligible.rename("eligible"),on=IDS)
    csv(out/"stress_trials.csv",df)
    print("Strength series",outcome["eligible"],"of",outcome["n"],"eligible, any instability",outcome["unstable_any"])
    print(pd.DataFrame(outcome["eligible_results"]).pivot(index="g",columns="metric",values="estimate").round(4).to_string())
    return outcome


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--logs",type=Path,default=Path("logs"))
    p.add_argument("--out",type=Path,default=Path("tables"))
    p.add_argument("--bootstrap",type=int,default=10000)
    a=p.parse_args()
    compare(a.root,a.out,a.logs,a.bootstrap)


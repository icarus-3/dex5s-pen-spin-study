"""Controlled within-world pen-mass contrasts. Run after analyze.py."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import (CLIPS, IDS, bootstrap, csv, digest, get_batch, numpy_dict, paired, read, sha,
                     strata_for, summarize, write)
from diagnostics import check_trace

LEVELS = (25,47.5,70)


def compare(root, out, logs, repeats):
    code=Path(__file__).parent
    studies=[]
    snapshots=[]
    checks=[]
    for grams in LEVELS:
        p=root/"mass"/f"m{grams}"
        m=read(p/"meta.json")
        note=read(p/"mass.json")
        assert note["script"]==sha(code/"mass_eval.py")
        assert note["target_g"]==grams and note["max_mass_err_g"]<1e-4
        assert m["disturbance"]==0 and m["seed"]==8123 and m["per_clip"]==128
        assert m["groups"]==list("ABC")
        for src,h in m["scripts"].items():
            assert sha(code/src)==h
        df,a=get_batch(root,p,"main")
        df["phase"]="mass"
        df["target_g"]=grams
        w=numpy_dict(p/"worlds.npz")
        assert np.max(np.abs(w["mass_g"]-grams))<1e-4
        inertia=numpy_dict(p/"inertia.npz")
        mass=grams/1000
        r=w["diameter_mm"]*.0005
        length=w["length_mm"]*.001
        ax=mass*r**2/2
        tr=mass*(3*r**2+length**2)/12
        expected=np.stack((ax,tr,tr),axis=1)[:,:,None]*np.eye(3)
        assert np.allclose(inertia["actual"],expected,rtol=2e-5,atol=1e-10)
        remainder=digest(*[v for k,v in w.items() if k!="mass_g"])
        assert remainder==note["others_sha"]
        for group in m["groups"]:
            snapshots.append(numpy_dict(p/(group+"_initial.npz")))
        trace_err=max(check_trace(root,p,m,j,c,g) for j,c in enumerate(CLIPS) for g in m["groups"])
        log=logs/(f"mass_m{grams}.log")
        checks.append(dict(target_g=grams,other_hash=remainder,max_mass_error_g=note["max_mass_err_g"],
                           max_inertia_error=note["max_inertia_err"],control_error=trace_err,
                           epa=log.read_text(errors="replace").count("Warning: EPA horizon") if log.exists() else None,
                           age=read(p/"A_audit.json")["camera_age_sha"],rng=a["episode_rng_sha"],
                           force=a["force_sha"]))
        studies.append(df)
    for k in ("other_hash","age","rng","force"):
        assert len(set(c[k] for c in checks))==1
    state=max(float(np.max(np.abs(s["state"]-snapshots[0]["state"]))) for s in snapshots)
    obs=max(float(np.max(np.abs(s["obs0"]-snapshots[0]["obs0"]))) for s in snapshots)
    assert state<1e-6 and obs<1e-5,(state,obs)
    df=pd.concat(studies,ignore_index=True)
    assert not df.duplicated(["target_g","group",*IDS]).any()
    full=[]
    pairs=[]
    clips=[]
    for grams,cell in df.groupby("target_g"):
        for g,arm in cell.groupby("group"):
            full.append(dict(target_g=float(grams),group=g,**summarize(arm)))
            for clip,s in arm.groupby("clip"):
                clips.append(dict(target_g=float(grams),group=g,clip=clip,**summarize(s)))
        pairs.extend([dict(target_g=float(grams),**e) for e in paired(cell,[("C","B"),("B","A")],repeats)])
    y=df.pivot(index=IDS,columns=["target_g","group"],values="success").astype(float)
    stable=~df.pivot(index=IDS,columns=["target_g","group"],values="unstable").astype(bool).any(axis=1)
    assert not y.isna().any().any()
    y=y[stable]
    delta=y[70]-y[25]
    delta["(C-B)70-(C-B)25"]=delta.C-delta.B
    ci=bootstrap(delta.to_numpy(),strata_for(delta.index),repeats)
    changes=[dict(contrast=x,n=len(y),estimate=float(delta[x].mean()),lo=float(ci[0,j]),hi=float(ci[1,j]))
             for j,x in enumerate(delta.columns)]
    result=dict(full=full,pairs=pairs,clips=clips,changes=changes,checks=checks,max_state=state,max_obs=obs,
                repeats=repeats,n=len(y),unstable_any=int((~stable).sum()))
    for k in ("full","pairs","clips","changes","checks"):
        csv(out/f"mass_{k}.csv",result[k])
    csv(out/"mass_trials.csv",df)
    write(out/"mass.json",result)
    print("Controlled mass A/B/C",(len(df),"trials"),"max state & obs differences",state,obs)
    print(pd.DataFrame(full)[["target_g","group","successes","trials","rate","survival"]].to_string(index=False))
    print(changes)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--logs",type=Path,default=Path("logs"))
    p.add_argument("--out",type=Path,default=Path("tables"))
    p.add_argument("--bootstrap",type=int,default=10000)
    x=p.parse_args()
    compare(x.root,x.out,x.logs,x.bootstrap)


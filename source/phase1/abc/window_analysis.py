"""Exploratory tracking errors after a 1.5-weight pulse.

Designed after inspecting binary outcomes and command differences for seed
6607. Identical window applied unchanged to the new 9209 replicate. This is
descriptive because availability of the complete window can depend on treatment.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from analyze import read, write, csv, numpy_dict, CLIPS, bootstrap, strata_for

OFFSETS=np.arange(5,26) # 100--500 ms after the first affected tick; both ends included
GROUPS=("O","S0","S1","Y0","Y1","L0","L1")


def analyze_window(where,reps):
    meta=read(where/"meta.json")
    assert meta["seed"] in (6607,9209) and meta["n"]==1280 and meta["per_clip"]==128
    pulses=numpy_dict(where/"pulse.npz")
    assert pulses["magnitude"]==1.5 and pulses["width"]==15
    seed=meta["seed"]
    onset=pulses["onset_tick"]
    indices=np.arange(len(onset))
    steps=onset[:,None]+OFFSETS[None,:]
    labels=[(seed,c,r) for c in CLIPS for r in range(meta["per_clip"])]
    measurements={k:{} for k in ("pos_cm","tilt_deg","rms_delta_rad")}
    success={}
    final={}
    flag={}
    for group in GROUPS:
        tag=group+"5" if seed==9209 and group.endswith("1") else group
        pieces=[numpy_dict(where/c/tag/"trials.npz") for c in CLIPS]
        success[group]=np.concatenate([p["success"] for p in pieces])
        final[group]=np.concatenate([p["last_tick"] for p in pieces])
        flag[group]=np.concatenate([p["unstable"] for p in pieces])
        for key in ["pos_cm","tilt_deg"]:
            per_clip=[]
            for j,a in enumerate(pieces):
                step=steps[j*128:(j+1)*128]
                per_clip.append(a[key][step,np.arange(128)[:,None]])
            measurements[key][group]=np.concatenate(per_clip)
        v=numpy_dict(where/(tag+"_response.npz"))["rms_delta_rad"]
        measurements["rms_delta_rad"][group]=v[steps,indices[:,None]]
    last=np.min(list(final.values()),axis=0)
    stable=~np.any(list(flag.values()),axis=0)
    eligible=success["O"] & (last>=onset) & stable
    ok=eligible & (last>=onset+OFFSETS.max())
    strata=strata_for(labels)[ok]
    output=[]
    raw=pd.DataFrame(labels,columns=["seed","clip","row"])
    raw["eligible"]=eligible
    raw["complete_window"]=ok
    for k,block in measurements.items():
        z={g:v[ok].astype("d").mean(1) for g,v in block.items()}
        assert np.isfinite(np.column_stack(list(z.values()))).all()
        for g in GROUPS:
            raw.loc[ok,k+"_"+g]=z[g]
        for g in "SLY":
            z[g+"_change"]=z[g+"1"]-z[g+"0"]
        # Positive error reduction means less extra error in L than S or Y.
        if k!="rms_delta_rad":
            z["LS_error_reduction"]=z["S_change"]-z["L_change"]
            z["LY_error_reduction"]=z["Y_change"]-z["L_change"]
        else:
            z["LY_signal_change"]=z["L_change"]-z["Y_change"]
        vals=np.column_stack(list(z.values()))
        ci=bootstrap(vals,strata,reps)
        for j,key in enumerate(z):
            output.append(dict(seed=seed,metric=k,quantity=key,n=int(ok.sum()),estimate=float(vals[:,j].mean()),
                               lo=float(ci[0,j]),hi=float(ci[1,j])))
    return dict(seed=seed,original=int(success["O"].sum()),eligible=int(eligible.sum()),
                complete=int(ok.sum()),t0_ms=100,t1_ms=500,reps=reps,estimates=output),raw


def compare(root,out,reps,include_stress):
    entries=[root/"pulse"/"s6607_d0"]
    if include_stress:
        entries.append(root/"stress"/"s9209_d0")
    audits=[]
    dfs=[]
    for p in entries:
        summary,df=analyze_window(p,reps)
        dfs.append(df)
        audits.append(summary)
    write(out/"response_window.json",audits)
    table=pd.DataFrame([r for a in audits for r in a["estimates"]])
    csv(out/"response_window.csv",table)
    csv(out/"response_window_trials.csv",pd.concat(dfs,ignore_index=True))
    print("Window analysis, eligible/complete:",[(s["seed"],s["eligible"],s["complete"]) for s in audits])
    print(table[table.quantity.str.endswith("error_reduction")].round(5).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("tables"))
    p.add_argument("--bootstrap",type=int,default=10000)
    x=p.parse_args()
    compare(x.root,x.out,x.bootstrap,(x.root/"stress"/"s9209_d0"/"complete.json").exists())


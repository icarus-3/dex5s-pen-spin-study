"""Compare seed 42 with original and increased EPA horizon capacity, without pooling repeats."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from analyze import (CLIPS, IDS, csv, get_batch, numpy_dict, paired, read, sha, tables, write)
from diagnostics import check_trace


def compare(root, out, logs, repeats):
    src=Path(__file__).parent
    batch=[]
    changes=[]
    checks=[]
    for d in (0,1):
        sub=f"s42_d{d}"
        first=root/"main"/sub
        new=root/"sensitivity"/sub
        info=read(new/"capacity.json")
        assert info["capacity"]==64 and info["original_capacity"]==24
        assert info["script"]==sha(src/"solver_check.py")
        meta=read(new/"meta.json")
        for name,h in meta["scripts"].items():
            assert sha(src/name)==h
        key=("groups","seed","per_clip","reset_seed","n","checkpoint","world_clip_ids","donors")
        assert all(read(first/"meta.json")[k]==meta[k] for k in key)
        original,oa=get_batch(root,first,"main")
        other,na=get_batch(root,new,"main")
        assert oa["world_sha"]==na["world_sha"]
        other["phase"]="sensitivity"
        batch.append(other)
        for g in "ABC":
            x,y=[read(p/(g+"_audit.json")) for p in (first,new)]
            for k in ("worlds_sha","forces_sha","freeze_sha","camera_age_sha","rng_end_sha","frame_sha"):
                assert x[k]==y[k]
            a,b=[numpy_dict(p/(g+"_initial.npz")) for p in (first,new)]
            init=float(np.max(np.abs(a["state"]-b["state"])))
            obs=float(np.max(np.abs(a["obs0"]-b["obs0"])))
            assert init<1e-6 and obs<1e-5
            z=numpy_dict(new/(g+"_overflow.npz"))
            mask=y["intervention"]["epa_bit"]
            epa=int(((z["flags"] & mask)!=0).any(axis=0).sum())
            assert epa==y["intervention"]["epa_worlds"]
            maxerr=max(check_trace(root,new,meta,j,c,g) for j,c in enumerate(CLIPS))
            o=original[original.group==g].set_index(IDS)
            s=other[other.group==g].set_index(IDS)
            assert o.index.equals(s.index)
            ok=~(o.unstable|s.unstable)
            a,b=o.success[ok],s.success[ok]
            old=int(a.sum())
            adj=int(b.sum())
            changes.append(dict(d=d,group=g,n=int(ok.sum()),n_orig=old,n_large=adj,
                                rate_orig=float(a.mean()),rate_large=float(b.mean()),change=float(b.mean()-a.mean()),
                                changed=int((a!=b).sum()),orig_only=int((a & ~b).sum()),large_only=int((b & ~a).sum())))
            checks.append(dict(d=d,group=g,state_err=init,obs_err=obs,trace_ema_maxerr=maxerr,
                               epa_worlds_any_tick=epa,overflow_worlds_any_tick=int((z["flags"]!=0).any(0).sum())))
    samples=pd.concat(batch,ignore_index=True)
    res=tables(samples)
    res["changes"]=changes
    res["checks"]=checks
    res["pairs"]=paired(samples,[("C","B"),("B","A")],repeats)
    res["warnings"]={kind+str(d):(logs/f"{kind}_s42_d{d}.log").read_text(errors="replace").count("Warning: EPA horizon")
                     for d in (0,1) for kind in ("main","sensitivity")}
    write(out/"sensitivity.json",res)
    for key in ("full","byclip","changes","checks","pairs"):
        csv(out/f"sensitivity_{key}.csv",res[key])
    csv(out/"sensitivity_trials.csv",samples)
    print(pd.DataFrame(changes).to_string(index=False))
    print("EPA warnings",res["warnings"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--logs",type=Path,default=Path("logs"))
    p.add_argument("--out",type=Path,default=Path("tables"))
    p.add_argument("--bootstrap",type=int,default=10000)
    a=p.parse_args()
    compare(a.root,a.out,a.logs,a.bootstrap)


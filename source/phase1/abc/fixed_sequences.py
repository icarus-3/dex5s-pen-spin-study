"""Export the *actual* ten B tapes in long form, including their negative frames."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import CLIPS, csv, digest, numpy_dict, read


def filter_commands(raw):
    """The float64 pathway is for independent numeric checks, never fed to the actor."""
    scaled=np.clip(.5*raw.astype("d"),-.6,.6)
    z=np.zeros_like(scaled)
    for i in range(len(z)):
        z[i]=.7*z[i-1]+.3*scaled[i]
    return z


def export(root,out):
    meta=read(root/"bank"/"meta.json")
    joints=meta["joints"]
    assert meta["seed"]==314159 and meta["disturbance"]==0 and len(joints)==22
    assert meta["control_hz"]==50
    for f in (root/"main").glob("*/meta.json"):
        assert read(f)["joints"]==joints
    pieces=[]
    for clip in CLIPS:
        s=numpy_dict(root/"bank"/"tapes"/(clip+".npz"))
        frames=s["frame"]
        n=len(frames)
        assert np.array_equal(frames,np.arange(-49,n-49))
        assert s["raw"].shape==s["filtered"].shape==(n,len(joints))
        assert digest(s["raw"])==str(s["source_action_sha"])
        assert digest(s["ref"])==str(s["ref_sha"])
        assert float(np.max(abs(filter_commands(s["raw"])-s["filtered"])))<3e-7
        m=filter_commands(s["action_mean"])
        deviation=np.sqrt(np.mean((m-s["filtered"])**2))
        assert abs(float(deviation)-float(s["rms_to_mean"].min()))<2e-7
        t,j=np.indices((n,len(joints))).reshape(2,-1)
        pieces.append(pd.DataFrame(dict(clip=clip,donor_row=int(s["row"]),tick=t,frame=frames[t],
              time_s=frames[t].astype("d")/50,joint_index=j,joint=np.asarray(joints)[j],
              ref_rad=s["ref"].ravel(),raw_action=s["raw"].ravel(),filtered_rad=s["filtered"].ravel(),
              mean_filtered_rad=m.ravel(),donor_target_rad=s["target"].ravel())))
    table=pd.concat(pieces,ignore_index=True)
    assert not table.duplicated(["clip","frame","joint_index"]).any()
    dest=out/"fixed_sequences.csv"
    csv(dest,table)
    reloaded=pd.read_csv(dest,encoding="utf-8-sig")
    assert len(table)==len(reloaded)
    for k in ["ref_rad","raw_action","filtered_rad","donor_target_rad"]:
        assert np.array_equal(reloaded[k].to_numpy(dtype=np.float32),table[k].to_numpy())
    print(f"PASS {len(table):,} joint samples, {len(table)//22:,} control frames across {len(CLIPS)} fixed B tapes.")


def compare_successes(root,out):
    """Compare the independent B and M sequences to *successful* C controls.

    Uncentered mean-square deviation from an external series b is recovered
    exactly from E[(C-b)^2]=Var(C)+(E[C]-b)^2, up to saved float32 rounding.
    This comparison uses entire motion tapes, even if a given B trial ended early.
    No same-run C trajectory is used to choose or tune b.
    """
    joints=read(root/"bank"/"meta.json")["joints"]
    rows=[]
    by_joint=[]
    files=sorted((root/"main").glob("s*_d*/complete.json"))
    assert len(files)==6
    for d in (0,1):
        paths=[z.parent for z in files if read(z.parent/"meta.json")["disturbance"]==d]
        assert len(paths)==3
        for clip in CLIPS:
            source=numpy_dict(root/"bank"/"tapes"/(clip+".npz"))
            b=source["filtered"][49:].astype("d")
            m=filter_commands(source["action_mean"])[49:]
            weights=[]
            estimates=[]
            for p in paths:
                z=numpy_dict(p/clip/"C"/"residual_stats.npz")
                mu=z["mean_eff"][49:].astype("d")
                sd=z["sd_eff"][49:].astype("d")
                assert mu.shape==sd.shape==b.shape==m.shape
                weights.append(int(z["n_success"]))
                assert weights[-1]==int(numpy_dict(p/clip/"C"/"trials.npz")["success"].sum())
                estimates.append(np.array([(sd**2+(mu-v)**2).mean(0) for v in (0.,b,m)]))
            ms=np.average(estimates,axis=0,weights=weights)
            def row(sq):
                a,bv,mv=np.degrees(np.sqrt(sq))
                return dict(d=d,clip=clip,n_success=sum(weights),frames=len(b),
                            C_rms_deg=float(a),C_minus_B_rms_deg=float(bv),C_minus_M_rms_deg=float(mv),
                            B_fractional_mse_reduction=float(1-sq[1]/sq[0]) if sq[0]>0 else None,
                            M_fractional_mse_reduction=float(1-sq[2]/sq[0]) if sq[0]>0 else None)
            rows.append(row(ms.mean(1)))
            by_joint.extend(dict(joint_index=j,joint=name,**row(ms[:,j])) for j,name in enumerate(joints))
    csv(out/"sequence_similarity.csv",rows)
    csv(out/"sequence_similarity_by_joint.csv",by_joint)
    print("C successes, motion-only RMS in degrees (equal-weight mean across clips)")
    print(pd.DataFrame(rows).groupby("d")[["C_rms_deg","C_minus_B_rms_deg","C_minus_M_rms_deg"]].mean().round(4).to_string())
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("tables"))
    a=p.parse_args()
    export(a.root,a.out)

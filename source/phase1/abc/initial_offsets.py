"""Recover the actual d1 reset offset relative to d0 for each matched primary world."""
import numpy as np
import pandas as pd
from analyze import CLIPS, csv, numpy_dict, read
from build_replay import unit, mul, inv, rotate


def transform(a,b):
    # Each row is [q(22), qdot(22), object position(3), xyzw(4),
    #              root twist(6), camera bias position(3), camera bias xyzw(4)].
    assert a.shape==b.shape and a.shape[1]==64
    assert np.max(abs(a[:,:44]-b[:,:44]))<1e-6
    assert np.max(abs(a[:,57:]-b[:,57:]))<1e-6
    qa=unit(a[:,47:51].astype("d"))
    qb=unit(b[:,47:51].astype("d"))
    p=rotate(inv(qa),b[:,44:47].astype("d")-a[:,44:47].astype("d"))*1e3
    q=mul(inv(qa),qb)
    # q and -q describe the same physical orientation. Choose the shorter rotation.
    q=np.where(q[:,3:]<0,-q,q)
    twist=np.degrees(2*np.arctan2(q[:,0],q[:,3]))
    lateral=np.linalg.norm(p[:,1:3],axis=1)
    swing=np.degrees(2*np.arcsin(np.linalg.norm(q[:,1:3],axis=1).clip(0,1)))
    return np.column_stack((p[:,0],twist,lateral,swing))


def export(root,out):
    main=pd.read_csv(out/"main_trials.csv",encoding="utf-8-sig")
    parts=[]
    for seed in sorted(main.seed.unique()):
        paths=[root/"main"/f"s{seed}_d{d}" for d in (0,1)]
        frames=[]
        for g in "ABC":
            a,b=[numpy_dict(path/(g+"_initial.npz"))["state"] for path in paths]
            x=transform(a,b)
            frames.append(x)
            assert (np.max(abs(x),axis=0)<[20.001,20.001,.001,.001]).all()
        delta=np.max(np.ptp(frames,axis=0),axis=0)
        assert (delta<.001).all(),delta
        n=read(paths[0]/"meta.json")["per_clip"]
        a=frames[0]
        parts.append(pd.DataFrame(dict(seed=int(seed),world=np.arange(len(a)),clip=np.repeat(CLIPS,n),
              row=np.arange(len(a))%n,slide_mm=a[:,0],twist_deg=a[:,1],lateral_mm=a[:,2],swing_deg=a[:,3])))
    offsets=pd.concat(parts,ignore_index=True)
    assert len(offsets)==7680 and not offsets.duplicated(["seed","world"]).any()
    samples=main[main.d==1].merge(offsets,on=["seed","world","clip","row"],validate="many_to_one")
    assert len(samples)==3*len(offsets) and not samples.unstable.any()
    rows=[]
    for key in ["slide_mm","twist_deg"]:
        for signed,edges in [(True,[-20,-10,0,10,20]),(False,[0,5,10,15,20])]:
            values=samples[key] if signed else abs(samples[key])
            band=pd.cut(values,edges,include_lowest=True,labels=False)
            assert not band.isna().any()
            for (i,g),sub in samples.groupby([band,"group"]):
                rows.append(dict(d=1,metric=key,signed=signed,lower=edges[i],upper=edges[i+1],
                                 group=g,trials=len(sub),successes=int(sub.success.sum()),
                                 rate=float(sub.success.mean())))
    # Retain one millionth of a millimetre/degree in the human-readable table.
    csv(out/"initial_offsets.csv",offsets.round(6))
    csv(out/"initial_profile.csv",rows)
    print("PASS  Actual d1 vs d0 offsets (mm and degrees), largest absolute values:",
          offsets.iloc[:,4:].abs().max().round(5).to_dict())


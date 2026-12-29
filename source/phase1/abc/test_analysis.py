"""Small deterministic tests for effect signs, world weighting and survival denominators."""
import numpy as np
import pandas as pd
import pytest

from analyze import (bootstrap, paired, by_perturbation, survival_points, wilson, pulse_table)


def example():
    rows=[]
    # C-only, B-only, both, neither. d1 removes the B-only success.
    for d in (0,1):
        for i in range(4):
            for g,win in (("A",False),("B",i==2 or (i==1 and d==0)),("C",i in (0,2))):
                rows.append(dict(d=d,group=g,seed=42,clip="clip_001",row=i,success=win,
                                 unstable=False,survival=1. if win else (0. if i==3 else .2),
                                 end_frame=99 if win else (20 if i!=3 else -1)))
    return pd.DataFrame(rows)


def test_pairs_and_instability():
    r=example()
    a,b=paired(r,[("C","B")],300)
    assert [a[k] for k in ("better","worse","both_success","both_fail")]==[1,1,1,1]
    assert a["net"]==0 and b["net"]==.25
    x=by_perturbation(r,300)
    assert next(k for k in x if k["group"].startswith("("))["net"]==.25
    r.loc[(r.group=="B") & (r.row==1),"unstable"]=True
    a,b=paired(r,[("C","B")],300)
    assert a["excluded"]==1 and a["n_pairs"]==3
    assert a["net"]==pytest.approx(1/3) and b["net"]==pytest.approx(1/3)
    z=survival_points(r[(r.group=="B") & (r.d==0)])
    assert len(z)==101 and (z[0],z[20],z[21],z[-1])==(2,2,1,1)


def test_fixed_strata_and_degenerate_ci():
    x=np.array([[1,.1],[1,.1],[-1,-.1]])
    s=np.array(["AA","AA","BB"])
    ci=bootstrap(x,s,300)
    assert np.allclose(ci,[[1/3,1/30],[1/3,1/30]])
    lo,hi=wilson(0,7680)
    assert lo<1e-12 and .00049<hi<.00051


def test_pulse_sham_correction(tmp_path):
    rows=[]
    # Failure at onset is included. Failure one tick before onset is ineligible.
    for i,cases in enumerate(({"O","S0","L0","L1","Y0"},{"O","L1"},set())):
        for arm in ("O","S0","L0","Y0","S1","L1","Y1"):
            win=arm in cases
            rows.append(dict(group=arm,seed=6607,clip="clip_001",row=i,world=i,success=win,
                             unstable=False,onset_frame=100,quarter=2,end_frame=199 if win else 100-int(i==1)))
    z,keep=pulse_table(pd.DataFrame(rows),100,tmp_path)
    assert z["original"]==2 and z["eligible"]==1 and z["pre_failure"]==1
    assert int(keep.sum())==1
    v={a["metric"]:a["estimate"] for a in z["full"]}
    assert v["S1"]==0 and v["L1"]==1
    assert v["LS_interaction"]==v["LY_interaction"]==1
    assert v["YS_interaction"]==0



def test_shared_row_draws():
    from analyze import resample_weights
    a=resample_weights("42/clip_001",256,500,20261228)
    b=resample_weights("42/clip_001",256,500,20261228)
    c=resample_weights("137/clip_001",256,500,20261228)
    assert np.array_equal(a,b) and not np.array_equal(b,c)
    assert (a.sum(axis=1)==256).all() and not a.flags.writeable
    assert np.abs(a.mean(axis=0)-1).max()<.25
    # All scores of the same pair are always multiplied by the same count.
    z=np.array([1.,0.,0.,0.,1.])
    ci=bootstrap(np.stack((z,1-z),axis=1),np.array(["cell"]*5),500)
    assert np.allclose(ci[:,0]+ci[::-1,1],1.)



def test_stress_levels_and_sham_adjustment():
    import stress_design as plan
    from stress_analysis import estimates
    assert plan.LEVELS==(0.,1.5,3.,6.,12.)
    assert [plan.factor("S"+k) for k in plan.CODES]==[0,1,2,4,8]
    idx=pd.MultiIndex.from_tuples([(9209,"clip_001",j) for j in range(4)],names=["seed","clip","row"])
    y=pd.DataFrame(1.,index=idx,columns=plan.ORDER)
    y["S0"]=[1,1,1,0]
    y["S120"]=[0,0,1,0]
    y["Y120"]=[0,1,1,1]
    rows=estimates(y,y.O==1,300)
    def get(g,metric):
        return next(r for r in rows if r["g"]==g and r["metric"]==metric)["estimate"]
    assert get(12,"LS_raw")==.75 and get(12,"LS_adjusted")==.5
    assert get(12,"LY_adjusted")==.25
    assert get(0,"LS_adjusted")==0



def test_relative_pen_offset_and_quaternion_equivalence():
    from initial_offsets import transform
    # Rotate the pen's local +X direction to global +Y. Apply a positive
    # axial twist but negate the quaternion in the second row.
    a=np.zeros((2,64))
    a[:,47:51]=[0,0,2**-.5,2**-.5]
    b=a.copy()
    b[:,45]=.012
    d=np.radians(7.5)
    b[:,47:51]=np.array([np.sin(d),np.sin(d),np.cos(d),np.cos(d)])/np.sqrt(2.)
    b[1,47:51]*=-1.
    x=transform(a,b)
    assert np.allclose(x,[[12,15,0,0]]*2,atol=1e-10)


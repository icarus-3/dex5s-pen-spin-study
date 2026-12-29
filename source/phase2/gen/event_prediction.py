"""Align the kinetic readout on the random pulse. No pulse examples are fitted."""
import argparse
from pathlib import Path
import numpy as np
from design import ROOT,CLIPS
import temporal as tm
import paired_motion as pm
from collect import csv,npz

STEPS=np.r_[[-10,-5,-2,-1],0:16,[20,25,30]]
FEATURES=['static','obs_action','hidden_action','diff_obs','diff_hidden','both_lags','oracle_velocity','true_velocity']

def run(root,out):
    n=16; size=n*len(CLIPS)
    onset=npz(root/'runs/kin18119_pulse12/pulse.npz')['onset_tick']
    t,w=tm.anchors(n)
    p=len(t)
    times=onset[None,:]+STEPS[:,None]
    ix=(np.r_[t,times.ravel()],np.r_[w,np.tile(np.arange(size),len(STEPS))])
    store=tm.load(root,keys=(*tm.JOBS[:4],'pulse12'),indices=ix)
    live=store['remain']>=1
    live[-1,:p]=False;live[[0,2,3],p:]=False
    both=live[1,p:]&live[4,p:]
    live[[1,4],p:]=both[None,:]
    a,b=np.where(live)
    tr=b<p
    assert np.all(a[tr]<4)
    c=np.asarray(CLIPS)[store['w'][b]//n]
    y=store['label'][a,0,b]
    assert np.isfinite(y).all()
    L=np.full((len(STEPS),size,len(FEATURES),2),np.nan,'f')
    for i,m in enumerate(FEATURES):
        pred=pm.predict(store,0,m,a,b,tr,c,y)
        assert np.isfinite(pred).all()
        errs=[]
        for k in (1,4):
            take=(~tr)&(a==k)
            assert np.array_equal(b[take]-p,np.flatnonzero(both))
            errs.append(pred[take]-y[take])
        L.reshape((-1,len(FEATURES),2))[both,i,:]=np.square((errs[1]-errs[0]).reshape(-1,2,3)).sum(-1)
    both=both.reshape(len(STEPS),size)
    assert np.array_equal(np.isfinite(L).all((2,3)),both)
    assert np.all(both[1:]<=both[:-1])
    fields=store['history'][[1,4],p:,0].reshape(2,len(STEPS),size,335)
    delta=fields[1]-fields[0]
    rms=lambda sl:np.sqrt(np.mean(np.square(delta[:,:,sl]),axis=-1))
    extra={'hand':rms(slice(91,135)),'visual':rms(slice(135,141)),'raw':rms(slice(163,185)),
           'eff_deg':np.degrees(rms(slice(185,207))),'hidden':rms(slice(207,335))}
    np.savez_compressed(out/'event_prediction.npz',loss=L,features=FEATURES,metrics=tm.Z,
        event_ticks=STEPS,onset=onset,include=both,**extra)
    boot=tm.boot_matrix(n).astype('d')
    rows=[];obs=[]
    for i,step in enumerate(STEPS):
        for cohort,keep in [('live',both[i]),('through600',both[-1])]:
            assert keep.any() and (keep<=both[i]).all()
            hdr=dict(step=int(step),ms=int(20*step),n=int(keep.sum()),cohort=cohort)
            obs.append(dict(**hdr,**{name:np.median(z[i,keep]) for name,z in extra.items()}))
            x=L[i,keep].astype('d')
            avg=x.mean(0)
            denom=boot[:,keep].sum(1)
            draw=(boot[:,keep]@x.reshape(len(x),-1)/denom[:,None]).reshape(-1,*avg.shape)
            for k,metric in enumerate(tm.Z):
                for j,f in enumerate(FEATURES):
                    gains=1-draw[:,j,k]/draw[:,0,k]
                    lo,hi=np.quantile(gains,[.025,.975])
                    rows.append(dict(**hdr,metric=metric,feature=f,skill=1-avg[j,k]/avg[0,k],
                                rmse=np.sqrt(avg[j,k]),lo=lo,hi=hi))
    csv(out/'event_prediction.csv',rows)
    csv(out/'event_response.csv',obs)
    print('Pulse readout',int(both[STEPS==0].sum()),int(both[-1].sum()))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path,default=ROOT/'tables')
    a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    run(a.data,a.out)


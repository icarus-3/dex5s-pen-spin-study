"""Ground clearance is calculated against the actual task reference, before any controller choice."""
import numpy as np
from collect import npz,read,csv,quat_axis
from design import LENS,CLIPS
from stats import contrast,IDS
import pandas as pd

MOUNT=(0.,0.,.09455411270433244,-.06162841443029779,-.06162841443029779,.7044160165996668,.704416036605835)
LIFT=.25

def vertical(ref,z_delta=0):
    q=np.array(MOUNT[3:])
    q=q/np.linalg.norm(q)
    x,y,z,w=q
    # World Z component of a vector in the palm frame.
    up=np.array([2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)])
    center=ref[...,:3]@up
    proj=quat_axis(ref[...,3:])@up
    return center+MOUNT[2]+z_delta,proj,up


def clearance(reference,length_mm,z_delta=0,radius=8):
    center_z,axis_z,up=vertical(reference,z_delta)
    return center_z*1000-.5*length_mm*np.abs(axis_z)-radius*np.sqrt(np.maximum(0,1-axis_z**2))


def characterize(root,out):
    r=root/'runs/s10021_base'
    pen=npz(r/'reference.npz')['pen_pose'].astype(float)
    init=npz(r/'C_initial.npz')['state'][::32]
    center,proj,up=vertical(pen)
    assert abs(center[0]-init[:,46]).max()<1e-6
    assert abs(proj[0]-quat_axis(init[:,47:51])[:,2]).max()<1e-6
    rows=[];cert=[];timing=[]
    for length in (90,130,165,195,230,255,320,350,370,380,390,410,450,550):
        margin=clearance(pen,length)
        path=root/'runs'/('s10021_base' if length==230 else 's10021_length'+str(length))
        exists=(path/'complete.json').exists()
        trials={g:npz(path/(g+'_trials.npz')) for g in 'ABC'} if exists else {}
        for j,(c,l) in enumerate(zip(CLIPS,LENS)):
            a=margin[49:49+l,j]
            below=np.flatnonzero(a<0)
            first=int(below[0]) if len(below) else -1
            rows.append(dict(length_mm=length,clip=c,frames=l,min_mm=a.min(),ref_below=(a<0).sum(),
                         first=first,reach_bound_mm=np.min((center[49:49+l,j]*1000-
                          8*np.sqrt(np.maximum(0,1-proj[49:49+l,j]**2)))*2/np.maximum(1e-9,abs(proj[49:49+l,j])))))
            for g,d in trials.items():
                inds=np.arange(32*j,32*j+32)
                stop=d['last_tick'][inds]
                # z_true >= z_goal - ||e||. A strict positive lower bound for the relative
                # height rules out the alternative "center more than 70 mm below palm" test.
                bound=(center[stop,j]-MOUNT[2]+.07)*1000-10*d['pos_end_cm'][inds]
                assert np.isfinite(bound).all()
                for i,ix in enumerate(inds):
                    cert.append(dict(length_mm=length,clip=c,row=i,arm=g,success=d['success'][ix],
                          dropped=d['dropped'][ix],z_bound_mm=bound[i],height_ruled_out=bound[i]>.05,
                          must_ground=bool(d['dropped'][ix] and bound[i]>.05),end_frame=d['end_frame'][ix],
                          ever_gap_pre=d['flying_pre'][ix]>0,ref_cross=first,
                          offset_frames=d['end_frame'][ix]-first if first>=0 else np.nan))
    csv(out/'floor_reference.csv',rows)
    csv(out/'floor_certificate.csv',cert)
    z=pd.DataFrame(cert)
    for (l,g),t in z.groupby(['length_mm','arm']):
        bad=t[t.dropped]
        timed=bad[bad.ref_cross>=0].offset_frames
        timing.append(dict(length_mm=l,arm=g,n=len(t),success=t.success.sum(),dropped=len(bad),
              must_ground=bad.must_ground.sum(),no_gap=int((~bad.ever_gap_pre).sum()),
              min_bound=bad.z_bound_mm.min(),timed=len(timed),near_200ms=(timed.abs()<=10).sum(),
              offset_median=timed.median(),q25=timed.quantile(.25),q75=timed.quantile(.75)))
    csv(out/'floor_summary.csv',timing)
    return pd.DataFrame(rows),pd.DataFrame(timing)


def solver_summary(root,out):
    """Distinguish official contact flags, geometric penetration and EFC responses."""
    from collect import sha
    from pathlib import Path
    details=[]; groups=[]
    for level in (410,550):
        r=root/'runs'/('v10139_length%d'%level)
        if not (r/'complete.json').is_file(): continue
        check=read(r/'ground_detail.json')
        assert check['code']==sha(Path(__file__).with_name('ground_detail.py'))
        for g in 'ABC':
            d=npz(r/(g+'_trials.npz'))
            z=npz(r/(g+'_constraints.npz'))
            report=check['groups'][g]
            n=len(d['success'])
            last=d['last_tick'].astype(int)
            rows=np.arange(n)
            u,w=z['substep'].astype(int),z['world'].astype(int)
            assert len(u)==report['pen_ground_world_substeps'] and len(set(zip(u,w)))==len(u)
            assert np.all((u>=0)&(u//4<=last[w])) and np.all(z['count']>0)
            assert np.isfinite(z['distance_m']).all() and np.isfinite(z['max_efc']).all()
            assert (z['max_efc']>=0).all()
            shape=(report['substeps']//4,n)
            def three(mask):
                h=np.zeros(shape,bool); h[(u//4)[mask],w[mask]]=True
                tr=h[2:]&h[1:-1]&h[:-2]
                assert not np.any(tr&(np.arange(2,shape[0])[:,None]<last))
                return tr[last-2,rows]
            tr=three(np.ones(len(u),bool)); assert np.array_equal(tr,z['three'])
            below=z['terminal_z_relative']<-.07
            assert np.array_equal(below,z['below']) and np.array_equal(d['dropped'],tr|below)
            pen3=three(z['distance_m']<=0)
            response3=three(z['max_efc']>1e-6)
            m=u//4>=last[w]-2
            def reduce(x,indices=m,imax=False):
                y=np.full(n,-np.inf if imax else np.inf)
                (np.maximum if imax else np.minimum).at(y,w[indices],x[indices])
                return y
            distance=reduce(z['distance_m'])*1e3
            peak=reduce(z['max_efc'],imax=True)
            anytime=np.ones_like(u,bool)
            min_all=reduce(z['distance_m'],anytime)*1e3
            peak_all=reduce(z['max_efc'],anytime,True)
            assert np.isfinite(distance[tr]).all() and np.isfinite(peak[tr]).all()
            for i in np.flatnonzero(tr):
                details.append(dict(job=r.name,length_mm=level,arm=g,clip=CLIPS[i//64],row=i%64,
                   world=i,last_tick=last[i],end_frame=d['end_frame'][i],ground_three=True,
                   below=below[i],rel_height_mm=z['terminal_z_relative'][i]*1000,
                   gap_min_mm=distance[i],force_max_efc=peak[i],ever_min_mm=min_all[i],
                   ever_max_efc=peak_all[i],penetration_three=pen3[i],response_three=response3[i],
                   gap_hand=d['flying_pre'][i]>0))
            def val(x,fn): return fn(x) if len(x) else np.nan
            groups.append(dict(job=r.name,length_mm=level,arm=g,n=n,success=d['success'].sum(),
                dropped=d['dropped'].sum(),three=tr.sum(),below=below.sum(),both=(below&tr).sum(),
                touch_ticks=len(u),positive_distance=((distance>0)&tr).sum(),above_01mm=((distance>.1)&tr).sum(),
                no_response=((peak<=1e-6)&tr).sum(),positive_no_response=((distance>0)&(peak<=1e-6)&tr).sum(),
                never_response=((peak_all<=1e-6)&tr).sum(),never_penetrate=((min_all>0)&tr).sum(),
                three_penetrate=pen3.sum(),three_response=response3.sum(),
                min_gap_mm=val(distance[tr],np.min),median_gap_mm=val(distance[tr],np.median),
                max_gap_mm=val(distance[tr],np.max),max_margin_mm=val(z['includemargin_m']*1e3,np.max),
                max_detection_mm=val(z['distance_m']*1e3,np.max),hand_contacts_all=(tr&(d['flying_pre']==0)).sum()))
    if groups:
        csv(out/'floor_efc.csv',groups)
        csv(out/'floor_efc_worlds.csv',details)
    return pd.DataFrame(groups)


def alternative(root,out):
    """Counterfactual decision criteria at fixed simulated dynamics and controller."""
    from collect import sha
    from pathlib import Path
    meta=[]; rows=[]; byclip=[]
    for l in (230,320,350,375,390,410,450,550):
        job='shadow17371_'+('length%d'%l if l!=230 else 'base')
        d=root/'runs'/job
        params=read(d/'shadow.json')
        g=read(d/'ground_detail.json')
        assert params['script']==sha(Path(__file__).with_name('shadow.py'))
        assert g['code']==sha(Path(__file__).with_name('ground_detail.py'))
        assert params['terms']==['clip_completed','time_out','pen_pos_limit','pen_tilt_limit','dropped','unstable']
        assert params['force_threshold']==1e-6
        assert len(g['geoms'])==2
        assert abs(sum(v['gap_m'][0] for v in g['geoms'])-.01)<1e-8
        assert all(v['margin_m']==[0] for v in g['geoms'])
        a=npz(d/'shadow.npz'); full=npz(d/'C_trials.npz')
        flag=np.unpackbits(a['flags'][:,:,None],axis=2)[:,:,:6].astype(bool)
        n=flag.shape[1]
        horizon=a['horizon']
        tick=np.arange(len(flag))[:,None]
        mask=tick<horizon
        assert np.array_equal(horizon,np.repeat(LENS,64)+49)
        seen=a['hit']
        assert np.array_equal(seen,a['dist_m']<.01000001)
        assert not ((~seen)&(a['efc_max']>1e-6)).any()
        assert not a['overflow'][mask].any()
        touch=a['dist_m']<=0
        response=a['efc_max']>1e-6
        k=np.arange(n)
        ix=pd.MultiIndex.from_arrays([np.full(n,17371),np.repeat(CLIPS,64),np.tile(np.arange(64),10)],names=IDS)
        diag=pd.DataFrame(dict(job=job,length_mm=l,ever_detected=(seen&mask).any(0),
                ever_touch=(touch&mask).any(0),ever_force=(response&mask).any(0)),index=ix)
        clearance=np.where(seen&mask,a['dist_m'],np.inf).min(axis=0)*1000.
        assert np.array_equal(np.isfinite(clearance),diag.ever_detected)
        assert np.array_equal(clearance<=0,diag.ever_touch)
        diag['min_detected_mm']=np.where(np.isfinite(clearance),clearance,np.nan)
        diag['max_efc']=np.where(mask,a['efc_max'],0.).max(axis=0)
        for term,m in [('official',seen),('distance',touch),('reaction',response),('height_only',np.zeros_like(seen))]:
            trip=np.zeros_like(seen)
            trip[2:]=m[2:]&m[1:-1]&m[:-2]
            drop=trip|a['below']
            bad=drop|flag[:,:,2]|flag[:,:,3]|flag[:,:,5]
            done=bad|flag[:,:,0]|flag[:,:,1]
            assert (done&mask).any(0).all()
            end=done.argmax(0)
            success=flag[end,k,0]&~bad[end,k]
            assert (end[success]==horizon[success]-1).all()
            if term=='official':
                assert np.array_equal(drop[mask],flag[:,:,4][mask])
                assert np.array_equal(end,full['last_tick'])
                assert np.array_equal(success,full['success'])
            else:
                assert (end>=full['last_tick']).all()
                assert (success|~full['success']).all()
            diag[term]=success.astype(int)
            diag[term+'_last']=end
            diag[term+'_drop']=drop[end,k]
            diag[term+'_ground']=trip[end,k]
        diag['no_touch']=(diag.height_only.astype(bool)&~diag.ever_touch).astype(int)
        assert (diag.no_touch<=diag.distance).all()
        for name in ('official','distance','reaction','height_only','no_touch'):
            keep=diag[name].astype(bool)
            added=keep&~diag.official.astype(bool)
            meta.append(dict(length_mm=l,rule=name,n=n,success=int(keep.sum()),rate=keep.mean(),
               official=int(diag.official.sum()),lost=((~keep)&(diag.official==1)).sum(),recovered=added.sum(),recovered_touch=(added&diag.ever_touch).sum(),
               recovered_no_touch=(added&~diag.ever_touch).sum(),
               recovered_gt1_no_response=(added&(diag.min_detected_mm>1)&~diag.ever_force).sum(),
               recovered_gt2_no_response=(added&(diag.min_detected_mm>2)&~diag.ever_force).sum(),**{'vs_'+k:v for k,v in contrast(diag[name],diag.official).items()}))
            for c,dd in diag.groupby(level='clip'):
                byclip.append(dict(length_mm=l,rule=name,clip=c,n=len(dd),success=dd[name].sum(),rate=dd[name].mean()))
        rows.append(diag.reset_index())
    csv(out/'shadow_scoring.csv',meta)
    csv(out/'shadow_clips.csv',byclip)
    csv(out/'shadow_worlds.csv',pd.concat(rows,ignore_index=True))
    return pd.DataFrame(meta)


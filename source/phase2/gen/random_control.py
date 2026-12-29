"""Fixed negative controls. Only the logged, real actions enter all transitions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import temporal as tm
from collect import csv, npz
from design import ROOT,CLIPS
from features import Actor

NS=16
NAMES=['zero','obs','h3','act','obs_action','hidden_action','both_current']
TYPES=['shuffled','generic']
MODES=['alone','combined']
SEEDS=[[22701+100*i+j for j in range(NS)] for i in range(2)]
SETS=np.array([0,0,0,0,1,2,3,4,5,6])
CELLS=list(tm.LABELS)
METRICS=list(tm.Z)
GROUPS=[(0,22),(22,25),(25,28),(28,91),(91,113),(113,135),(135,138),(138,141),(141,163)]
PAIRS=[('both_current','obs_action'),('both_current','combined_shuffled'),('both_current','combined_generic'),
       ('hidden_action','obs_action'),('hidden_action','alone_shuffled'),('hidden_action','alone_generic'),
       ('h3','obs'),('obs_action','obs'),('hidden_action','h3'),('obs_action','act')]

def create(encoder,kind,seed,x):
    """An alternative 128-vector. The function never touches any actor parameter buffer."""
    rng=np.random.default_rng(seed)
    layers=encoder.layers[:-1]
    if kind=='shuffled':
        p=np.concatenate([rng.permutation(np.arange(a,b)) for a,b in GROUPS])
        assert np.array_equal(np.sort(p),np.arange(163))
        mats=[(layers[0][0][p,:],layers[0][1])]+layers[1:]
    else:
        assert kind=='generic'
        mats=[(rng.standard_normal(w.shape,dtype='f')/np.float32(np.sqrt(w.shape[0])),np.zeros_like(b))
             for w,b in layers]
    out=np.empty((len(x),128),'f')
    for start in range(0,len(x),4096):
        sl=slice(start,start+4096)
        v=(x[sl]-encoder.mu)/encoder.std
        for w,b in mats:
            v=v@w+b
            v[v<0]=np.expm1(v[v<0])
        out[sl]=v.astype('f2')
    assert np.isfinite(out).all()
    return out

def indices(s,j):
    live=s['remain']>=tm.H[j]
    a,b=np.where(live)
    tr=a<4
    c=np.asarray(CLIPS)[s['w'][b]//s['n']]
    y=s['label'][a,j,b]
    u,k=np.where(live.all(0)[None,:]&(np.arange(len(SETS))!=1)[:,None])
    r=np.zeros_like(live,dtype=np.int32)
    r[a,b]=np.arange(len(a))
    w=s['w'][k]
    i=r[u,k]; ref=r[1,k]
    assert np.array_equal(b[ref],k) and np.array_equal(b[i],k)
    assert all(len(np.unique(c[tr & (c!=clip)]))==9 for clip in CLIPS)
    nworld=s['n']*len(CLIPS)
    mapping=SETS[u]*nworld+w
    n=np.bincount(mapping,minlength=nworld*len(CELLS)).reshape(len(CELLS),nworld)
    assert n.min()>0
    def loss(x):
        e=(tm.held_prediction(x,y,tr,c)-y) if x is not None else -y.astype('d')
        value=np.square((e[i]-e[ref]).reshape(-1,2,3)).sum(-1)
        out=np.zeros((n.size,2),'d')
        np.add.at(out,mapping,value)
        return out.reshape(*n.shape,2)
    return a,b,n,loss

def measure(s,encoder,ns=NS):
    hist=s['history'][:,:,0]
    keys=[(k,'fixed',0) for k in NAMES]
    for i,kind in enumerate(TYPES):
        for seed in SEEDS[i][:ns]:
            keys.extend([(mode,kind,seed) for mode in MODES])
    blocks=[indices(s,j) for j in range(len(tm.H))]
    counts=np.stack([z[2] for z in blocks])
    E=np.empty((len(keys),*counts.shape,2),'d')
    for j,(a,b,n,loss) in enumerate(blocks):
        f=hist[a,b]
        for k,x in enumerate([None,f[:,:163],f[:,207:],f[:,163:207],f[:,:207],f[:,163:],f]):
            E[k,j]=loss(x)
    print('Reference controls ready',flush=True)
    live=s['remain']>0
    x=hist[live][:,:163]
    alt=np.full((*live.shape,128),np.nan,'f')
    for i,kind in enumerate(TYPES):
        for seed in SEEDS[i][:ns]:
            alt[live]=create(encoder,kind,seed,x)
            for j,(a,b,n,loss) in enumerate(blocks):
                f=hist[a,b]
                q=alt[a,b]
                for mode in MODES:
                    k=keys.index((mode,kind,seed))
                    z=np.column_stack([f[:,163:207] if mode=='alone' else f[:,:207],q])
                    E[k,j]=loss(z)
        print(kind,ns,'replicates',flush=True)
    assert np.isfinite(E).all()
    return E,counts,keys

def aggregate(out,E,counts,keys):
    w=tm.boot_matrix(counts.shape[-1]//10).astype('d')
    masks=np.eye(10).repeat(counts.shape[-1]//10,1)
    rows=[];raw=[];diff=[];clips=[]
    match=pd.read_csv(out/'paired_motion_scores.csv')
    for j,h in enumerate(tm.H):
        for m,metric in enumerate(METRICS):
            all_loss=E[:,j,:,:,m]
            base=all_loss[0]
            models=list(NAMES); allmodels=list(all_loss[:len(NAMES)])
            for mode in MODES:
                for kind in TYPES:
                    idx=[k for k,(v,t,r) in enumerate(keys) if (v,t)==(mode,kind)]
                    models.append(mode+'_'+kind)
                    allmodels.append(all_loss[idx].mean(0))
            S=np.stack(allmodels)
            scores=1-S.sum(-1)/base.sum(-1)
            scores=np.column_stack([scores,scores.mean(-1)])
            seed_scores=1-all_loss.sum(-1)/base.sum(-1)
            seed_scores=np.column_stack([seed_scores,seed_scores.mean(-1)])
            # Use one bootstrap draw across domains and extract the ratio within each.
            def weighted(weight):
                q=(S@weight.T)
                vals=1-q/q[:1]
                return np.concatenate((vals,vals.mean(axis=1,keepdims=True)),axis=1)
            boot=weighted(w); cc=weighted(masks)
            for d,name in enumerate(CELLS+['macro']):
                info=dict(ms=20*h,metric=metric,domain=name)
                for k,model in enumerate(models):
                    if model in NAMES:
                        indices=[k]
                    else:
                        indices=[i for i,(v,t,r) in enumerate(keys) if v+'_'+t==model]
                    ss=seed_scores[indices,d]
                    assert np.isclose(ss.mean(),scores[k,d])
                    if model in ['obs_action','hidden_action','both_current'] and name!='macro':
                        z=match[(match.ms==h*20)&(match.domain==name)&(match.metric==metric)&
                              (match.feature==model)&(match.scope=='common')]
                        assert len(z)==1 and abs(z.skill.iloc[0]-scores[k,d])<1.e-5
                    lo,hi=np.quantile(boot[k,d],[.025,.975])
                    rows.append(dict(**info,model=model,skill=scores[k,d],lo=lo,hi=hi,draws=len(indices),
                            draw_min=ss.min(),draw_max=ss.max()))
                    for u in indices:
                        raw.append(dict(**info,model=model,seed=keys[u][2],skill=seed_scores[u,d]))
                    for r,clip in enumerate(CLIPS):
                        clips.append(dict(**info,model=model,clip=clip,skill=cc[k,d,r]))
                for x,y in PAIRS:
                    a,b=models.index(x),models.index(y)
                    l,lo,hi,u=np.quantile(boot[a,d]-boot[b,d],[.0125,.025,.975,.9875])
                    diff.append(dict(**info,model=x,vs=y,gain=scores[a,d]-scores[b,d],lo=lo,hi=hi,
                                     pair_lo=l,pair_hi=u,positive_clips=int(np.sum(cc[a,d]>cc[b,d]))))
    for key,data in [('scores',rows),('seeds',raw),('effects',diff),('clips',clips)]:
        csv(out/('negative_'+key+'.csv'),data)

def run(root,out):
    s=tm.load(root)
    assert tm.JOBS==('mass20','base','mass55','mass75','mass5','mass150','diameter21','com50','delay3','pulse12')
    encoder=Actor(root/'actor.npz')
    e,n,keys=measure(s,encoder)
    np.savez_compressed(out/'negative_losses.npz',loss=e,samples=n,model=[k[0] for k in keys],
            kind=[k[1] for k in keys],seed=[k[2] for k in keys],horizons=tm.H,domain=CELLS,metric=METRICS)
    aggregate(out,e,n,keys)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'tables')
    a=p.parse_args()
    run(a.data,a.out)


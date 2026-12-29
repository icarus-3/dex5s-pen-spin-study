"""Regenerate the trial table and all study summaries from simulation data only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import design
from design import ROOT,CLIPS,LENS
from matrix import plan
from collect import harvest,read,npz,write,csv,sha
from stats import FACTOR_ORDER,main_curves,IDS,summarize,signal_ci,strata,contrast
import tests_and_limits as tests
import study_sensitivity as sens
import audit_network,readout,history_probe
import failure,floor_geometry,evidence
import followup

STAGES=['mass','other','grip','reference','clearance','lift','confirm','replication','late',
        'mechanism','previous','contact','diameter2','latency2','support','split','bg','bridge','tapes','retime','refine','shadow','temporal','heavy_delay','virtual','impulse','prefix','independent','turn','pace','modal','distance','upper_edge','onset','strict']


def registry():
    reg={}
    for stage in STAGES:
        for job,cmd in plan(stage):
            assert job not in reg
            reg[job]=dict(job=job,stage=stage,seed=int(cmd[cmd.index('--seed')+1]),
                  per_clip=int(cmd[cmd.index('--per-clip')+1]),argv=' '.join(cmd))
    return reg


def check_design(root,df,out,strict=True):
    reg=registry()
    jobs=set(df.job)
    extra=jobs-set(reg)
    if extra: raise ValueError(sorted(extra))
    used=[]
    for j,t in df.groupby('job',sort=True):
        cfg=reg[j]
        m=read(root/'runs'/j/'meta.json')
        cmd=cfg['argv'].split()
        i=cmd.index('--groups')+1
        wanted=cmd[i:]
        wanted=wanted[:next((k for k,g in enumerate(wanted) if g.startswith('--')),len(wanted))]
        assert wanted==m['groups'] and set(t.arm)==set(wanted),(j,wanted,m['groups'])
        assert m['factor']==cmd[cmd.index('--factor')+1]
        assert float(m['level'])==float(cmd[cmd.index('--level')+1])
        expected_bg='clearance' if j.startswith('clear') else cmd[cmd.index('--background')+1]
        assert m['background']==expected_bg
        assert m['seed']==cfg['seed'] and m['per_clip']==cfg['per_clip']
        assert not t.duplicated([*IDS,'arm']).any()
        assert len(t)==cfg['per_clip']*10*len(wanted)
        assert m['epa']==64
        assert bool(m['probe'])==('--probe' in cmd)
        assert m['traces']==int(cmd[cmd.index('--traces')+1])
        assert m['keepfactual']==('--keepfactual' in cmd)
        if m['keepfactual'] and strict: assert (root/'runs'/j/'factual.npz').is_file()
        if m['yoked']: assert m['yoked']==cmd[cmd.index('--yoked')+1]==('echo18541_base' if j.startswith(('branch','channel','onset')) else 's10131_base')
        if j in {readout.key(10131,mass) for mass in readout.MASSES}:
            assert (root/'runs'/j/'history.npz').is_file()
        if m['factor']=='pulse':
            validate_pulse(root/'runs'/j,m)
        used.append(dict(**cfg,arms=len(wanted),n=len(t),gpu=m['gpu'],
                        traces=m['traces'],snapshots=m['probe'],series=m['series'],
                        success=int(t.success.sum()),unstable=int(t.unstable.sum()),overflow=int(t.overflow.sum())))
    if strict: assert jobs==set(reg),sorted(set(reg)-jobs)
    csv(out/'jobs.csv',used)
    rem=pd.DataFrame([dict(**x,finished=j in jobs) for j,x in reg.items()])
    csv(out/'matrix.csv',rem)
    return rem


def validate_pulse(path,m):
    n=m['per_clip']
    v=npz(path/'pulse.npz')
    assert int(v['width'])==15 and m['level']==float(v['magnitude'])
    assert np.array_equal(v['onset_frame']+49,v['onset_tick'])
    assert np.allclose(v['mass_kg'],.035,rtol=1e-6,atol=1e-7)
    assert np.array_equal(v['onset_frame'],np.repeat(LENS,n)*v['quarter']//4)
    rng=np.random.default_rng([m['seed'],6729])
    q=np.concatenate([rng.permutation(n)%3+1 for _ in CLIPS])
    assert np.array_equal(q,v['quarter'])
    z=rng.standard_normal((len(q),3))
    z/=np.linalg.norm(z,axis=-1,keepdims=True)
    assert np.allclose(z,v['direction'],atol=2e-7)


def selected(df,names):
    return df[df.job.isin(names)].copy()

def paired_grids(df,out,mat,partial):
    def done(*stages):
        return mat[mat.stage.isin(stages)].finished.all()
    def cohort(*stages):
        return selected(df,mat[mat.stage.isin(stages)].job)
    samples={}
    p=cohort('mass','other','grip')
    qs=cohort('confirm','replication')
    v=cohort('diameter2','latency2','support','late')
    v=pd.concat([v[v.job.str.startswith('v10139_')],selected(df,['s10139_base'])])
    if 's10021_base' in p.job.unique() and p.factor.ne('base').any():
        samples['pilot']=(p,FACTOR_ORDER+['thumb'])
    if done('confirm','replication'):
        samples['confirm']=(qs,['mass'])
        tests.formal(qs,out)
    if 's10139_base' in v.job.unique() and v.job.nunique()>1:
        samples['verification']=(v,['diameter','delay','length'])
    all_rates=[];all_pairs=[]
    for k,(dataset,factors) in samples.items():
        summary,pairs=main_curves(dataset,out,k,factors)
        all_rates.append(summary)
        all_pairs.append(pairs)
        if k=='pilot' and (dataset.factor=='pulse').any():
            tests.pulse(dataset,out,k)
    if all_rates:
        curves=pd.concat(all_rates,ignore_index=True)
        tests.boundaries(curves,out)
        csv(out/'curves.csv',curves)
        csv(out/'contrasts.csv',pd.concat(all_pairs,ignore_index=True))
    return done


def analyze(root,out,prior=None,partial=False,skip_network=False,quick=False):
    out.mkdir(parents=True,exist_ok=True)
    evidence.prepare(root,out)
    df=harvest(root,out,deep=not quick,minimal=quick)
    mat=check_design(root,df,out,not partial)
    done=paired_grids(df,out,mat,partial)
    if prior and (prior/'mass_trials.csv').is_file() and (root/'runs/cross/complete.json').is_file():
        sens.old_and_new(root,out,prior,df)
    elif not partial: raise FileNotFoundError('Previous mass_trials.csv and the cross run are needed for the bridge')
    if 's10021_base' in df.job.unique():
        failure.geometry(root,df,out)
        floor_geometry.characterize(root,out)
        floor_geometry.solver_summary(root,out)
    if done('independent','replication'):
        import replicate
        replicate.run(df,out)
        if done('other'):
            import grip_timing
            grip_timing.run(df,out)
    if done('modal','impulse','mechanism','confirm'):
        import channels
        channels.study(root,df,out)
    if done('impulse','prefix'):
        import branch_effect
        branch_effect.conditioned(root,out,df)
        if done('onset'):
            import onset_effect
            onset_effect.run(root,out,df)
    if done('reference'): tests.reference(df,out)
    if done('shadow'): floor_geometry.alternative(root,out)
    if done('strict','confirm','replication'):
        import reset_audit
        reset_audit.run(root,out,df)
    if done('retime'): sens.time_warp(root,df,out)
    if done('turn','pace'):
        import pace_analysis
        pace_analysis.run(root,out,df)
    if done('pace','distance'):
        import path_analysis
        path_analysis.run(root,out,df)
    if done('turn'):
        import transitions
        transitions.run(root,out,df)
    if done('refine'): tests.refined(df,out)
    if done('upper_edge'):
        import edge_analysis
        edge_analysis.analyze(df,out)
        edge_analysis.verify_repeat(root,out)
    if done('confirm','mechanism','previous'): tests.mechanism(df,out)
    if done('confirm','replication'):
        import heterogeneity
        failure.full_mass(root,out)
        heterogeneity.mass(df,out)
        import precision_effect
        precision_effect.run(root,out)
    if done('lift','clearance','support','diameter2') or partial:
        sens.geometry_interventions(root,df,out,partial=partial)
    if done('tapes','confirm'): sens.donor_controls(root,df,out)
    if done('split','confirm','other'): sens.load_controls(root,df,out)
    if done('contact','confirm','replication','bg'):
        sens.backgrounds(root,df,out)
        import background_audit
        background_audit.run(root,out,df)
    if done('other','latency2'): sens.delays(root,df,out)
    import vision_check
    vision_check.audit(root,out)
    if done('heavy_delay','latency2','replication'): vision_check.heavy(root,out)
    if done('virtual','heavy_delay','replication','latency2'): vision_check.virtual(root,out)
    if not skip_network:
        audit_network.audit(root,out,not quick)
        ready=all(readout.key(s,x) in df.job.unique() for s in followup.CONFIRM for x in readout.MASSES)
        if ready:
            readout.report(root,out)
            history_probe.analyze(root,out)
        if done('confirm','replication'): audit_network.substitution(root,out)
        if done('impulse'):
            import impulse_probe
            impulse_probe.run(root,out)
            if done('prefix'):
                import rescue_readout
                rescue_readout.run(root,out)
        if done('temporal'):
            import temporal,phase_coverage
            temporal.run(root,out)
            phase_coverage.run(root,out)
            import paired_motion
            paired_motion.run(root,out)
            import random_control
            random_control.run(root,out)
            import event_prediction
            event_prediction.run(root,out)
    import dataset_index
    catalogue=dataset_index.run(root,out)
    if done('temporal','impulse') and not skip_network:
        import paired_example
        paired_example.build(root,out)
    jobs=pd.read_csv(out/'jobs.csv')
    groups=jobs.groupby('stage').agg(settings=('job','size'),arms=('arms','sum'),episodes=('n','sum'))
    csv(out/'counts.csv',groups.reset_index())
    result=dict(finished=int(mat.finished.sum()),expected=len(mat),arms=int(len(df[['arm','job']].drop_duplicates())),
        first_episodes=len(df),unique_world_index=int(len(df[IDS].drop_duplicates())),
        decision_ticks=int(df.n_live.sum()),unstable=int(df.unstable.sum()),overflow=int(df.overflow.sum()),
        gpu_counts=jobs.groupby('gpu').n.sum().astype(int).to_dict(),full=not (partial or skip_network or quick))
    assert catalogue['all']['all_ticks']==result['decision_ticks']
    write(out/'analysis.json',result)
    print(result,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'tables')
    p.add_argument('--prior',type=Path,default=ROOT/'prior')
    p.add_argument('--partial',action='store_true',help='Allow incomplete runs during data collection')
    p.add_argument('--quick',action='store_true',help='Skip per-trace checks and trial export')
    p.add_argument('--skip-network',action='store_true',help='Skip all readouts of the frozen model')
    a=p.parse_args()
    analyze(a.data,a.out,a.prior,a.partial,a.skip_network,a.quick)


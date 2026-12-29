"""Verify the compact or complete archive. The default offline workflow never launches a simulator."""
from pathlib import Path
import argparse,os,hashlib,sys,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
import design,stats
from design import NOMINAL

COLUMNS=('job arm seed clip row world factor dose background length_frames n_per_clip mass_g diameter_mm length_mm '
         'com_x_mm mu_pad mu_metal pad_id slide_mm delay_ticks peak_mg thumb_deg apparent_load_g split retiming '
         'direction_after_mid fork_offset_frames speed_after_fork lift_m low_torsion success hold_failure last_tick '
         'end_frame survival clip_completed time_out pen_pos_limit pen_tilt_limit dropped unstable overflow '
         'end_pos end_tilt n_live').split()

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def checksum(root):
    manifest=root/'SHA256SUMS'
    if not manifest.is_file():raise FileNotFoundError(manifest)
    total=0;size=0
    for line in manifest.read_text(encoding='utf-8').splitlines():
        expected,name=line.split('  ',1)
        f=(root/name).resolve()
        if not f.is_relative_to(root.resolve()): raise ValueError(name)
        with f.open('rb') as stream:
            actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=expected:raise ValueError('Checksum differs: '+name)
        total+=1;size+=f.stat().st_size
    print('Verified',total,'files,',size,'bytes',flush=True)

def make_compact(folder):
    source=folder/'trials.csv'
    dest=folder/'outcomes.csv'
    first=True
    for data in pd.read_csv(source,usecols=COLUMNS,chunksize=50000):
        data[COLUMNS].to_csv(dest,mode='w' if first else 'a',header=first,index=False,encoding='utf-8',
                            float_format='%.10g')
        first=False
    return dest

def check_summary(folder,events=None):
    """Recount all settings and reconstruct contrasts directly from individually paired event rows."""
    jobs=pd.read_csv(folder/'jobs.csv').set_index('job')
    results=read(folder/'analysis.json')
    if events is None:events=folder/'outcomes.csv'
    q=pd.read_csv(events,usecols=['job','arm','seed','clip','row','factor','dose','success','n_live',
                                  'unstable','overflow','dropped','pen_tilt_limit','pen_pos_limit','hold_failure'])
    assert not q.duplicated(['job','arm','seed','clip','row']).any()
    assert not q[['unstable','overflow']].any().any()
    assert len(q)==results['first_episodes'] and q.n_live.sum()==results['decision_ticks']
    z=q.groupby(['job','arm']).agg(worlds=('success','size'),success=('success','sum'),all_ticks=('n_live','sum'))
    register=pd.read_csv(folder/'data_index.csv').set_index(['job','arm'])
    pd.testing.assert_frame_equal(z,register[z.columns].sort_index(),check_dtype=False)
    assert len(jobs)==results['finished'] and set(jobs.index)==set(q.job)
    q['stage']=q.job.map(jobs.stage)
    curves=pd.read_csv(folder/'curves.csv')
    pairs=pd.read_csv(folder/'contrasts.csv')
    checked=0
    for study,portion in curves.groupby('study'):
        if study=='pilot':take=q.stage.isin(['mass','other','grip'])
        elif study=='confirm':take=q.stage.isin(['confirm','replication'])
        elif study=='verification':take=q.job.str.startswith('v10139_')|(q.job=='s10139_base')
        else: raise ValueError(study)
        part=q.loc[take]
        for (f,x,base),rec in portion.groupby(['factor','x','baseline']):
            keep=(part.factor=='base') if base else ((part.factor==f)&np.isclose(part.dose,x,atol=1e-8,rtol=0))
            sel=part.loc[keep]
            d=sel.pivot(index=['seed','clip','row'],columns='arm',values='success').sort_index()
            assert len(d)>0 and list(d.columns)==list('ABC') and d.notna().all().all(),(study,f,x)
            d=d.astype(int)
            for arm,t in rec.set_index('arm').iterrows():
                a=sel.loc[sel.arm==arm]
                assert len(a)==t.n and a.success.sum()==t.success
                for col,field in [('pen_pos_limit','position'),('pen_tilt_limit','tilt'),
                                  ('dropped','drop'),('hold_failure','hold_fail')]:
                    assert a[col].sum()==t[field],(f,x,col)
            effects=pairs[(pairs.study==study)&(pairs.factor==f)&(pairs.x==x)]
            assert len(effects)==3
            for row in effects.to_dict('records'):
                a,b=row['contrast'].split('-')
                p=d[a]-d[b]
                assert (p==1).sum()==row['better'] and (p==-1).sum()==row['worse']
                assert np.isclose(p.mean(),row['diff'],atol=1e-9,rtol=0)
                est=stats.contrast(d[a],d[b])
                assert np.allclose([est[k] for k in ['lo','hi']],[row['lo'],row['hi']],atol=1e-8,rtol=0)
                checked+=1
    print('Verified',len(q),'first episodes,',len(curves),'curve entries and',checked,'paired estimates.',flush=True)

def formatted(root,folder,target,include_cases):
    import report_ood,explorer
    target.mkdir(exist_ok=True,parents=True)
    report_ood.build(root,folder,root/'prior',target/'study.html')
    explorer.build(folder,target/'explorer.html')
    import verify_explorer
    verify_explorer.validate(folder,target/'explorer.html')
    if include_cases:
        import cases
        cases.build(root,target/'cases.html',root/'meta/hand.npz',root/'meta/UNITREE-LICENSE')

def compare(source,path):
    # Continuous linear algebra can depend on BLAS, tightly compare event-based results.
    for name in ('confirm_curves','confirm_pairs','mass_family','fine_limits','pilot_pairs',
                 'delay_pair','prefix_effects','pace_effects','path_effects','shift_effects',
                 'channels_effects','channels_rates','independent_tests','data_index','mass_load_effects',
                 'background_rates','background_pairs','background_net','background_domain','background_family','background_clips','proxy_rates','proxy_effects',
                 'shadow_scoring','shadow_worlds','shadow_clips','floor_efc','delay_heavy',
                 'edge_rates','edge_pairs','edge_limits','edge_worlds','edge_reversals','edge_repeat_inputs','edge_repeat_trace',
                 'onset_rates','onset_effects','onset_worlds','onset_audit',
                 'precision_grid','precision_duration','precision_contrast','precision_matched',
                 'grip_direction','grip_time','grip_effects','factorial_effects','factorial_worlds','rescue_metrics','rescue_overlap','negative_effects',
                 'reset_inputs','reset_pairs','reset_prior','strict_effects','strict_rates','strict_clips',
                 'future_folds','example_support'):
        a,b=[pd.read_csv(t/(name+'.csv')) for t in (source,path)]
        pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=1e-7,atol=1e-7)
    for name in ('analysis','recorded','pinned'):
        assert read(source/(name+'.json'))==read(path/(name+'.json')),name
    with np.load(source/'paired_examples.npz',allow_pickle=False) as a,np.load(path/'paired_examples.npz',allow_pickle=False) as b:
        assert set(a.files)==set(b.files)
        for k in a.files:np.testing.assert_array_equal(a[k],b[k])
    print('Regenerated event tables and paired samples match the supplied version.',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['auto','verify','quick','full'],default='auto')
    p.add_argument('--out',type=Path,default=ROOT/'reanalysis')
    p.add_argument('--no-hash',action='store_true',help='Skip archive integrity check only')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Use normal Python. Do not disable assertions with -O.')
    target=a.out.resolve()
    if target==ROOT or any(target.is_relative_to(ROOT/key) for key in
                              ('gen','abc','tables','bank','prior','meta','runs','results','geometry')):
        raise ValueError('Supply an output directory outside the original inputs.')
    src=ROOT/'tables'
    full=(ROOT/'runs'/'s10131_base'/'factual.npz').is_file()
    if not a.no_hash:checksum(ROOT)
    if a.mode=='verify':return
    if not read(src/'analysis.json')['full']: raise ValueError('Study is incomplete.')
    do_full=(a.mode=='full' or (a.mode=='auto' and full))
    if do_full and not full:raise FileNotFoundError('Full archive required for raw trajectory analysis.')
    import read_dataset,training_windows
    check_summary(src)
    import verify_explorer
    verify_explorer.validate(src,ROOT/'explorer.html')
    import check_derived
    check_derived.run(src,src/'outcomes.csv')
    import subset
    subset.evaluate(ROOT,target/'subset',[subset.DEFAULT],expect_same=True)
    training_windows.test(ROOT)
    import paired_example
    paired_example.test(ROOT,src)
    if full:read_dataset.test(ROOT)
    else:
        ep=read_dataset.episode(ROOT/'runs'/'s10131_mass150')
        y=read_dataset.actor(ROOT/'actor.npz',ep['obs'])
        assert np.abs(y['action']-ep['action']).max()<3e-5
        print('Sample action reconstruction passed.',flush=True)
    if do_full:
        import analyze_study
        folder=target/'tables'
        analyze_study.analyze(ROOT,folder,ROOT/'prior')
        make_compact(folder)
        compare(src,folder)
        check_summary(folder)
        check_derived.run(folder,folder/'outcomes.csv')
    else:folder=src
    formatted(ROOT,folder,target,do_full)
    print('Offline reproduction complete:',target,flush=True)

if __name__=='__main__':main()


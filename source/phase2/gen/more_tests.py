"""Additional explicit sensitivity tests are listed here."""
from matrix import cell
def final_checks(stage):
    if stage in ('split','load','inertia','isolate_length'):
        from splits import matrix
        yield from matrix(stage)
    elif stage=='distance':
        from path_phase import settings
        yield from settings()
    elif stage=='pace':
        from signed_math import code,SPEEDS
        for v in SPEEDS:
            job,cmd=cell(19061,'base',0,64,'C',tag=code(v),traces=2,series=True)
            yield job,[*cmd,'--speed',str(v)]
    elif stage=='turn':
        from turn_math import code
        for value in (1,-1):
            job,cmd=cell(19051,'base',0,64,'C B T A',tag=code(value),traces=1,series=True)
            yield job,[*cmd,'--sign',str(value)]
    elif stage=='independent':
        from splits import code, LOADS, INERTIAS
        for m,w,i in [(225,35,225),(350,35,350),(225,225,35),(350,350,35),(350,35,35),(35,350,35)]:
            assert (m,w,i,230) in LOADS+INERTIAS
            job,cmd=cell(10139,'base' if m==35 else 'mass',0 if m==35 else m,64,'C',tag=code(m,w,i,230))
            yield job,[*cmd,'--load-g',str(w),'--cross-g',str(i)]
        for factor,grid in [('slide',[-45,45,-52,52]),('mu',[.05,2])]:
            for x in grid:
                yield cell(10139,factor,x,64,'C',tag='ind')
    elif stage=='impulse':
        for x in (0,1.5,6,12):
            yield cell(18541,'pulse' if x else 'base',x,64,'C',tag='echo',traces=64,save=not x)
    elif stage=='prefix':
        for x in (0,12):
            yield cell(18541,'pulse' if x else 'base',x,64,
                'S L Y X' if not x else 'X Y L S',tag='branch',traces=0,yoke='echo18541_base')
    elif stage=='onset':
        gates=['G2','G3','G5','G10','G20','G30']
        for x in (0,12):
            yield cell(18541,'pulse' if x else 'base',x,64,
                ' '.join(gates[::-1] if x else gates),tag='onset',traces=0,yoke='echo18541_base')
    elif stage=='modal':
        for x in (35,150,5):
            yield cell(18541,'mass' if x!=35 else 'base',x if x!=35 else 0,64,
                     'S X Y' if x==35 else 'C S X Y',tag='channel',traces=1,yoke='echo18541_base')
    elif stage=='events':
        yield from final_checks('impulse')
        yield from final_checks('prefix')
        yield from final_checks('independent')
        yield from final_checks('modal')
    elif stage=='virtual':
        for x,t in ((35,1),(35,30),(150,1),(150,30)):
            name,cmd=cell(10139,'mass',x,64,'U V' if t==1 else 'U',tag=f'ghost{t}_',traces=1)
            yield name,[*cmd,'--lag',str(t)]
    elif stage=='late':
        for t in (25,35,40,50):
            yield cell(10139,'delay',t,64,'A B C',tag='v',traces=1)
    elif stage=='heavy_delay':
        for t in (8,20,5,30,12,2,3):
            name,cmd=cell(10139,'mass',150,64,'C',tag=f'lag{t}_',traces=1)
            yield name,[*cmd,'--lag',str(t)]
    elif stage=='temporal':
        for k,d in [('base',0),('mass',150),('mass',5),('mass',20),('mass',55),('mass',75),
                    ('diameter',21),('com',50),('delay',3),('pulse',12)]:
            yield cell(18119,k,d,16,'C',tag='kin',traces=16)
    elif stage=='shadow':
        for length in (410,550,230,320,350,375,390,450):
            yield cell(17371,'length' if length!=230 else 'base',length if length!=230 else 0,
                       64,'C',tag='shadow',traces=1)
    elif stage=='lift':
        for length in (410,230,550,320):
            yield cell(10021,'base' if length==230 else 'length',0 if length==230 else length,32,tag='lift')
    elif stage=='upper_edge':
        for g in (35,185,170,200,180,195,175,190):
            yield cell(19621,'mass' if g!=35 else 'base',g if g!=35 else 0,
                       256,'C',tag='edge',traces=1)
        yield cell(19621,'mass',185,256,'C',tag='repeat',traces=1)
    elif stage=='refine':
        for g in (35,175,262.5,162.5,187.5,250,257.5,267.5,275,
                  1.125,3.5,.75,5,1,3,1.25,4,1.5,2.5,.875,4.5):
            yield cell(16281,'mass' if g!=35 else 'base',g if g!=35 else 0,
                       160,'C',tag='fine',traces=1)
    elif stage=='retime':
        from retime_support import tag,LEVELS
        for x in LEVELS:
            j,c=cell(10021,'base',0,32,'C B T A',tag=tag(x))
            yield j,[*c,'--warp',str(x)]
    elif stage=='previous':
        for x in (35,150,225,75,5):
            yield cell(10131,'mass' if x!=35 else 'base',x if x!=35 else 0,64,'Z',
                       tag='z',traces=1,yoke='s10131_base')
    elif stage=='support':
        for length in (410,550):
            yield cell(10139,'length',length,64,'A B C',tag='v')
        for length in (410,230,550):
            yield cell(10139,'base' if length==230 else 'length',0 if length==230 else length,64,
                       'A B C',tag='lift')
        for diameter in (24,16,21):
            yield cell(10139,'base' if diameter==16 else 'diameter',0 if diameter==16 else diameter,64,
                       'A B C',tag='clear')
    elif stage=='verify':
        from extra import schedule
        for block in ('support','diameter2','latency2','contact'):
            yield from schedule(block)
    else:
        raise ValueError(stage)


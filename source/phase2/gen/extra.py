"""Independent and sensitivity runs. All physical/controller combinations have unique keys."""
from matrix import cell

DIAMETER2=(10,11,12,13,14.5,18.5,21,22,24)
LATENCY2=(2,3,4,5,8,12,20,30)
TORSION=(35,20,75,150,225,350)
RANDOM=(35,75,150,225,350)
DONORS=(35,20,75,150)

def schedule(stage):
    def point(x): return ('base' if x==35 else 'mass',0 if x==35 else x)
    if stage in ('diameter2','latency2'):
        k,grid=('diameter',DIAMETER2) if stage=='diameter2' else ('delay',LATENCY2)
        for x in grid:
            yield cell(10139,k,x,64,'A B C',tag='v',traces=1)
    elif stage=='contact':
        for x in TORSION:
            yield cell(10139,*point(x),64,'A B C',tag='torsion',background='train_contact')
    elif stage=='bg':
        for x in RANDOM:
            yield cell(10131,'mass',x,64,'C B A',tag='bg',background='random')
    elif stage=='tapes':
        for x in DONORS:
            yield cell(10131,*point(x),64,'R M Old',tag='tapes',traces=0)
    elif stage=='bridge':
        yield cell(8123,'mass',47.5,128,'B',tag='bridge',background='random')
    else:
        from more_tests import final_checks
        yield from final_checks(stage)


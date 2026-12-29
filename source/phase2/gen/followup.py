"""Independent checks following the first screen. See confirmation.md and extensions.md."""
from matrix import cell

MASSES=(35,150,350,5,75,20,55,225,200,175,250,275,300,125,100,10,2.5,1)
CONFIRM=(10131,10139)
def additional(stage):
    if stage in ('confirm','replication'):
        seed=10131 if stage=='confirm' else 10139
        for x in MASSES:
            yield cell(seed,'mass' if x!=35 else 'base',x if x!=35 else 0,
                       64,'C B A' if seed==10131 else 'A B C',
                       traces=1 if seed==10131 else 0,probe=True,series=(x in (5,35,150,225,350)),
                       save=(x==35 and seed==10131))
    elif stage=='mechanism':
        for x in (35,150,225,75,5):
            yield cell(10131,'mass' if x!=35 else 'base',x if x!=35 else 0,64,
                       'S Y X',tag='y',traces=1,yoke='s10131_base')
    else:
        from extension import more
        yield from more(stage)


"""Pilot matrix beyond mass. Reference rows change only the named command channel."""
from matrix import cell

PILOT={
    'diameter':[10,12,14.5,18.5,21,24,28,32],
    'length':[90,130,165,195,255,320,410,550],
    'com':[-90,-70,-50,-35,-15,15,35,50,70,90],
    'mu':[.05,.15,.3,.3+.4*16/63,.3+.4*48/63,.7,.9,1.35,2],
    'slide':[-52,-45,-35,-20,20,35,45,52],
    'delay':[2,3,5,8,12,20,30],
    'pulse':[1.5,2,3,6,12,20,30],
}
def other(stage):
    if stage=='strict':
        yield cell(20771,'base',0,64,'R C A B M',tag='strict',traces=1,series=True)
        yield cell(20771,'mass',150,64,'R M B A C',tag='strict',traces=1,series=True)
    elif stage in ('other',*PILOT):
        for k,levels in PILOT.items():
            if stage not in ('other',k): continue
            for x in levels: yield cell(10021,k,x,32)
    elif stage=='reference':
        for k in ('F','D'):
            arms=[k+x for x in ('hold','-1','-3','-5','-10','-25','1','5','10')]
            yield cell(10021,'base',0,32,' '.join(arms),tag=k,traces=0)
    else:
        from followup import additional
        yield from additional(stage)


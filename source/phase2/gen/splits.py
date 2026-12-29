"""A finite, outcome-independent decomposition of mass into load and inertial effects."""
from matrix import cell

# (actual mass in g, total effective downward force in g-equivalent,
#  transverse inertia in reference-mass units, length of exterior in mm).
# A value I=150 equates Iyy=Izz to a uniform 230 x 16 mm, 150 g cylinder.
LOADS=((5,35,5,230),(35,5,35,230),
       (225,35,225,230),(35,225,35,230),
       (350,35,350,230),(35,350,35,230))
INERTIAS=((150,150,350,230),(225,225,350,230),(225,225,35,230),
          (350,350,35,230),(350,350,150,230),
          (350,35,35,230))
SIZES=((35,35,35,410),(35,35,35,550))
# Short pen geometry and reference inertia are not always combinable.
# I_130 is feasible at L=230 by using a denser central region.
SHORT_I=35*(3*8**2+130**2)/(3*8**2+230**2)
SIZES+=((35,35,SHORT_I,230),)

def code(m,w,i,l):
    return ('splitM%gW%gI%.7gL%g_'%(m,w,i,l)).replace('.','p')

def matrix(stage):
    for group,settings in [('load',LOADS),('inertia',INERTIAS),('isolate_length',SIZES)]:
        if stage not in (group,'split'): continue
        for m,w,i,l in settings:
            k,x=('length',l) if l!=230 else ('mass',m) if m!=35 else ('base',0)
            n,seed=(32,10021) if group=='isolate_length' else (64,10131)
            job,cmd=cell(seed,k,x,n,tag=code(m,w,i,l),traces=1)
            yield job,[*cmd,'--load-g',str(w),'--cross-g',str(i)]


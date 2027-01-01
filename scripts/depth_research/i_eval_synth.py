import sys,numba,numpy as np; numba.set_num_threads(4)
from synth import run; from proto_fuse import *
V={'raw':lambda:(lambda d:d),'ema.3':lambda:Ema(.3),'ema.5':lambda:Ema(.5)}
for se in(.1,.3,.6): V[f'fuse se{se}']=lambda se=se:Fuse(se2=se)
V['fuse se.3 r3']=lambda:Fuse(se2=.3,rad=3); V['fuse se.3 sp.5']=lambda:Fuse(se2=.3,spread=.5)
for kind,sp in(('static',0),('radial',.2),('radial',1),('radial',3),('lateral',.2),('lateral',1),('lateral',3)):
    print(kind,sp,'m/s   [arm RMS mm, torso RMS mm, arm lag mm, torso lag mm, bg LSB, ghost /1e4 bg]')
    for n,mk in V.items(): r=run(mk,kind,sp,n=60); print(f'  {n:14s} arm {r[0]:5.1f} torso {r[1]:5.1f} lag {r[2]:+5.1f} {r[3]:+5.1f} bg {r[4]:.2f} ghost {r[5]:.1f}')

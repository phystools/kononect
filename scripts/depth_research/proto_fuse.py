"""Prototype A: motion-following temporal fusion in raw disparity (units: 1 LSB = 1/8 px).
Innovation = new - predicted. Its smooth part over a 9x9 window is real motion and is followed at once (positive-part
shrinkage decides how much is signal); only what is left, the pixel noise, is averaged over time."""
import numpy as np
from numba import njit,prange
@njit(cache=True,parallel=True,fastmath=False)
def fuse(d,m,P,hold,out,R,se2,T,q,spread,rad,maxhold):
    H,W=d.shape; ei=np.zeros((H+1,W+1),np.float32) ; ni=np.zeros((H+1,W+1),np.int32); E=np.zeros((H,W),np.float32); ok=np.zeros((H,W),np.uint8)
    for y in prange(H):
        for x in range(W):
            if d[y,x]>0 and m[y,x]>0:
                e=np.float32(d[y,x])-m[y,x]
                if abs(e)<=T: E[y,x]=e; ok[y,x]=1
    # column sums (vertical box), then horizontal running sum per row
    nb=16
    for b in prange(nb):
        y0=b*H//nb; y1=(b+1)*H//nb; cs=np.zeros(W,np.float32); cn=np.zeros(W,np.int32)
        for y in range(max(0,y0-rad),min(H,y0+rad)):
            for x in range(W): cs[x]+=E[y,x]; cn[x]+=ok[y,x]
        for y in range(y0,y1):
            if y+rad<H:
                for x in range(W): cs[x]+=E[y+rad,x]; cn[x]+=ok[y+rad,x]
            if y-rad-1>=0 and y>y0:
                for x in range(W): cs[x]-=E[y-rad-1,x]; cn[x]-=ok[y-rad-1,x]
            s=np.float32(0.); n=0
            for x in range(min(rad,W)): s+=cs[x]; n+=cn[x]
            for x in range(W):
                if x+rad<W: s+=cs[x+rad]; n+=cn[x+rad]
                if x-rad-1>=0: s-=cs[x-rad-1]; n-=cn[x-rad-1]
                dv=d[y,x]
                if ok[y,x]:
                    eb=s/max(n,1); e2=eb*eb; sv=se2*(2*rad+1)**2/max(n,1); g=1-sv/e2 if e2>sv else 0.
                    sh=np.float32(g*eb); r=E[y,x]-sh; p=P[y,x]+q+(spread*sh)**2; ex=r*r-6.0*(p+R)
                    if ex>0: p+=ex
                    K=p/(p+R); out[y,x]=m[y,x]+sh+K*r; P[y,x]=(1-K)*p; hold[y,x]=0
                elif dv>0: out[y,x]=dv; P[y,x]=R; hold[y,x]=0
                elif m[y,x]>0 and hold[y,x]<maxhold and n>=2*rad+1:   # dropout inside a surface that is otherwise unchanged
                    eb=s/n; out[y,x]=m[y,x]+(eb if eb*eb>se2 else 0.); P[y,x]+=R*.25; hold[y,x]+=1
                else: out[y,x]=0; hold[y,x]=0
class Fuse:
    def __init__(s,H=480,W=640,R=.42,se2=.10,T=8.,q=.004,spread=.25,rad=4,maxhold=4): s.a=(R,se2,T,q,spread,rad,maxhold); s.m=np.zeros((H,W),np.float32); s.o=np.zeros((H,W),np.float32); s.P=np.full((H,W),R,np.float32); s.h=np.zeros((H,W),np.uint8)
    def __call__(s,d): fuse(d,s.m,s.P,s.h,s.o,*s.a); s.m,s.o=s.o,s.m; return s.m
class Ema:   # plain comparison: fixed-gain averaging with a jump reset
    def __init__(s,a=.3,T=8): s.a,s.T,s.m=a,T,None
    def __call__(s,d):
        d=d.astype(np.float32)
        if s.m is None: s.m=d.copy(); return s.m
        j=(d>0)&(s.m>0)&(abs(d-s.m)<=s.T); s.m=np.where(j,s.m+s.a*(d-s.m),d); return s.m

@njit(cache=True,parallel=True,fastmath=False)
def fuse_v(d,m,P,hold,vel,beta,damp,out,R,se2,T,q,spread,rad,maxhold):
    H,W=d.shape; ei=np.zeros((H+1,W+1),np.float32) ; ni=np.zeros((H+1,W+1),np.int32); E=np.zeros((H,W),np.float32); ok=np.zeros((H,W),np.uint8)
    for y in prange(H):
        for x in range(W):
            if d[y,x]>0 and m[y,x]>0:
                m[y,x]+=vel[y,x]; e=np.float32(d[y,x])-m[y,x]
                if abs(e)<=T: E[y,x]=e; ok[y,x]=1
    # column sums (vertical box), then horizontal running sum per row
    nb=16
    for b in prange(nb):
        y0=b*H//nb; y1=(b+1)*H//nb; cs=np.zeros(W,np.float32); cn=np.zeros(W,np.int32)
        for y in range(max(0,y0-rad),min(H,y0+rad)):
            for x in range(W): cs[x]+=E[y,x]; cn[x]+=ok[y,x]
        for y in range(y0,y1):
            if y+rad<H:
                for x in range(W): cs[x]+=E[y+rad,x]; cn[x]+=ok[y+rad,x]
            if y-rad-1>=0 and y>y0:
                for x in range(W): cs[x]-=E[y-rad-1,x]; cn[x]-=ok[y-rad-1,x]
            s=np.float32(0.); n=0
            for x in range(min(rad,W)): s+=cs[x]; n+=cn[x]
            for x in range(W):
                if x+rad<W: s+=cs[x+rad]; n+=cn[x+rad]
                if x-rad-1>=0: s-=cs[x-rad-1]; n-=cn[x-rad-1]
                dv=d[y,x]
                if ok[y,x]:
                    eb=s/max(n,1); e2=eb*eb; sv=se2*(2*rad+1)**2/max(n,1); g=1-sv/e2 if e2>sv else 0.
                    sh=np.float32(g*eb); r=E[y,x]-sh; p=P[y,x]+q+(spread*sh)**2; ex=r*r-6.0*(p+R)
                    if ex>0: p+=ex
                    K=p/(p+R); out[y,x]=m[y,x]+sh+K*r; P[y,x]=(1-K)*p; hold[y,x]=0; vel[y,x]=damp*vel[y,x]+beta*sh
                elif dv>0: out[y,x]=dv; P[y,x]=R; hold[y,x]=0; vel[y,x]=0
                elif m[y,x]>0 and hold[y,x]<maxhold and n>=2*rad+1:   # dropout inside a surface that is otherwise unchanged
                    eb=s/n; out[y,x]=m[y,x]+(eb if eb*eb>se2 else 0.); P[y,x]+=R*.25; hold[y,x]+=1
                else: out[y,x]=0; hold[y,x]=0; vel[y,x]=0

class FuseV(Fuse):
    def __init__(s,beta=.5,damp=.9,**k): super().__init__(**k); s.v=np.zeros_like(s.m); s.b=(beta,damp)
    def __call__(s,d): fuse_v(d,s.m,s.P,s.h,s.v,*s.b,s.o,*s.a); s.m,s.o=s.o,s.m; return s.m

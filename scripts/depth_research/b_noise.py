# structure of the noise: temporal white?, spatial correlation, frame-common mode, footprint of other projector
import numpy as np, json
from a_inv import INV,L,S
C=__import__('os').environ.get('DA_CLIP',__import__('os').path.expanduser('~/Documents/KononectRecordings/kononect_clip_20261231_161834/'))
MAN=json.load(open(C+'manifest.json'))
K=(594.2143,591.0405,339.3078,242.7391); SH={0:(-10,2),1:(0,18)}
E={k:(np.array(MAN['cameras'][f'kinect{k}']['extrinsics']['R_world_to_cam']),np.array(MAN['cameras'][f'kinect{k}']['extrinsics']['t_world_to_cam'])) for k in(0,1)}
import os
if os.path.exists(S+'gold.json'): print('gold keys',list(json.load(open(S+'gold.json')))[:5])
Q={};V={}
for k in(0,1):
    f=np.asarray(np.load(S+f'kinect{k}_dep.npy',mmap_mode='r')[1482:1515]); V[k]=f>0; Q[k]=INV[f].astype(np.float32)
for k in(0,1):
    q,v=Q[k],V[k]; ok=(v.all(0))&(q.std(0)<1.5)
    r=(q-q.mean(0))*ok; n=ok.sum(); var=(r**2).sum()/n/len(q)
    print('cam',k,'n',n,'var',var,'std',var**.5)
    print(' temporal acf lag1..5',[round(float((r[l:]*r[:-l]).sum()/n/(len(q)-l)/var),3) for l in range(1,6)],'(white after mean removal = %.3f)'%(-1/len(q)))
    cm=np.array([a[ok].mean() for a in r]); print(' frame-common std',cm.std().round(4))
    def ac(dy,dx):
        a=r[:,dy:,dx:];b=r[:,:r.shape[1]-dy,:r.shape[2]-dx];m=ok[dy:,dx:]&ok[:ok.shape[0]-dy,:ok.shape[1]-dx]
        return float((a*b)[:,m].mean()/var)
    print(' spatial acf dx:',{d:round(ac(0,d),2) for d in(1,2,3,4,6,8,10,14,20)}); print(' spatial acf dy:',{d:round(ac(d,0),2) for d in(1,2,3,4,6,8,10,14,20)})
    # row-common noise
    rr=np.array([[a[y][ok[y]].mean() if ok[y].sum()>200 else np.nan for y in range(0,480)] for a in r]); print(' row-mean std',np.nanstd(rr).round(3),'expected if 9px-corr white',(var**.5/np.sqrt(400/9)).round(3))
# footprint
def pts(k,z):
    v,u=np.mgrid[:480,:640]; dx,dy=SH[k]
    return np.stack([(u+dx-K[2])*z/K[0],(v+dy-K[3])*z/K[1],z],-1)
Zm={k:np.where(V[k].mean(0)>.3, np.nan_to_num(np.nanmedian(np.where(V[k],L[Q[k].astype(int)],np.nan),0)),0) for k in(0,1)}
for k in(0,1):
    o=1-k; R0,t0=E[k];R1,t1=E[o]
    P=pts(k,Zm[k]).reshape(-1,3); W=(P-t0)@R0; X=W@R1.T+t1   # world->cam: X=R W + t
    # other projector sits 7.5 cm beside its IR camera (x sign unknown to us: try both); FOV same
    dx,dy=SH[o]; z=np.maximum(X[:,2],1e-3)
    u=(X[:,0])*K[0]/z+K[2]-dx; vv=X[:,1]*K[1]/z+K[3]-dy
    inf=(X[:,2]>.3)&(u>=0)&(u<640)&(vv>=0)&(vv<480)
    ui=np.clip(u,0,639).astype(int); vi=np.clip(vv,0,479).astype(int); zo=Zm[o][vi,ui]
    vis=inf&((zo==0)|(X[:,2]<zo+.15)); occ=inf&(zo>0)&(X[:,2]>zo+.3)
    val=(Zm[k].reshape(-1)>0); q,v=Q[k],V[k]
    p=v.mean(0).reshape(-1); sd=np.where(v.all(0),q.std(0),np.nan).reshape(-1); jump=((np.abs(np.diff(q,axis=0))>6)&v[1:]&v[:-1]).mean(0).reshape(-1)
    z0=Zm[k].reshape(-1); fr=(np.diff(v.astype(np.int8),axis=0)!=0).mean(0).reshape(-1)
    print('cam',k,'lit by other: visible %.3f, shadowed %.3f, outside %.3f of valid'%(vis[val].mean(),occ[val].mean(),(~inf)[val].mean()))
    for a,b in((1.5,2.5),(2.5,3.),(3.,3.6),(3.6,6)):
        for nm,m in(('lit',vis),('shadow',occ),('outside',~inf)):
            mm=val&m&(z0>=a)&(z0<b)
            if mm.sum()>800: print(f'   {a}-{b} {nm:8s} n={mm.sum():6d} disp std med {np.nanmedian(sd[mm]):.3f} holes {1-p[mm].mean():.4f} toggles {fr[mm].mean():.4f} jumps>6 {jump[mm].mean():.4f}')

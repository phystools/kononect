# depth read at body joints: current sampler vs options, on raw vs fused depth (real footage)
import sys,numpy as np,math,numba,json; numba.set_num_threads(4)
from numba import njit
from cur_sampler import _sample_kinect_rgbd_z_njit as cur
from a_inv import INV,L,S
from proto_fuse import Fuse,Ema
C=__import__('os').environ.get('DA_CLIP',__import__('os').path.expanduser('~/Documents/KononectRecordings/kononect_clip_20261231_161834/'))
from cur_sampler import FX_IR,FY_IR,CX_IR,CY_IR,FX_RGB,FY_RGB,CX_RGB,CY_RGB,T_IR_TO_RGB as T
@njit(cache=True)
def front_mean(q,ud,vd,rad,band):
    """disparity of the nearest well-supported surface around a joint: mode of the front half, then a Gaussian-weighted mean"""
    H,W=q.shape; x0=max(0,int(ud)-rad);x1=min(W,int(ud)+rad+1);y0=max(0,int(vd)-rad);y1=min(H,int(vd)+rad+1)
    b=np.empty((2*rad+2)**2,np.float32); n=0
    for y in range(y0,y1):
        for x in range(x0,x1):
            if q[y,x]>0: b[n]=q[y,x]; n+=1
    if n<8: return -1.
    c=np.partition(b[:n],n//4)[n//4]
    for _ in range(3):
        s=0.;w=0.
        for y in range(y0,y1):
            for x in range(x0,x1):
                v=q[y,x]
                if v>0:
                    r=(v-c)/band
                    if abs(r)<1:
                        g=(1-r*r)*math.exp(-((x-ud)**2+(y-vd)**2)/(2*(rad*.6)**2)); s+=g*v; w+=g
        if w<=0: return c
        c=s/w
    return c
def zq(d): return 1/(3.3309495161-0.0030711016*d)
def proj(u,v,z):
    zi=max(z-T[2],.25); return ((u-CX_RGB)*z/FX_RGB-T[0])*FX_IR/zi+CX_IR,((v-CY_RGB)*z/FY_RGB-T[1])*FY_IR/zi+CY_IR
if __name__=='__main__':
    M=[json.loads(l) for l in open(C+'frames.jsonl')]; SH={0:(-10,2),1:(0,18)}; J=dict(shoulder=(5,6),elbow=(7,8),wrist=(9,10),hip=(11,12),knee=(13,14),ankle=(15,16))
    for k in(0,1):
        t=np.load(S+f'kinect{k}_teacher.npz')['k']; D=np.load(S+f'kinect{k}_dep.npy',mmap_mode='r'); dx,dy=SH[k]; i=j=-1; st=[]
        for m in M:
            q=m['cameras'].get(f'kinect{k}')
            if not q: continue
            i+=bool(q.get('has_rgb')); j+=bool(q.get('has_depth'))
            if q.get('has_rgb') and q.get('has_depth'): st.append((i,j,q['ts']))
        st=st[250:1050]; F={'raw':None,'ema.3':Ema(.3),'fuse':Fuse(se2=.2)}; names=['raw','ema.3','fuse','raw+front','fuse+front']; Z={n:np.full((len(st),17),np.nan) for n in names}
        for a,(i,j,ts) in enumerate(st):
            d=INV[np.asarray(D[j])]; Q={'raw':d.astype(np.float32),'ema.3':F['ema.3'](d),'fuse':F['fuse'](d)}
            Mt={n:np.where(q>0,zq(np.minimum(q,1080)),0).astype(np.float32) for n,q in Q.items()}
            for jn in range(5,17):
                u,v,c=t[i,jn]
                if c<.6: continue
                # registration: joint looked up at its shifted place in the depth picture
                for n in('raw','ema.3','fuse'):
                    # shift only the depth lookup: pass u,v moved in colour space by the same amount
                    z=cur(Mt[n],float(u-dx*FX_RGB/FX_IR),float(v-dy*FX_RGB/FX_IR),0,False,True,640.,480.,0.)
                    if z>0:
                        Z[n][a,jn]=z
                        if n!='ema.3':
                            ud,vd=proj(u,v,z); r=int(np.clip(round(.035*FX_IR/z),4,11)); f=front_mean(Q[n],ud-dx,vd-dy,r,8.); Z[n+'+front'][a,jn]=zq(f) if f>0 else np.nan
        ts=np.array([s[2] for s in st]); dt=np.diff(ts); cont=(dt[1:]<.05)&(dt[:-1]<.05)
        print('cam',k)
        base=Z['raw']
        for g,js in J.items():
            o=f'  {g:9s}'
            for n in names:
                z=Z[n][:,js]; a2=np.abs(z[2:]-2*z[1:-1]+z[:-2])[cont]*1000; a2=a2[np.isfinite(a2)]/6**.5   # white-noise equivalent sigma
                from scipy.ndimage import uniform_filter1d as uf
                w=np.gradient(uf(np.nan_to_num(base[:,js],nan=np.nanmedian(base[:,js])),5,axis=0),axis=0); e=z-base[:,js]; ok=np.isfinite(e)&(abs(e)<.05)&(abs(w)>.004)&(abs(w)<.12); tau=-(e[ok]*w[ok]).sum()/(w[ok]**2).sum()
                o+=f' | {n}: med {np.median(a2)/.6745:5.1f} p95 {np.percentile(a2,95):6.1f} >60mm {(a2>60).mean():.3f} lag {tau:+.2f}f'
            print(o,flush=True)

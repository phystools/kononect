# is the shared stereo model applied to a mirrored picture? compare nominal vs mirrored-nominal, then 1-shift and fixed-baseline fits
import numpy as np, n_reg as R
from scipy.optimize import minimize
rng=np.random.default_rng(0)
for k in(0,1):
    D=np.load(R.S+f'kinect{k}_dep.npy',mmap_mode='r'); G=np.load(R.S+f'kinect{k}_rgb.npy',mmap_mode='r'); sel=R.pairs(k)[60:2040:12]; blk=np.array([(a//12)%2 for a in range(len(sel))]); ED=[];GS={3.:[],1.5:[]}
    for i,j,_ in sel:
        e=R.edges(R.INV[np.asarray(D[j])]); ED.append(e[rng.permutation(len(e))[:2500]]); im=np.asarray(G[i]); [GS[s].append(R.grad(im,s)) for s in GS]
    def score(p,w,s=1.5):
        t=n=0.
        for a in np.nonzero(blk==w)[0]:
            u,v=R.warp(p,ED[a]); x=R.cv2.remap(GS[s][a],u.astype(np.float32)[None],v.astype(np.float32)[None],1,borderValue=0)[0]; t+=x.sum(); n+=len(x)
        return t/n
    dm=(R.CXI-(639-R.CXI))-((R.CXR-(639-R.CXR))*R.FXI/R.FXR)
    def fit(p,free,seeds):
        best=None
        for sd in seeds:
            q=np.array(p,float); q[:2]+=sd
            for s in(3.,1.5):
                f=lambda x:-score(np.array([x[free.index(i)] if i in free else q[i] for i in range(6)]),0,s); x0=q[free]
                r=minimize(f,x0,method='Nelder-Mead',options=dict(initial_simplex=np.vstack([x0]+[x0+np.eye(len(free))[a]*[4,4,2,1.5,1.5,1.5][free[a]] for a in range(len(free))]),maxiter=200,xatol=.03,fatol=1e-5)); q[free]=r.x
            if best is None or r.fun<best[0]: best=(r.fun,q.copy())
        return best[1]
    sd=[(0,0),(-10,0),(0,18),(-10,18)]
    H={'nominal as used':np.zeros(6),'nominal, mirrored optics (tx sign, centres)':np.array([dm,0,0,0,-5.08,0])}
    H['tx +2.54 (as used) + best shift']=fit([0]*6,[0,1],sd); H['tx -2.54 + best shift']=fit([dm,0,0,0,-5.08,0],[0,1],sd); H['tx -2.54 + shift, scale, roll']=fit(H['tx -2.54 + best shift'],[0,1,2,3],[(0,0)])
    for n,p in H.items(): print('cam',k,f'{n:44s}',np.round(p,2),'held-out %.3f'%score(p,1),flush=True)

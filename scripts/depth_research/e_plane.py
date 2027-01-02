# planes are linear in (u,v) in disparity space. Residuals: fixed pattern, lens-like low frequency bias, d mod 8 bias
import numpy as np,cv2
from a_inv import INV,S
rng=np.random.default_rng(0); vis=[]
for k in(0,1):
    f=np.asarray(np.load(S+f'kinect{k}_dep.npy',mmap_mode='r')[1482:1515]); v=f>0; q=INV[f].astype(np.float32); c=v.sum(0); m=np.where(c>16,(q*v).sum(0)/np.maximum(c,1),np.nan)
    sd=np.sqrt(np.where(c>16,((q-m)**2*v).sum(0)/np.maximum(c,1),np.nan)); good=np.isfinite(m)&(sd<1.5); vv,uu=np.nonzero(good); X=np.stack([(uu-320)/320,(vv-240)/240,np.ones(len(uu))],1); y=m[vv,uu]; used=np.zeros(len(y),bool); out=np.zeros((480,640,3),np.uint8)
    for pl in range(3):
        idx=np.nonzero(~used)[0]
        if len(idx)<15000: break
        best=0
        for _ in range(400):
            p=vv[idx][s0:=rng.integers(len(idx))],uu[idx][s0]
            near=idx[rng.integers(len(idx),size=400)]; near=near[(abs(vv[near]-p[0])<120)&(abs(uu[near]-p[1])<120)][:3]
            if len(near)<3: continue
            try: a=np.linalg.solve(X[near],y[near])
            except Exception: continue
            t=(abs(X[idx[::7]]@a-y[idx[::7]])<3).sum()
            if t>best: best,A=t,a
        for _ in range(8):
            r=X@A-y; i=(abs(r)<4)&~used; A=np.linalg.lstsq(X[i],y[i],rcond=None)[0]
        r=y-X@A; i=(abs(r)<4)&~used; used|=abs(r)<6
        z=1/(-0.0030711016*y[i]+3.3309495161); lsb=0.0030711016*np.median(z)**2*1000
        # low-order surface = lens/reference distortion
        U,Vv=X[i,0],X[i,1]; B=np.stack([U**a*Vv**b for a in range(6) for b in range(6-a)],1); co=np.linalg.lstsq(B,r[i],rcond=None)[0]; lo=B@co
        print(f'cam{k} plane{pl} n={i.sum()} z={np.median(z):.2f} LSB={lsb:.1f}mm  plane resid std {r[i].std():.2f} LSB ({r[i].std()*lsb:.1f}mm); smooth part {lo.std():.2f} (range {np.percentile(lo,2):.1f}..{np.percentile(lo,98):.1f}); rest {(r[i]-lo).std():.2f} LSB ({(r[i]-lo).std()*lsb:.1f}mm)')
        # d mod 8 bias, using predicted continuous disparity
        pred=X[i]@A+lo; h=r[i]-lo; ph=pred%8
        print('   bias vs pred mod 8:',[round(float(h[(ph>=b)&(ph<b+1)].mean()),2) for b in range(8)],' mod 1:',[round(float(h[(pred%1>=b/5)&(pred%1<(b+1)/5)].mean()),2) for b in range(5)])
        raw=q[:,vv[i],uu[i]][v[:,vv[i],uu[i]]].astype(int); H=np.bincount(raw%8,minlength=8)/len(raw); print('   raw d mod 8 hist',H.round(3))
        # column stripes / row structure
        hh=np.full((480,640),np.nan); hh[vv[i],uu[i]]=h; print('   column-mean std',np.nanstd(np.nanmean(hh,0)).round(3),'row-mean std',np.nanstd(np.nanmean(hh,1)).round(3))
        out[vv[i],uu[i]]=cv2.applyColorMap(np.uint8(np.clip(r[i]*32+128,0,255))[:,None],cv2.COLORMAP_JET)[:,0]
    vis.append(out)
cv2.imwrite('plane.png',np.hstack(vis))

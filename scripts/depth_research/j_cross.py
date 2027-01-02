# does the other projector hurt the body surface it also lights?
import numpy as np,cv2,json
from a_inv import INV,L,S
from f_col import mean_disp
C=__import__('os').environ.get('DA_CLIP',__import__('os').path.expanduser('~/Documents/KononectRecordings/kononect_clip_20261231_161834/'))
g=json.load(open(S+'gold.json'))['cameras']; E={}
for k in(0,1):
    e=g[f'kinect{k}'];e=e.get('extrinsics',e);E[k]=(np.array(e['R_world_to_cam']),np.array(e['t_world_to_cam']))
fx,fy,cx,cy=594.2143,591.0405,339.3078,242.7391; SH={0:(-10,2),1:(0,18)}
M=[json.loads(l) for l in open(C+'frames.jsonl')]; ij={0:-1,1:-1}; pairs=[]
for m in M:
    a={}
    for k in(0,1):
        q=m['cameras'].get(f'kinect{k}')
        if q and q.get('has_depth'): ij[k]+=1; a[k]=(ij[k],q['ts'])
    if len(a)==2 and abs(a[0][1]-a[1][1])<.012: pairs.append((a[0][0],a[1][0]))
print('pairs <12ms',len(pairs)); BG={k:np.load(S+'bg.npz') for k in()}; bg={}
D={k:np.load(S+f'kinect{k}_dep.npy',mmap_mode='r') for k in(0,1)}
for k in(0,1):
    f=np.asarray(D[k][1482:1515]); q=INV[f].astype(np.float32); q[f==0]=np.nan; bg[k]=np.nan_to_num(np.nanmedian(q,0),nan=1e4)
v,u=np.mgrid[:480,:640]; acc={}
for a,b in pairs[::12]:
    raw={0:np.asarray(D[0][a]),1:np.asarray(D[1][b])}; d={k:INV[raw[k]].astype(np.float32) for k in raw}
    z={k:raw[k]/1000. for k in raw}; fg={k:cv2.morphologyEx(((d[k]>0)&(d[k]<bg[k]-12)&(z[k]<2.8)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5)))>0 for k in d}
    for k in(0,1):
        if fg[k].sum()<8000: continue
        o=1-k; body=cv2.erode((cv2.morphologyEx(fg[k].astype(np.uint8),cv2.MORPH_CLOSE,np.ones((15,15)))),np.ones((9,9)))>0
        n=cv2.blur(fg[k].astype(np.float32),(15,15)); zf=cv2.blur(np.where(fg[k],z[k],0).astype(np.float32),(15,15))/np.maximum(n,1e-3); zi=np.where(fg[k],z[k],zf)
        dx,dy=SH[k]; P=np.stack([(u+dx-cx)*zi/fx,(v+dy-cy)*zi/fy,zi],-1); W=(P-E[k][1])@E[k][0]; X=W@E[o][0].T+E[o][1]; dx,dy=SH[o]; zz=np.maximum(X[...,2],.1)
        uo=np.rint(X[...,0]*fx/zz+cx-dx).astype(int);vo=np.rint(X[...,1]*fy/zz+cy-dy).astype(int); ins=(uo>=0)&(uo<640)&(vo>=0)&(vo<480)
        zo=np.where(ins,z[o][np.clip(vo,0,479),np.clip(uo,0,639)],0); lit=body&(zo>0)&(abs(zo-X[...,2])<.08); dark=body&(zo>0)&(X[...,2]>zo+.15)
        # high-pass noise: second difference at 10 px spacing beats the 9 px window, both axes
        hp=np.full(d[k].shape,np.nan,np.float32); s=5; hp[s:-s,s:-s]=(d[k][s:-s,s:-s]-.25*(d[k][2*s:,s:-s]+d[k][:-2*s,s:-s]+d[k][s:-s,2*s:]+d[k][s:-s,:-2*s]))
        gx=cv2.GaussianBlur(zi.astype(np.float32),(0,0),4); sl=np.hypot(cv2.Sobel(gx,cv2.CV_32F,1,0)/8,cv2.Sobel(gx,cv2.CV_32F,0,1)/8)  # m/px: slope, to compare like with like
        for nm,m in(('lit',lit),('shadow',dark)):
            for sb,(lo,hi) in enumerate(((0,.002),(.002,.005),(.005,.02))):
                mm=m&(sl>=lo)&(sl<hi); A=acc.setdefault((k,nm,sb),[0,0,[]]); A[0]+=mm.sum(); A[1]+=(mm&(d[k]==0)).sum(); h=hp[mm&(d[k]>0)]; h=h[np.isfinite(h)&(abs(h)<60)]; A[2].append(np.abs(h[::5]))
for key in sorted(acc): A=acc[key]; h=np.concatenate(A[2]); print('cam',key[0],key[1].ljust(6),'slope bin',key[2],'n',A[0],'holes %.4f'%(A[1]/max(A[0],1)),'|curv| med %.2f p90 %.2f  >8LSB %.4f'%(np.median(h),np.percentile(h,90),(h>8).mean()) if len(h) else '')

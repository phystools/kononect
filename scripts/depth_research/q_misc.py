import numpy as np,cv2,time,numba
from a_inv import INV,S
from n_reg import pairs,warp,zq,T,FXI,FYI,CXI,CYI,FXR,FYR,CXR,CYR
from p_track import REG
import l_edge as E
from proto_fuse import Fuse
VV,UU=np.mgrid[:480,:640].astype(np.float32)
def on_depth(q,rgb,p):
    e=np.stack([UU.ravel(),VV.ravel(),E.fill_near(q).ravel()],1); u,v=warp(p,e); return cv2.remap(rgb,u.reshape(480,640).astype(np.float32),v.reshape(480,640).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
for k in(0,1):
    D=np.load(S+f'kinect{k}_dep.npy',mmap_mode='r'); G=np.load(S+f'kinect{k}_rgb.npy',mmap_mode='r'); st=pairs(k)
    # 1 where do flicker and jumps live
    f=np.asarray(D[1482:1515]); v=f>0; q=INV[f].astype(np.float32); md=np.nan_to_num(np.nanmedian(np.where(v,q,np.nan),0)); nev=(v.mean(0)<.5); a=np.where(md>0,md,np.nan)
    K=np.ones((3,3),np.uint8); st_=(cv2.dilate(np.nan_to_num(a).astype(np.float32),K)-cv2.erode(np.nan_to_num(a,nan=9999).astype(np.float32),K)>12)&(md>0); nh=cv2.dilate(nev.astype(np.uint8),np.ones((13,13)))>0; ns=cv2.dilate(st_.astype(np.uint8),np.ones((13,13)))>0
    tog=(v[1:]!=v[:-1]); far=v&(abs(q-md)>8)&(md>0)
    for n,m in(('toggles',tog.mean(0)),('off-median>8LSB',far.mean(0))): print(f'cam{k} {n}: total {m.mean():.4f}; share within 6px of a hole {m[nh].sum()/m.sum():.2f}, of a depth step (no hole) {m[ns&~nh].sum()/m.sum():.2f}, open surface {m[~nh&~ns].sum()/m.sum():.2f} (areas {nh.mean():.2f} {(ns&~nh).mean():.2f} {(~nh&~ns).mean():.2f})')
    # 2 edges: shift vs full registration, raw vs snap; static edge steadiness
    mv=st[200:1400:15]
    for rn in('shift','full'):
        for R in((0,) if rn=='shift' else (0,6,8)):
            o={'L':[],'R':[]}; keep=[]; tt=0
            for i,j,_ in mv:
                q1=INV[np.asarray(D[j])]; im=on_depth(q1,np.asarray(G[i]),REG[k][rn]); t0=time.perf_counter(); s=E.snap(q1,im,R=R)[0] if R else q1; tt+=time.perf_counter()-t0
                m=np.where(s<1,0,s); 
                for sd,x in E.edge_offsets(m,im).items(): o[sd].append(x)
            emp=[s for s in st if 1484<=s[1]<1515]; mk=[]
            for i,j,_ in emp:
                q1=INV[np.asarray(D[j])]; s=E.snap(q1,on_depth(q1,np.asarray(G[i]),REG[k][rn]),R=R)[0] if R else q1; mk.append((s>0)&(s<md_ref) if False else (s>0)&(s<md-10))
            print(f'cam{k} reg={rn} snapR={R} {tt/len(mv)*1000:.0f}ms',' '.join(f"{sd}: med {np.median(x:=np.concatenate(o[sd])):+.0f} within2 {(abs(x)<=2).mean():.2f} within4 {(abs(x)<=4).mean():.2f}" for sd in'LR'),f'| static px that turn nearer {np.mean(mk):.4f}',flush=True)
    # 3 fusion on the moving person
    F=Fuse(se2=.2); lag=[[],[]]; hold=[0,0]; filled=raws=0; prev=None; prevo=None; bgd=md
    for i,j,_ in st[250:1050]:
        d=INV[np.asarray(D[j])].astype(np.float32); o=F(d.astype(np.uint16)).copy()
        fg=cv2.erode(((d>0)&(d<bgd-15)).astype(np.uint8),np.ones((7,7)))>0
        if prev is not None and fg.sum()>9000:
            mm=fg&(prev>0)&(o>0)&(abs(d-prev)<12); w=cv2.blur(np.where(mm,d-prev,0),(15,15))/np.maximum(cv2.blur(mm.astype(np.float32),(15,15)),.2); e=cv2.blur(np.where(mm,o-d,0),(15,15))/np.maximum(cv2.blur(mm.astype(np.float32),(15,15)),.2)
            g=mm&(abs(w)>1)&(abs(w)<8); lag[0].append((e[g]*w[g]).sum()); lag[1].append((w[g]**2).sum()); 
            if prevh is not None: h=prevh&(d>0); hold[0]+=(h&(abs(d-prevo)>8)).sum(); hold[1]+=h.sum()
        raws+=(d>0).sum(); filled+=((o>0)&(d==0)).sum(); prevh=(o>0)&(d==0); prevo=o; prev=d
    print(f'cam{k} fusion on the moving body: lag {-sum(lag[0])/sum(lag[1]):.3f} frames; dropouts bridged {filled/raws:.4f} of valid, wrong by >8 LSB when the pixel returns {hold[0]/max(hold[1],1):.3f}',flush=True)
for n in(1,4,12):
    numba.set_num_threads(n); F=Fuse(); d=INV[np.asarray(D[900])]; [F(d) for _ in range(5)]; t=time.perf_counter(); [F(d) for _ in range(100)]; print('fuse',n,'threads',round((time.perf_counter()-t)*10,2),'ms')

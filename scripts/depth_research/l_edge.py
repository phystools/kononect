"""Depth outline versus color outline, and prototype B: colour decides which side of a depth step the pixels near it belong to."""
import sys,json,numpy as np,cv2,time
from a_inv import INV,S
from proto_fuse import Fuse
cv2.setNumThreads(4)
C=__import__('os').environ.get('DA_CLIP',__import__('os').path.expanduser('~/Documents/KononectRecordings/kononect_clip_20261231_161834/'))
FXI,FYI,CXI,CYI=594.2143,591.0405,339.3078,242.7391; FXR,FYR,CXR,CYR=529.2151,525.5639,328.9427,236.; T=(.0254,-.0007,-.0040); SH={0:(-10,2),1:(0,18)}
VV,UU=np.mgrid[:480,:640].astype(np.float32)
def zq(d): return 1/(3.3309495161-0.0030711016*np.minimum(d,1080))
def fill_near(q,r=9):  # near-side disparity over holes and edges
    a=np.where(q>0,q,4000).astype(np.float32); m=cv2.erode(a,np.ones((r,r))); return np.where(m<4000,m,970).astype(np.float32)
def rgb_on_depth(q,rgb,k):
    z=zq(fill_near(q)); dx,dy=SH[k]; zr=z+T[2]; u=((UU+dx-CXI)*z/FXI+T[0])*FXR/zr+CXR; v=((VV+dy-CYI)*z/FYI+T[1])*FYR/zr+CYR
    return cv2.remap(rgb,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def snap(q,img,R=6,step=14,W=21,prior=.35):
    """q disparity (0 = none), img colour on the depth grid. Only pixels within R of a depth step are touched."""
    k=np.ones((2*R+1,2*R+1),np.uint8); v=(q>0); lo=cv2.erode(np.where(v,q,4000).astype(np.float32),k); hi=cv2.dilate(np.where(v,q,0).astype(np.float32),k); band=(hi-lo>step)&(lo<4000)
    mid=.5*(lo+hi); near=v&(q<mid); f=img.astype(np.float32); core_n=(v&~band).astype(np.float32); # sure pixels
    # sure near / far relative to the local mid disparity: use smoothed mid carried outward
    md=cv2.blur(np.where(band,mid,0),(W,W))/np.maximum(cv2.blur(band.astype(np.float32),(W,W)),1e-3); nr=(core_n>0)&(q<md)&(md>0); fr=(core_n>0)&(q>=md)&(md>0)
    def stat(m):
        w=cv2.blur(m.astype(np.float32),(W,W)); mu=cv2.blur(f*m[...,None],(W,W))/np.maximum(w,1e-4)[...,None]; dn=cv2.blur(np.where(m,q,0).astype(np.float32),(W,W))/np.maximum(w,1e-4); return w,mu,dn
    wn,mn,dn=stat(nr); wf,mf,df=stat(fr); ok=band&(wn>.03)&(wf>.03)
    cn=((f-mn)**2).sum(-1); cf=((f-mf)**2).sum(-1); sep=((mn-mf)**2).sum(-1); s=(cf-cn)/(sep+150.)       # + -> near ; ~0 when both sides have the same colour
    lab=s+np.where(v,np.where(near,prior,-prior),0); lab=cv2.blur(lab,(3,3)); use=ok&(sep>150)
    out=q.astype(np.float32).copy(); want=lab>0
    ch=use&want&~near; out[ch]=dn[ch]; ch2=use&~want&near; out[ch2]=df[ch2]
    return out,use,ch|ch2
def edge_offsets(q,img,step=20,R=10):
    """signed distance (px) from each vertical depth step to the strongest colour gradient on the same row; + = depth outline too fat"""
    g=cv2.GaussianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),1.); gx=np.abs(cv2.Sobel(g,cv2.CV_32F,1,0)); r={}
    a=np.where(q>0,q,np.nan).astype(np.float32); 
    for side in('L','R'):   # L: near surface begins here (far to the left)
        d=np.full(q.shape,np.nan,np.float32); d[:,3:]=a[:,:-3]-a[:,3:]
        if side=='R': d=np.full(q.shape,np.nan,np.float32); d[:,:-3]=a[:,3:]-a[:,:-3]
        e=np.nan_to_num(d)>step; e=e&~np.roll(e,1 if side=='L' else -1,1); y,x=np.nonzero(e); m=(x>R+4)&(x<636-R)&(y>4)&(y<470); y,x=y[m],x[m]
        x=x-1.5 if side=='L' else x+1.5
        xi=np.rint(x).astype(int); win=np.stack([gx[y,xi+o] for o in range(-R,R+1)],1); b=win.argmax(1); good=win.max(1)>60; off=(b-R)[good]; r[side]=(off if side=='L' else -off)
    return r
if __name__=='__main__':
    M=[json.loads(l) for l in open(C+'frames.jsonl')]
    for k in(0,1):
        D=np.load(S+f'kinect{k}_dep.npy',mmap_mode='r'); RG=np.load(S+f'kinect{k}_rgb.npy',mmap_mode='r'); i=j=-1; st=[]
        for m in M:
            q=m['cameras'].get(f'kinect{k}')
            if not q: continue
            i+=bool(q.get('has_rgb')); j+=bool(q.get('has_depth'))
            if q.get('has_rgb') and q.get('has_depth'): st.append((i,j))
        emp=[s for s in st if 1484<=s[1]<1515]; mv=st[400:1000:20]
        for nm,fr in(('empty',emp[::4]),('person',mv)):
            A={'raw':{'L':[],'R':[]},'snap':{'L':[],'R':[]}}; tt=0
            for i,j in fr:
                q=INV[np.asarray(D[j])]; im=rgb_on_depth(q,np.asarray(RG[i]),k); t0=time.perf_counter(); s,use,ch=snap(q,im); tt+=time.perf_counter()-t0
                for n,qq in(('raw',q),('snap',s)):
                    for sd,o in edge_offsets(qq,im).items(): A[n][sd].append(o)
            for n in A: print('cam',k,nm,n,f'{tt/len(fr)*1000:.1f}ms',' '.join(f"{sd}: n={len(o:=np.concatenate(A[n][sd]))} median {np.median(o):+.1f} |off-med| med {np.median(abs(o-np.median(o))):.1f} within2px {(abs(o)<=2).mean():.2f}" for sd in 'LR'),flush=True)
        if True:
            i,j=mv[8]; q=INV[np.asarray(D[j])]; im=rgb_on_depth(q,np.asarray(RG[i]),k); s,use,ch=snap(q,im); y,x=np.nonzero(q[:, :]<(900 if k==0 else 880))
            def vis(z): c=cv2.applyColorMap(np.uint8(np.clip((z-600)/420*255,0,255)),cv2.COLORMAP_TURBO); c[z<=0]=0; return c
            def ov(z): e=cv2.morphologyEx((np.where(z>0,z,1050)<930).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3)))>0; o=im.copy(); o[e]=(0,255,0); return o
            cv2.imwrite(f'edge{k}.png',np.vstack([np.hstack([vis(q.astype(np.float32)),vis(s)]),np.hstack([ov(q),ov(s)])]))

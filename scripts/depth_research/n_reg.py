"""Per-unit depth->colour registration: constant shift (current) vs shift+scale+roll+baseline, fitted on outlines, judged on held-out frames."""
import json,sys,numpy as np,cv2
from scipy.optimize import minimize
from a_inv import INV,S
from l_edge import FXI,FYI,CXI,CYI,FXR,FYR,CXR,CYR,T,zq,C
M=[json.loads(l) for l in open(C+'frames.jsonl')]; SH={0:(-10,2),1:(0,18)}
def pairs(k):
    i=j=-1; st=[]
    for m in M:
        q=m['cameras'].get(f'kinect{k}')
        if not q: continue
        i+=bool(q.get('has_rgb')); j+=bool(q.get('has_depth'))
        if q.get('has_rgb') and q.get('has_depth'): st.append((i,j,q['ts']))
    return st
def edges(q,step=22,g=3):
    a=np.where(q>0,q,np.nan).astype(np.float32); o=[]
    for ax,s,n in((1,g,0),(1,-g,1),(0,g,2),(0,-g,3)):
        e=np.nan_to_num(np.roll(a,s,ax)-a)>step          # near pixel whose neighbour g px away is far
        e&=~(np.nan_to_num(np.roll(a,2*s//g*1,ax)-a)>step) if False else True
        e[:6]=e[-6:]=False; e[:,:6]=e[:,-6:]=False; y,x=np.nonzero(e); o.append(np.stack([x,y,a[y,x],np.full(len(x),n)],1))
    return np.concatenate(o)
def warp(p,E):
    dx,dy,sc,ro,tx,ty=p; z=zq(E[:,2]); x=(E[:,0]+dx-CXI)*(1+sc/100); y=(E[:,1]+dy-CYI)*(1+sc/100); r=ro/57.3; x,y=x-r*y,y+r*x; zr=z+T[2]
    return (x*z/FXI+T[0]+tx/100)*FXR/zr+CXR,(y*z/FYI+T[1]+ty/100)*FYR/zr+CYR
def grad(im,s):
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),1.2); m=cv2.magnitude(cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1)); m=np.minimum(m,np.percentile(m[::4,::4],95)); m=(m-m.mean())/m.std(); return cv2.GaussianBlur(m,(0,0),s)
if __name__=='__main__':
    rng=np.random.default_rng(0)
    for k in(0,1):
        D=np.load(S+f'kinect{k}_dep.npy',mmap_mode='r'); G=np.load(S+f'kinect{k}_rgb.npy',mmap_mode='r'); st=pairs(k); sel=st[60:2040:12]; blk=np.array([(a//12)%2 for a in range(len(sel))])   # alternating ~6 s blocks: fit / held out
        ED=[]; Gs={3.:[],1.5:[]}
        for i,j,_ in sel:
            e=edges(INV[np.asarray(D[j])]); e=e[rng.permutation(len(e))[:2500]]; ED.append(e); im=np.asarray(G[i])
            for s in Gs: Gs[s].append(grad(im,s))
        def score(p,which,s,sub=None):
            t=n=0.
            for a in np.nonzero(blk==which)[0]:
                E=ED[a] if sub is None else ED[a][sub(ED[a])]
                if len(E)==0: continue
                u,v=warp(p,E); val=cv2.remap(Gs[s][a],u.astype(np.float32)[None],v.astype(np.float32)[None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)[0]; t+=val.sum(); n+=len(val)
            return t/n
        def fit(p0,free):
            p=np.array(p0,float)
            for s in(3.,1.5):
                f=lambda x:-score(np.array([*(x[list(free).index(i)] if i in free else p[i] for i in range(6))]),0,s)
                r=minimize(f,p[list(free)],method='Nelder-Mead',options=dict(initial_simplex=np.vstack([p[list(free)]]+[p[list(free)]+np.eye(len(free))[i]*[4,4,2,1.5,1.5,1.5][free[i]] for i in range(len(free))]),maxiter=260,xatol=.02,fatol=1e-5)); p[list(free)]=r.x
            return p
        P={'none':np.zeros(6),'current shift':np.array([*SH[k],0,0,0,0.])}
        P['best shift']=fit(P['current shift'],(0,1)); P['shift+scale+roll']=fit(P['best shift'],(0,1,2,3)); P['full 6']=fit(P['shift+scale+roll'],(0,1,2,3,4,5))
        near=lambda E:E[:,2]<900; far=lambda E:E[:,2]>=900
        for n,p in P.items():
            print('cam',k,f'{n:17s}',np.round(p,2),'fit %.3f held-out %.3f (near %.3f far %.3f)'%(score(p,0,1.5),score(p,1,1.5),score(p,1,1.5,near),score(p,1,1.5,far)),flush=True)
        # what single extra shift each part of the picture still wants
        for n in('current shift','full 6'):
            o=[]
            for nm,sub in(('near',near),('far',far),('left',lambda E:E[:,0]<214),('mid',lambda E:(E[:,0]>=214)&(E[:,0]<427)),('right',lambda E:E[:,0]>=427),('top',lambda E:E[:,1]<240),('bottom',lambda E:E[:,1]>=240)):
                b=max(((score(P[n]+np.array([a,b,0,0,0,0]),1,1.5,sub),a,b) for a in range(-12,13,2) for b in range(-8,9,2))); o.append(f'{nm}({b[1]:+d},{b[2]:+d})')
            print('   leftover after',n,' '.join(o),flush=True)

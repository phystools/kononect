"""Moving limb and torso with exact ground truth plus noise matched to the clip (std .65 LSB, 9x9-window correlation, 1-LSB rounding)."""
import numpy as np,cv2,time
A0,B0=3.3309495161,0.0030711016
FX,FY,CX,CY=594.2143,591.0405,339.3,242.7
def z2d(z): return (A0-1/z)/B0
def d2z(d): return 1/(A0-B0*d)
rng=np.random.default_rng(1)
def noise(h=480,w=640):
    n=cv2.blur(rng.standard_normal((h+16,w+16)).astype(np.float32),(7,7))[8:-8,8:-8]*7; return n*.57
YY,XX=np.mgrid[:480,:640].astype(np.float32); RX=(XX-CX)/FX; RY=(YY-CY)/FY
def cyl(x0,z0,r):  # vertical cylinder, ray hit depth
    a=RX*RX+1; b=-2*(RX*x0+z0); c=x0*x0+z0*z0-r*r; D=b*b-4*a*c; z=np.where(D>0,(-b-np.sqrt(np.maximum(D,0)))/(2*a),np.inf); return z
def seq(kind,speed,n=90,fps=30,seed=1):
    global rng; rng=np.random.default_rng(seed); A=.25; w=speed/A if speed else 0
    for i in range(n):
        s=A*np.sin(w*i/fps); v=speed*np.cos(w*i/fps); xa,za,xt,zt=-.45,1.9,.25,2.1
        if kind=='radial': za+=s; zt+=s*.5
        elif kind=='lateral': xa+=s; xt+=s*.5
        za_=cyl(xa,za,.05); zt_=cyl(xt,zt,.17); y=(YY>60)&(YY<440); z=np.where(y,np.minimum(za_,zt_),np.inf); lab=np.where(np.isfinite(z),np.where(za_<zt_,1,2),0); bg=2.9+.15*RX; z=np.where(np.isfinite(z),z,bg)
        gt=z2d(z).astype(np.float32); d=np.rint(gt+noise()).astype(np.uint16)
        yield d,gt,z,lab,v
def run(mk,kind,speed,**k):
    F=mk(); R={1:[],2:[],0:[]}; lag={1:[],2:[]}; prev=None; gh=[]; p=None; edge=0
    for i,(d,gt,z,lab,v) in enumerate(seq(kind,speed,**k)):
        o=np.array(F(d),np.float32)
        if i>=15:
            in_=cv2.erode((lab>0).astype(np.uint8),np.ones((5,5)))>0
            for l in(1,2):
                m=(lab==l)&in_&(o>0); e=(d2z(np.minimum(o[m],1080))-z[m])*1000; R[l].append((e**2).mean()); lag[l].append(e.mean()*(np.sign(v) if kind=='radial' else 1))
            b=(lab==0)&(o>0); gh.append((abs(o[b]-gt[b])>8).mean()*1e4); eb=o[b]-gt[b]; R[0].append((eb[abs(eb)<8]**2).mean())
    return np.sqrt(np.mean(R[1])),np.sqrt(np.mean(R[2])),np.mean(lag[1]),np.mean(lag[2]),np.sqrt(np.mean(R[0])),np.mean(gh)

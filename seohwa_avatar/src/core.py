"""Geometry helpers: SDF -> mesh, exact iso-clipping, lofts and tubes (numpy only)."""
import numpy as np, os
LOD=int(os.environ.get("SEOHWA_LOD","0"))      # 1 = lighter mesh for real-time use (VRM)
from scipy.interpolate import PchipInterpolator as Pchip
from skimage.measure import marching_cubes

def N(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def smin(a,b,k):
    h=np.maximum(k-np.abs(a-b),0)/k
    return np.minimum(a,b)-h*h*k*.25
def sstep(a,b,x):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)

class Piece:
    """mesh fragment; uv is per face-corner, keys = {shape key: verts}"""
    def __init__(s,V,F,mat,uv=None,w=None,keys=None,nfun=None,uvfun=None):
        s.V=np.asarray(V,float); s.F=F; s.mat=mat; s.w=w; s.keys=keys or {}; s.nfun=nfun; s.uvfun=uvfun
        n=sum(len(f) for f in F) if isinstance(F,list) else F.size
        s.uv=np.zeros((n,2)) if uv is None else np.asarray(uv,float)
    def mirror(s,w=None):
        m=np.array([-1,1,1]); nf=None if s.nfun is None else (lambda P,f=s.nfun:f(P*m)*m)
        if not isinstance(s.F,list): return Piece(s.V*m,s.F[:,::-1],s.mat,None,w or s.w,nfun=nf,uvfun=s.uvfun)
        F=[tuple(f[::-1]) for f in s.F]; out=[];i=0
        for f in s.F:
            out.append(s.uv[i:i+len(f)][::-1]); i+=len(f)
        return Piece(s.V*m,F,s.mat,np.concatenate(out),w or s.w,{k:v*m for k,v in s.keys.items()},nf)

def grad(f,P,e=5e-4):
    g=np.empty_like(P)
    for i in range(3):
        d=np.zeros(3); d[i]=e; g[:,i]=(f(P+d)-f(P-d))/(2*e)
    return g

def mc(f,lo,hi,h):
    ax=[np.arange(a,b+h,h) for a,b in zip(lo,hi)]
    G=np.stack(np.meshgrid(*ax,indexing='ij'),-1)
    val=f(G.reshape(-1,3)).reshape(G.shape[:3])
    V,F,_,_=marching_cubes(val,0.0,spacing=(h,)*3)
    V=V+np.array(lo)
    # tangential relaxation + projection back: far more even triangles
    E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); E=np.concatenate([E,E[:,::-1]])
    deg=np.bincount(E[:,0],minlength=len(V))[:,None]
    for it in range(6):
        A=np.stack([np.bincount(E[:,0],V[E[:,1],k],minlength=len(V)) for k in range(3)],1)/deg
        V=V+.6*(A-V)
        g=grad(f,V); step=f(V)[:,None]*g/np.maximum((g*g).sum(1,keepdims=True),.05)
        V=V-np.clip(step,-h,h)
    a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]
    if (np.cross(b-a,c-a)*N(grad(f,(a+b+c)/3))).sum()<0: F=F[:,::-1]
    return V,F

def vnormals(V,F):
    n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])
    o=np.stack([sum(np.bincount(F[:,j],n[:,k],minlength=len(V)) for j in range(3)) for k in range(3)],1)
    return N(o)

def clip(V,F,s,snap=.08):
    """keep s>0, cutting triangles exactly on s=0"""
    F=np.asarray(F); s=s.copy()
    n0=len(V); keep=[];newv=[];cache={}
    pos=s>0; cnt=pos[F].sum(1)
    keep.append(F[cnt==3])
    ext=[]
    def cut(i,j):
        k=(i,j) if i<j else (j,i)
        if k not in cache:
            t=s[k[0]]/(s[k[0]]-s[k[1]]); t=np.clip(t,.0,1.)
            cache[k]=n0+len(newv); newv.append(V[k[0]]*(1-t)+V[k[1]]*t)
        return cache[k]
    for f in F[(cnt==1)|(cnt==2)]:
        p=pos[f]
        r=int(np.argmax(p)) if p.sum()==1 else int(np.argmin(p))
        a,b,c=int(f[r]),int(f[(r+1)%3]),int(f[(r+2)%3])
        ab,ac=cut(a,b),cut(a,c)
        if p.sum()==1: ext.append((a,ab,ac))
        else: ext+= [(ab,b,c),(ab,c,ac)]
    if ext: keep.append(np.array(ext))
    F2=np.concatenate(keep); V2=np.concatenate([V,np.array(newv).reshape(-1,3)])
    u,inv=np.unique(F2,return_inverse=True); F2=inv.reshape(F2.shape); V2=V2[u]
    # weld tiny edges
    q=np.round(V2/2e-4).astype(int); _,ix,iv=np.unique(q,axis=0,return_index=True,return_inverse=True)
    iv=iv.ravel(); F2=iv[F2]; V2=V2[ix]
    ok=(F2[:,0]!=F2[:,1])&(F2[:,1]!=F2[:,2])&(F2[:,0]!=F2[:,2])
    return V2,F2[ok]

def loft(R,closed=True,cap0=False,cap1=False,uvu=None,uvv=None,flip=False):
    """R: rings x pts x 3 -> quads with seam-safe uvs"""
    R=np.asarray(R,float); k,n=R.shape[:2]; V=R.reshape(-1,3); F=[];uv=[]
    m=n if closed else n-1
    uu=np.linspace(0,1,n+1 if closed else n) if uvu is None else np.asarray(uvu)
    vv=np.linspace(0,1,k) if uvv is None else np.asarray(uvv)
    for i in range(k-1):
        for j in range(m):
            j2=(j+1)%n
            q=[(i,j,uu[j]),(i,j2,uu[j+1]),(i+1,j2,uu[j+1]),(i+1,j,uu[j])]
            if flip:q=q[::-1]
            F.append(tuple(a*n+b for a,b,_ in q)); uv+=[(u,vv[a]) for a,_,u in q]
    for c,i,rev in((cap0,0,True),(cap1,k-1,False)):
        if c:
            f=[i*n+j for j in range(n)]; f=f[::-1] if rev!=flip else f
            F.append(tuple(f)); uv+=[(.5,vv[i])]*n
    return V,F,np.array(uv)

def spline(P,k,t=None):
    P=np.asarray(P,float)
    if t is None:
        d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; t=d/d[-1]
    from scipy.interpolate import CubicSpline
    if len(P)==2: return P[0]+(P[1]-P[0])*np.linspace(0,1,k)[:,None]
    return CubicSpline(t,P)(np.linspace(0,1,k))

def frames(C,up):
    T=N(np.gradient(C,axis=0)); up=np.broadcast_to(np.asarray(up,float),C.shape)
    O=N(up-(up*T).sum(1,keepdims=True)*T); return T,np.cross(T,O),O

def tube(C,r,mat,n=6,up=(0,-1,.01),closed=False,w=None,flat=1.):
    C=np.asarray(C,float); T,S,O=frames(C,up); r=np.broadcast_to(r,len(C))
    a=np.arange(n)*2*np.pi/n
    R=C[:,None]+r[:,None,None]*(np.cos(a)[None,:,None]*S[:,None]+flat*np.sin(a)[None,:,None]*O[:,None])
    if closed: R=np.concatenate([R,R[:1]]) 
    V,F,uv=loft(R,cap0=not closed,cap1=not closed)
    return orient(Piece(V,F,mat,uv,w))

def orient(p):
    """flip whole piece if signed volume negative"""
    vol=0
    for f in p.F:
        for i in range(1,len(f)-1):
            vol+=np.dot(p.V[f[0]],np.cross(p.V[f[i]],p.V[f[i+1]]))
    if vol<0:
        q=p.mirror(); p.F=q.F; p.uv=q.uv
    return p

def lock(C,out,width,thick,mat,v,u=(0,1),w=None):
    """hair lock: lens cross-section, broad face looking along `out`"""
    C=np.asarray(C,float); T,S,O=frames(C,out)
    cs=np.array([(-1,0),(-.45,.8),(0,1),(.45,.8),(1,0),(.45,-.45),(-.45,-.45)])
    W=np.asarray(width)[:,None,None]; H=np.asarray(thick)[:,None,None]
    R=C[:,None]+W*cs[None,:,:1]*S[:,None]+H*cs[None,:,1:]*O[:,None]
    uu=u[0]+(u[1]-u[0])*np.array([0,.25,.5,.75,1,.75,.25,0])
    V,F,uv=loft(R,cap0=True,cap1=False,uvu=uu,uvv=v)
    return orient(Piece(V,F,mat,uv,w))

def ellipsoid(c,r,mat,n=12,m=8,w=None,R=None):
    a=np.arange(n)*2*np.pi/n; b=np.linspace(-np.pi/2,np.pi/2,m+1)[1:-1]
    P=np.stack([np.cos(b)[:,None]*np.cos(a),np.cos(b)[:,None]*np.sin(a),np.sin(b)[:,None]*np.ones(n)],-1)*np.asarray(r)
    if R is not None: P=P@np.asarray(R).T
    V,F,uv=loft(P+np.asarray(c),cap0=True,cap1=True); return orient(Piece(V,F,mat,uv,w))

def box(c,axes,half,mat,bev=.25,w=None):
    """rounded-corner plate: axes rows = right, up, out"""
    A=np.asarray(axes,float); h=np.asarray(half,float); b=bev*min(h[0],h[1])
    pts=[]
    for sx,sy,o in((1,1,0),(-1,1,1),(-1,-1,2),(1,-1,3)):
        for q in(0,1,2):
            t=(o+q/2)*np.pi/2; pts.append((sx*(h[0]-b)+b*np.cos(t),sy*(h[1]-b)+b*np.sin(t)))
    pts=np.array(pts); rings=[]
    for z,s in((-1,1),(.6,1),(1,.93)):
        rings.append(np.asarray(c)+(pts*s)@A[:2]+z*h[2]*A[2])
    V,F,uv=loft(rings,cap0=True,cap1=True)
    P=(V-np.asarray(c)); U=np.stack([P@A[0]/h[0]*.5+.5,P@A[1]/h[1]*.5+.5],1)
    uv=np.concatenate([U[list(f)] for f in F]); return orient(Piece(V,F,mat,uv,w))

# ---------------------------------------------------------------- v2 helpers
def gn(sdf): return lambda P:N(grad(sdf,P))
def taper(k,root=.4,a=.35,b=.5,pw=1.7):
    t=np.linspace(0,1,k); return np.interp(t,[0,a*.6,a],[root,.88,1])*(1-.985*np.clip((t-b)/(1-b),0,1)**pw)
def clump(C,out,width,thick,mat,v,u=(0,1),w=None,back=.3,n=5):
    """volumetric hair/fur/petal clump: rounded front face looking along `out`, flatter (or concave) back"""
    C=np.asarray(C,float); out=np.asarray(out,float); width=np.asarray(width,float); thick=np.asarray(thick,float); v=np.asarray(v,float)
    if LOD and len(C)>8:
        i=np.r_[0:len(C)-1:2,len(C)-1]; C=C[i]; width=width[i]; thick=thick[i]; v=v[i]; out=out[i] if out.ndim==2 else out; n=max(3,n-2)
    T,S,O=frames(C,out); a=np.linspace(0,np.pi,n+1)
    x=np.r_[np.cos(a),np.cos(a[1:-1])[::-1]]; y=np.r_[np.sin(a)**.8,-back*np.sin(a[1:-1])[::-1]]
    W=np.asarray(width,float)[:,None]; Hh=np.asarray(thick,float)[:,None]
    R=C[:,None]+(W*x)[...,None]*S[:,None]+(Hh*y)[...,None]*O[:,None]
    uf=(1-np.cos(a))/2; uu=u[0]+(u[1]-u[0])*np.r_[uf,uf[1:-1][::-1],0]
    V,F,uv=loft(R,cap0=True,cap1=True,uvu=uu,uvv=v); return orient(Piece(V,F,mat,uv,w))
def flower(c,axis,s,w,mat='lotus',petals=((5,.9,.85),(5,1.,.5),(3,1.,.2)),up=(0,0,1)):
    """lotus: rings of cupped petals (count, length, openness) around `axis`"""
    A=N(np.asarray(axis,float)); up=np.asarray(up,float)
    if abs(A@up)>.9: up=np.array([0,-1.,0])
    X=N(np.cross(up,A)); Y=np.cross(A,X); out=[]; tt=np.linspace(0,1,9); c=np.asarray(c,float)
    for li,(n,L,op) in enumerate(petals):
        for i in range(n):
            a=2*np.pi*(i+.5*(li%2))/n+.5*np.pi; r=np.cos(a)*X+np.sin(a)*Y
            C=c+s*L*(np.outer(op*.8*np.sin(np.pi*tt*.62),r)+np.outer(tt*(1.1-.35*op),A))
            wd=s*L*.36*np.sin(np.pi*tt**.7)**.75; wd[0]=s*L*.14; wd[-1]=s*L*.012
            out.append(clump(C,np.outer(np.ones(9),r)-np.outer(.7*(tt-.35),A),wd,wd*.26+s*.012,mat,tt*0+.5,w=w,back=-.5,n=4))
    out.append(ellipsoid(c+A*s*.12,(s*.2,)*3,mat,8,6,w)); return out
def gem(c,ax,up,r,h,mat,w=None):
    ax=N(np.asarray(ax,float)); up=np.asarray(up,float); s=N(np.cross(up,ax)); c=np.asarray(c,float)
    V=np.array([c+up*h,c+s*r,c-up*h,c-s*r,c+ax*r*.7,c-ax*r*.5])
    return orient(Piece(V,[(0,4,1),(1,4,2),(2,4,3),(3,4,0),(0,1,5),(1,2,5),(2,3,5),(3,0,5)],mat,w=w))
def along(core,t):
    i=np.asarray(t)*(len(core)-1); return np.stack([np.interp(i,np.arange(len(core)),core[:,j]) for j in range(3)],1)

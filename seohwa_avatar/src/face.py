"""Face skin, eyes, brows and mouth. Every eye/mouth part is a function of its state, so shape keys share topology."""
import numpy as np
from core import *; from figure import *
from parts import add,head,rigid
SKUV=lambda V:np.c_[V[:,0]/.2+.5,(V[:,2]-1.38)/.26]
def corner(F,U): return np.concatenate([U[list(f)] for f in F])
def grid(n,k): return [(j*n+i,j*n+i+1,j*n+n+i+1,j*n+n+i) for j in range(k-1) for i in range(n-1)]
# ---- skull / face skin
zs=np.r_[1.3942,1.396,1.3985,1.402,1.406,np.linspace(1.411,1.60,44 if LOD else 64),1.606,1.611,1.616,1.6195,1.622]
b=np.linspace(0,1,35 if LOD else 49); aa=np.r_[b*np.pi*.5,np.pi*.5+np.linspace(0,1,15 if LOD else 21)[1:]*np.pi*.5]; aa=np.r_[aa,-aa[1:-1][::-1]]
R=np.array([head_pt(aa,zz,0,True) for zz in zs]); V,F,_=loft(R,cap0=True,cap1=True)
p=orient(Piece(V,F,'face',None,head)); p.uv=corner(p.F,SKUV(p.V)); add('Face',p); NSKULL=len(V)

# ---- eyes (her left eye; mirrored for the right)
NS=26; S=np.linspace(0,1,NS)
IN,OUTC=np.array([.0165,1.4745]),np.array([.0660,1.4808]); IC=np.array([.0415,1.4806]); IR=(.0128,.0142)
def lids(state):
    o,mode=state; x=IN[0]+(OUTC[0]-IN[0])*S; base=IN[1]+(OUTC[1]-IN[1])*S
    top=base+.0126*np.clip(np.sin(np.pi*S**.80),0,1)**.60; low=base-.0098*np.clip(np.sin(np.pi*S**1.15),0,1)**.8
    if mode=='joy': t=base+.0060*np.sin(np.pi*S)-.001; tgt=(t,t)
    elif mode=='wide': return x,top+.0036*np.sin(np.pi*S),low-.0014*np.sin(np.pi*S)
    elif mode=='angry': return x,top-.0070*(1-S)**1.2*np.sin(np.pi*np.minimum(S*2,1)/2),low+.0014*np.sin(np.pi*S)
    elif mode=='sad': return x,top-.0050*S**1.5*np.sin(np.pi*S)**.5,low
    else: t=low+.0020; t=t*np.sin(np.pi*S)**.3+base*(1-np.sin(np.pi*S)**.3); tgt=(t,t)
    return x,tgt[0]+(top-tgt[0])*o,tgt[1]+(low-tgt[1])*o
def eyewhite(st):
    x,t,l=lids(st); g=np.linspace(-.12,1.12,5); return np.concatenate([on_face(np.c_[x,l+(t-l)*k],np.full(NS,.0004)) for k in g])
def patch(st):
    """skin around the eye opening, so the lids can close over the eyeball decals"""
    x,t,l=lids(st); ox=np.r_[x,x[1:-1][::-1]]; oz=np.r_[t,l[1:-1][::-1]]
    x0,t0,l0=lids((1,'')); cx,cz=.0413,1.478; rx=np.r_[x0,x0[1:-1][::-1]]; rz=np.r_[t0,l0[1:-1][::-1]]
    an=np.arctan2((rz-cz)/.68,rx-cx); EX,EZ=cx+.0318*np.cos(an),cz+.0238*np.sin(an); out=[]
    for k,o in((0,.0019),(.12,.0021),(.45,.0016),(.8,.0004),(1,-.0014)): out.append(on_face(np.c_[ox*(1-k)+EX*k,oz*(1-k)+EZ*k],np.full(len(ox),o)))
    return np.concatenate(out)
def strip(x,z,w0,w1,o):  # line strip; w0 below, w1 above
    return np.concatenate([on_face(np.c_[x,z-w0],np.full(len(x),o)),on_face(np.c_[x,z+w1],np.full(len(x),o+.0004))])
def lash(st):
    x,t,l=lids(st); w=.0013+.0048*np.sin(np.pi*np.clip(S*.60+.14,0,1))**2*np.minimum(1,(1-S)*10+.3)
    xx=x.copy(); xx[-2:]+=[.0014,.0046]; zz=t.copy(); zz[-2:]+=[.0002,.0016]; return strip(xx,zz,.0011*np.minimum(1,(1-S)*10+.1),w,.0026)
def lash2(st): # outer lash tufts
    x,t,l=lids(st); P=[]
    for i,(dx,dz) in((19,(.0056,.0066)),(22,(.0070,.0048)),(24,(.0066,.0018))):
        q=np.array([x[i],t[i]]); d=np.array([dx,dz]); n=np.array([-dz,dx])*.22; P+=[q-n,q+n,q+d]
    return on_face(np.array(P),np.full(9,.0030))
def low(st):
    x,t,l=lids(st); w=.0010*sstep(.30,.9,S)+.00018; return strip(x,l,w,w*.3,.0026)
def crease(st):
    x,t,l=lids(st); x0,t0,_=lids((1,'')); z=np.maximum(t0+.0048,t+.0048)-.0012*np.abs(S-.5); w=.00055*np.sin(np.pi*S)**.7; return strip(x,z,w,w,.0016)
def brow(dz=0,tilt=0):
    s=np.linspace(0,1,14); x=.0185+.046*s; z=1.5110+.0042*np.sin(np.pi*s*.8)-.0018*s+dz+tilt*(1-2*s); w=.0012*np.sin(np.pi*(s*.86+.1))**.6; return strip(x,z,w,w,.0022)
STATES={'blink':(0,''),'happy':(0,'joy'),'surprised':(1,'wide'),'angry':(1,'angry'),'sad':(1,'sad')}
BR={'happy':(.003,0),'surprised':(.006,0),'angry':(-.003,-.0045),'sad':(.0005,.0045)}
def eyepiece(fn,F,mat,uv=None):
    V=fn((1,'')); f=F[len(F)//2]
    if np.cross(V[f[1]]-V[f[0]],V[f[2]]-V[f[0]])[1]>0:
        F=[g[::-1] for g in F]; uv=None if uv is None else np.concatenate([uv[i:i+4][::-1] for i in range(0,len(uv),4)])
    p=Piece(V,F,mat,uv,head); K={k:fn(s) for k,s in STATES.items()}
    L=Piece(V,p.F,mat,p.uv,head); Rr=p.mirror(head)
    for side,q,sg in(('L',L,1),('R',Rr,-1)):
        for k,v in K.items(): q.keys[k]=v*[sg,1,1]
        q.keys['blink'+side]=K['blink']*[sg,1,1]
    add('Face',L,Rr)
GW=grid(NS,5); eyepiece(eyewhite,GW,'eyewhite',corner(GW,np.c_[np.tile(S,5),np.repeat(np.linspace(0,1,5),NS)]))
m=2*NS-2; FP=[(j*m+i,j*m+(i+1)%m,(j+1)*m+(i+1)%m,(j+1)*m+i) for j in range(4) for i in range(m)]
eyepiece(patch,FP,'lid',corner(FP,SKUV(patch((1,'')))))
eyepiece(lash,grid(NS,2),'lash'); eyepiece(lash2,[(0,1,2),(3,4,5),(6,7,8)],'lash'); eyepiece(low,grid(NS,2),'lash'); eyepiece(crease,grid(NS,2),'crease')
B=brow(); FB=grid(14,2)
if np.cross(B[1]-B[0],B[15]-B[0])[1]>0: FB=[f[::-1] for f in FB]
p=Piece(B,FB,'brow',None,head)
for sg in(1,-1):
    q=p if sg==1 else p.mirror(head); q=Piece(q.V,q.F,'brow',None,head)
    for k,a in BR.items(): q.keys[k]=brow(*a)*[sg,1,1]
    add('Face',q)
def irisP(off=.0011):
    r=np.linspace(0,1,6)[1:]; a=np.arange(32)*2*np.pi/32; XY=np.r_[[[0,0]],np.concatenate([np.c_[k*np.cos(a),k*np.sin(a)] for k in r])]
    V=on_face(IC+XY*IR,np.full(len(XY),off)); F=[(0,1+i,1+(i+1)%32) for i in range(32)]+[(1+j*32+i,1+j*32+32+i,1+j*32+32+(i+1)%32,1+j*32+(i+1)%32) for j in range(4) for i in range(32)]
    return V,F,XY*.5*.98+.5
V,F,U=irisP(); Vback=irisP(-.0060)[0]
if np.cross(V[F[0][1]]-V[F[0][0]],V[F[0][2]]-V[F[0][0]])[1]>0:F=[f[::-1] for f in F]
add('Face',Piece(V,F,'iris',corner(F,U),rigid('leftEye'),{k:Vback for k in('blink','blinkL','happy')}))
F2=[f[::-1] for f in F]; Um=U.copy(); Um[:,0]=1-U[:,0]
add('Face',Piece(V*[-1,1,1],F2,'iris',corner(F2,Um),rigid('rightEye'),{k:Vback*[-1,1,1] for k in('blink','blinkR','happy')}))
# ---- mouth
MS=np.linspace(-1,1,17); MZ=1.4235
def mouth(w=.0100,up=0,dn=0,sm=.0024,part=0):
    x=MS*w; c=MZ+sm*(MS**2)-sm*.4; e=np.sqrt(np.clip(1-MS**2,0,1)); t=c+up*e**.8; l=c-dn*e; lw=.00058*(e*.8+.25)
    if part==0: return np.concatenate([on_face(np.c_[x,l+(t-l)*k],np.full(17,.0012)) for k in(0,.33,.66,1)])
    if part==1: return strip(x,t,lw,lw,.0019)
    if part==2: return strip(x,l,lw*.8,lw*.8,.0019)
    if part==4: return np.concatenate([on_face(np.c_[x*.84,t-(t-l)*k*e**.5],np.full(17,.0016)) for k in(.24,.0)])   # upper teeth
    tz=l+(t-l)*.42; return np.concatenate([on_face(np.c_[x*.72,l+(tz-l)*k*e+.0002],np.full(17,.0015)) for k in(0,.5,1)])
MK={'aa':(.0095,.0035,.0125,.001),'ih':(.0120,.0018,.0050,.0022),'ou':(.0052,.0028,.0050,.0),'ee':(.0112,.0025,.0078,.0018),'oh':(.0070,.0040,.0100,0),
    'happy':(.0135,.0005,.0105,.0050),'sad':(.0085,0,0,-.0028),'angry':(.0090,0,0,-.0020),'surprised':(.0055,.0030,.0070,0)}
for part,mat,k in((0,'mouthin',4),(3,'tongue',3),(4,'teeth',2),(1,'lip',2),(2,'lip',2)):
    V=mouth(part=part); F=grid(17,k); T_=mouth(*MK['aa'],part=part); f=F[len(F)//2]
    if np.cross(T_[f[1]]-T_[f[0]],T_[f[2]]-T_[f[0]])[1]>0:F=[g[::-1] for g in F]
    add('Face',Piece(V,F,mat,None,head,{n:mouth(*q,part=part) for n,q in MK.items()}))

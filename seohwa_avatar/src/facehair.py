"""Face (with shape keys), fox ears, hair."""
import numpy as np
from core import *; from figure import *
from parts import add,both,head,rng,flower,rigid
SKUV=lambda V:np.c_[V[:,0]/.2+.5,(V[:,2]-1.38)/.26]
def corner(F,U): return np.concatenate([U[list(f)] for f in F])
# ---- skull / face skin
zs=np.r_[1.3942,1.396,1.3985,1.402,1.406,np.linspace(1.411,1.60,46),1.606,1.611,1.616,1.6195,1.622]
b=np.linspace(0,1,37)**1.0; aa=np.r_[b*np.pi*.5,np.pi*.5+np.linspace(0,1,17)[1:]*np.pi*.5]; aa=np.r_[aa,-aa[1:-1][::-1]]
R=np.array([head_pt(aa,zz,0,True) for zz in zs]); V,F,_=loft(R,cap0=True,cap1=True)
p=orient(Piece(V,F,'face',None,head)); p.uv=corner(p.F,SKUV(p.V)); add('Face',p)

# ---- eyes: everything is a function of the lid state, so shape keys share topology
NS=22; S=np.linspace(0,1,NS)
IN,OUTC=np.array([.0190,1.4785]),np.array([.0625,1.4835])
def lids(state):
    o,mode=state; x=IN[0]+(OUTC[0]-IN[0])*S; base=IN[1]+(OUTC[1]-IN[1])*S
    top=base+.0152*np.clip(np.sin(np.pi*S**.86),0,1)**.62; low=base-.0115*np.clip(np.sin(np.pi*S**1.12),0,1)**.75
    if mode=='joy': t=base+.0065*np.sin(np.pi*S)-.001; tgt=(t,t)
    elif mode=='wide': tgt=(top+.003*np.sin(np.pi*S),low-.0012*np.sin(np.pi*S)); return x,tgt[0],tgt[1]
    elif mode=='angry': tgt=(top-.008*(1-S)**1.2*np.sin(np.pi*np.minimum(S*2,1)/2),low+.0015*np.sin(np.pi*S)); return x,tgt[0],tgt[1]
    elif mode=='sad': tgt=(top-.0055*S**1.5*np.sin(np.pi*S)**.5,low); return x,tgt[0],tgt[1]
    else: t=low+.0022; t=t*np.sin(np.pi*S)**.3+base*(1-np.sin(np.pi*S)**.3); tgt=(t,t)
    return x,tgt[0]+(top-tgt[0])*o,tgt[1]+(low-tgt[1])*o
def eyewhite(st):
    x,t,l=lids(st); g=np.linspace(-.12,1.12,5); return np.concatenate([on_face(np.c_[x,l+(t-l)*k],np.full(NS,.0004)) for k in g])
def grid(n,k): return [(j*n+i,j*n+i+1,j*n+n+i+1,j*n+n+i) for j in range(k-1) for i in range(n-1)]
RIM=np.linspace(0,2*np.pi,2*NS-2,endpoint=False)
def patch(st):
    x,t,l=lids(st); ox=np.r_[x,x[1:-1][::-1]]; oz=np.r_[t,l[1:-1][::-1]]
    x0,t0,l0=lids((1,'')); cx,cz=.0405,1.4845; rx=np.r_[x0,x0[1:-1][::-1]]; rz=np.r_[t0,l0[1:-1][::-1]]
    an=np.arctan2((rz-cz)/.62,rx-cx); EX,EZ=cx+.0285*np.cos(an),cz+.0245*np.sin(an); out=[]
    for k,o in((0,.0019),(.12,.0021),(.45,.0016),(.8,.0004),(1,-.0014)): out.append(on_face(np.c_[ox*(1-k)+EX*k,oz*(1-k)+EZ*k],np.full(len(ox),o)))
    return np.concatenate(out)
def strip(x,z,w0,w1,o):  # line strip; w0 below, w1 above
    return np.concatenate([on_face(np.c_[x,z-w0],np.full(len(x),o)),on_face(np.c_[x,z+w1],np.full(len(x),o+.0004))])
def lash(st):
    x,t,l=lids(st); w=.0012+.0042*np.sin(np.pi*np.clip(S*.62+.10,0,1))**2*np.minimum(1,(1-S)*9+.25)
    xx=x.copy(); xx[-2:]+=[.0015,.0052]; zz=t.copy(); zz[-2:]+=[.0002,.0022]; return strip(xx,zz,.0010*np.ones(NS)*np.minimum(1,(1-S)*9+.1),w,.0026)
def lash2(st): # outer lash tufts
    x,t,l=lids(st); P=[]
    for i,(dx,dz) in((15,(.0060,.0078)),(18,(.0072,.0062)),(20,(.0066,.0030))):
        q=np.array([x[i],t[i]]); d=np.array([dx,dz]); n=np.array([-dz,dx])*.20; P+=[q-n,q+n,q+d]
    return on_face(np.array(P),np.full(9,.0030))
def low(st):
    x,t,l=lids(st); w=.0011*sstep(.25,.85,S)+.0002; return strip(x,l,w,w*.3,.0026)
def crease(st):
    x,t,l=lids(st); x0,t0,_=lids((1,'')); z=np.maximum(t0+.0062,t+.0062)-.0015*np.abs(S-.5); w=.0005*np.sin(np.pi*S); return strip(x,z,w,w,.0016)
def brow(dz=0,tilt=0):
    s=np.linspace(0,1,12); x=.0165+.045*s; z=1.5215+.0045*np.sin(np.pi*s*.8)-.002*s+dz+tilt*(1-2*s); w=.0013*np.sin(np.pi*(s*.86+.1))**.6; return strip(x,z,w,w,.0022)
STATES={'blink':(0,''),'happy':(0,'joy'),'surprised':(1,'wide'),'angry':(1,'angry'),'sad':(1,'sad')}
BR={'happy':(.003,0),'surprised':(.006,0),'angry':(-.003,-.0045),'sad':(.0005,.0045)}
def eyepiece(fn,F,mat,uv=None):
    V=fn((1,'')); p=Piece(V,F,mat,uv,head)
    f=F[len(F)//2]; 
    if np.cross(V[f[1]]-V[f[0]],V[f[2]]-V[f[0]])[1]>0:
        F=[g[::-1] for g in F]; p=Piece(V,F,mat,None if uv is None else np.concatenate([uv[i:i+4][::-1] for i in range(0,len(uv),4)]),head)
    K={k:fn(s) for k,s in STATES.items()}
    L=Piece(V,p.F,mat,p.uv,head); Rr=p.mirror(head)
    for side,q,sg in(('L',L,1),('R',Rr,-1)):
        for k,v in K.items():
            v=v*[sg,1,1]
            if k=='blink': q.keys['blink'+side]=v
            q.keys[k]=v
        q.keys['blink']=K['blink']*[sg,1,1]
    add('Face',L,Rr)
eyepiece(eyewhite,grid(NS,5),'eyewhite')
m=2*NS-2; FP=[(j*m+i,j*m+(i+1)%m,(j+1)*m+(i+1)%m,(j+1)*m+i) for j in range(4) for i in range(m)]
V0=patch((1,'')); eyepiece(patch,FP,'lid',corner(FP,SKUV(V0)))
eyepiece(lash,grid(NS,2),'lash'); eyepiece(lash2,[(0,1,2),(3,4,5),(6,7,8)],'lash'); eyepiece(low,grid(NS,2),'lash'); eyepiece(crease,grid(NS,2),'crease')
B=brow(); p=Piece(B,[f[::-1] for f in grid(12,2)] if np.cross(B[1]-B[0],B[13]-B[0])[1]>0 else grid(12,2),'brow',None,head)
for sg in(1,-1):
    q=p if sg==1 else p.mirror(head); q=Piece(q.V,q.F,'brow',None,head); 
    for k,a in BR.items(): q.keys[k]=brow(*a)*[sg,1,1]
    add('Face',q)
IC=np.array([.0400,1.4855])
def irisP(off=.0011):
    r=np.linspace(0,1,5)[1:]; a=np.arange(28)*2*np.pi/28; XY=np.r_[[[0,0]],np.concatenate([np.c_[k*np.cos(a),k*np.sin(a)] for k in r])]
    V=on_face(IC+XY*[.0122,.0162],np.full(len(XY),off)); F=[(0,1+i,1+(i+1)%28) for i in range(28)]+[(1+j*28+i,1+j*28+28+i,1+j*28+28+(i+1)%28,1+j*28+(i+1)%28) for j in range(3) for i in range(28)]
    return V,F,XY*.5*.98+.5
V,F,U=irisP(); Vback=irisP(-.0060)[0]
if np.cross(V[F[0][1]]-V[F[0][0]],V[F[0][2]]-V[F[0][0]])[1]>0:F=[f[::-1] for f in F]
add('Face',Piece(V,F,'iris',corner(F,U),rigid('leftEye'),{k:Vback for k in('blink','blinkL','happy')}))
F2=[f[::-1] for f in F]; U2=U.copy(); U2[:,0]=U[:,0]; Um=U.copy(); Um[:,0]=1-U[:,0]
add('Face',Piece(V*[-1,1,1],F2,'iris',corner(F2,Um),rigid('rightEye'),{k:Vback*[-1,1,1] for k in('blink','blinkR','happy')}))
# ---- mouth
MS=np.linspace(-1,1,15); MZ=1.4300
def mouth(w=.0105,up=0,dn=0,sm=.0022,part=0):
    x=MS*w; c=MZ+sm*(MS**2)-sm*.4; e=np.sqrt(np.clip(1-MS**2,0,1)); t=c+up*e**.8; l=c-dn*e; lw=.00062*(e*.8+.25)
    if part==0: return np.concatenate([on_face(np.c_[x,l+(t-l)*k],np.full(15,.0012)) for k in(0,.33,.66,1)])
    if part==1: return strip(x,t,lw,lw,.0018)
    if part==2: return strip(x,l,lw*.8,lw*.8,.0018)
    tz=l+(t-l)*.42; return np.concatenate([on_face(np.c_[x*.72,l+(tz-l)*k*e+.0002],np.full(15,.0015)) for k in(0,.5,1)])
MK={'aa':(.0095,.0035,.0125,.001),'ih':(.0120,.0018,.0050,.0022),'ou':(.0052,.0028,.0050,.0),'ee':(.0112,.0025,.0078,.0018),'oh':(.0070,.0040,.0100,0),
    'happy':(.0135,.0005,.0105,.0050),'sad':(.0085,0,0,-.0028),'angry':(.0090,0,0,-.0020),'surprised':(.0055,.0030,.0070,0)}
for part,mat,k in((0,'mouthin',4),(3,'tongue',3),(1,'lip',2),(2,'lip',2)):
    V=mouth(part=part); F=grid(15,k); T_=mouth(*MK['aa'],part=part); f=F[len(F)//2]
    if np.cross(T_[f[1]]-T_[f[0]],T_[f[2]]-T_[f[0]])[1]>0:F=[g[::-1] for g in F]
    add('Face',Piece(V,F,mat,None,head,{n:mouth(*q,part=part) for n,q in MK.items()}))

# ================= ears =================
def ear():
    out=[]; B=np.array([.0785,.018,1.590]); Tp=np.array([.139,.012,1.706]); wv=N(np.array([-.072,-.004,.050])); vv=1-(1-np.linspace(0,1,12))**1.35
    C=np.stack([np.interp(vv,np.linspace(0,1,40),q) for q in spline([B,(B+Tp)/2+[-.004,0,.002],Tp],40).T],1); ax_=N(Tp-B); fn=N(np.cross(wv,ax_)); fn=fn if fn[1]<0 else -fn; fn=N(fn+[.22,0,0])
    w=.0445*(1-vv**1.45)+.0004; bk=.034*(1-vv)**.8+.0008
    a=np.linspace(0,np.pi,9); R=[]
    for c,wi,bi in zip(C,w,bk):
        back=[c+wv*wi*np.cos(t)-fn*bi*np.sin(t) for t in a]; fr=[c+wv*wi*k-fn*bi*.42*(1-k*k) for k in(-.66,-.33,0,.33,.66)]; R.append(back+fr)
    V,F,uv=loft(R,cap0=True,cap1=True,uvv=.62+.0*vv); 
    uv[:,1]=np.interp((V[np.array([i for f in F for i in f])]@ax_-B@ax_)/np.linalg.norm(Tp-B),[0,.68,1],[.62,.50,.24]); out.append(orient(Piece(V,F,'hair',uv)))
    R=[[c+wv*wi*k*.68-fn*(bi*.42*(1-(k*.68)**2)-.0016)+ax_*.004 for k in np.linspace(-1,1,7)] for c,wi,bi in zip(C[:-1],w[:-1],bk[:-1])]
    V,F,uv=loft(R,closed=False); F_=F if np.cross(V[F[0][1]]-V[F[0][0]],V[F[0][2]]-V[F[0][0]])@fn>0 else [f[::-1] for f in F]; out.append(Piece(V,F_,'earpink',uv*0))
    for k,(o,L,sd) in enumerate(((-.030,.040,-.55),(-.019,.050,-.30),(-.006,.056,-.08),(.008,.054,.12),(.020,.046,.34),(.030,.034,.6),(.0,.036,.0),(-.024,.030,-.7))):
        s0=B+wv*o+fn*(-.004+.004*(k%2))-ax_*.006; d_=N(ax_+wv*sd+fn*.30); C2=spline([s0,s0+d_*L*.55+fn*.004,s0+d_*L-fn*.001],7); L*=1.12; wd=.0095*np.array([.8,1,.98,.86,.66,.38,.02]); out.append(lock(C2,fn,wd,wd*.4,'white',np.linspace(0,1,7)))
    return out,C,w,wv,fn
E_,EC,EW,Ewv,Efn=ear()
for q in E_: both('Hair',q,rigid('leftEar'),rigid('rightEar'))
q=EC[7]-Ewv*EW[7]; a=np.linspace(0,2*np.pi,17); add('Accessories',tube(np.stack([q[0]+.0010+.0075*np.cos(a),q[1]+0*a,q[2]-.002+.0075*np.sin(a)],1),.0015,'gold',w=rigid('leftEar')))

# ================= hair =================
def vz(z): return np.where(z<1.30,(z-.955)/.345*.5,.5+(z-1.30)/.35*.5).clip(.002,.998)
def rib(k,root=.4,a=.35,b=.5,pw=1.7):
    t=np.linspace(0,1,k); return np.interp(t,[0,a*.6,a],[root,.88,1])*(1-.985*np.clip((t-b)/(1-b),0,1)**pw)
def H(P,w,out,thick=.30,mat='hair',v=None,wt=head,k=16,prof=None,raw=False):
    C=np.asarray(P) if raw else spline(P,k); k=len(C); W=w*(rib(k) if prof is None else prof)
    O=out(C) if callable(out) else out; add('Hair',lock(C,O,W,W*thick+.0004,mat,vz(C[:,2]) if v is None else v,(lambda r:(r,r+.22))(rng.random()),wt))
radial=lambda C:N((C-[0,.03,0])*[1,1,0]+[0,0,.0])+np.c_[0*C[:,:2],sstep(1.56,1.64,C[:,2])*1.6]
# scalp cap
zz=np.linspace(1.405,1.6365,30); an=np.linspace(0,2*np.pi,72,endpoint=False)
R=np.array([head_pt(an,z_,.0105) for z_ in zz]); V,F,_=loft(R,cap1=True); T=np.array([t for f in F for t in [(f[0],f[i],f[i+1]) for i in range(1,len(f)-1)]])
ang=np.abs(np.arctan2(V[:,0],-(V[:,1]-.02))); hl=np.interp(ang,[0,.9,1.25,1.55,1.75,3.2],[1.560,1.555,1.530,1.47,1.415,1.39])
a_,b_=clip(V,T,V[:,2]-hl); 
if ((np.cross(a_[b_[:,1]]-a_[b_[:,0]],a_[b_[:,2]]-a_[b_[:,0]]))*(a_[b_].mean(1)-[0,.03,1.5])).sum()<0:b_=b_[:,::-1]
add('Hair',Piece(a_,b_,'hair',np.stack([np.arctan2(a_[b_].reshape(-1,3)[:,0],-a_[b_].reshape(-1,3)[:,1]+.02)/1.2,vz(a_[b_].reshape(-1,3)[:,2])],1),head))
def onhead(a,z0,z1,d,k,hold=1.50):
    """path from crown down at azimuth a; stops shrinking below `hold`"""
    z=z0+(z1-z0)*np.linspace(0,1,k)**1.0; a=np.broadcast_to(a,z.shape); P=head_pt(a,np.maximum(z,hold),d); P[:,2]=z; return P
def bang(adeg,tip,w,d=.0145,curl=0.,mat='hair',ztop=1.6382,k=16,thick=.26,dy=0,prof=None):
    t=1-(1-np.linspace(0,1,k))**1.15
    # equal steps along the arc: crown -> brow -> tip
    zz=ztop-(ztop-tip)*(t**1.55); aa=np.radians(adeg)*(.75+.25*np.minimum(1,t*1.6))+curl*np.maximum(0,t-.6)**2
    P=head_pt(aa,np.maximum(zz,1.497),d+.004*np.sin(np.pi*t)); P[:,2]=zz; P[:,1]+=dy*np.maximum(0,t-.5)
    H(P,w,radial,thick,mat,vz(zz)*(1-sstep(.55,1,t))+.37*sstep(.55,1,t),head,raw=True,prof=np.interp(t,[0,.25,.5],[.30,.78,1])*(1-.985*np.clip((t-.45)/.55,0,1)**2.1) if prof is None else prof)
#      azimuth tip  half-width
for a,tp,w,cu in((-80,1.428,.0175,.35),(-63,1.458,.0185,.55),(-45,1.490,.0190,.75),(-27,1.487,.0180,.95),(-10,1.470,.0165,.70),
    (8,1.478,.0150,-1.0),(25,1.489,.0180,-.80),(43,1.492,.0190,-.65),(61,1.462,.0185,-.65),(79,1.430,.0175,-.35)): bang(a,tp,w,curl=cu)
for a,tp,w,cu in((-45,1.512,.012,-.4),(-18,1.506,.011,-.4),(8,1.500,.011,.5),(-1,1.498,.0150,.0),(33,1.510,.012,.4),(60,1.505,.012,.3),(-60,1.505,.012,-.2)): bang(a,tp,w,.0120,cu)
for a,tp,zt in((-20,1.500,1.590),(-61,1.462,1.575),(9,1.490,1.606),(33,1.500,1.580),(63,1.462,1.575)): bang(a,tp,.0026,.0178,-.35*np.sign(a),'pink',zt,thick=.6)
# face-framing side locks
for sg in(1,-1):
    for a,tp,w,cu,m,d in((90,1.392,.0150,-.75,'hair',.0165),(82,1.405,.0115,-.65,'hair',.0135),(100,1.372,.0145,-.45,'hair',.015),(86,1.388,.0032,-.85,'pink',.0205),(108,1.352,.013,-.3,'hair',.014)):
        bang(sg*a,tp,w,d,sg*cu*1.3,m,1.637 if m=='hair' else 1.560,20,.30 if m=='hair' else .6,dy=-.03)
# long back hair
LEN=40
ZB=np.array([1.42,1.30,1.17,1.04])
def w_long(sideidx):
    def w(P):
        z=P[:,2]; k=np.interp(z,ZB[::-1],[3,2,1,0]); W={'head':sstep(1.38,1.46,z)}; r=1-W['head']
        for b in range(4):W[f'Hair{sideidx}_{b}']=r*np.clip(1-np.abs(k-b),0,1)
        return W
    return w
def longlock(adeg,xe,ze,ye,w,d,curl,mat='hair',thick=.22,wave=.0):
    s=onhead(np.radians(adeg),1.6375,1.50,d,9); s=s[[0,1,2,4,6,8]]; e=s[-1]; sg=np.sign(xe) if xe else 1
    xm=lambda f:e[0]+(xe-e[0])*f
    yb=.128+d*1.2-.030*sstep(.10,.2,abs(xe))
    zl=lambda f:1.425+(ze-1.425)*f
    P=np.r_[s,[[xm(.08),max(e[1]+.004,yb-.012),1.425],[xm(.42),yb+.018,zl(.30)],[xm(.84)+wave,yb+.030,zl(.62)],[xm(1.02)-curl*.25,ye,zl(.86)],[xm(1.0)+curl*.35,ye+.006,zl(.955)],[xm(1.0)+curl*1.5,ye+.016,ze]]]
    side=int(np.clip(round((xe+.24)/.48*4),0,4)); H(P,w,lambda C:N(np.c_[C[:,0]*.9,np.maximum(C[:,1]-.0,.03),0*C[:,0]]+np.c_[0*C[:,:2],sstep(1.56,1.64,C[:,2])*.2]),thick,mat,None,w_long(side),k=24,
      prof=np.interp(np.linspace(0,1,24),[0,.2,.45,.7],[.35,.75,.95,1.05])*(1-.985*np.clip((np.linspace(0,1,24)-.62)/.38,0,1)**1.9))
for i,a in enumerate(np.linspace(112,248,11)):   # under layer
    f=(180-a)/68; longlock(a,f*.200,1.000+.085*abs(f)**1.6,.158-.03*abs(f),.036,.012,.012*np.sign(f+.01))
for i,a in enumerate(np.linspace(106,254,12)):   # outer layer
    f=(180-a)/74; longlock(a,f*.236+rng.uniform(-.008,.008),0.985+.120*abs(f)**1.5+rng.uniform(-.012,.02),.178-.035*abs(f),.036,.0175,.024*np.sign(f)*(1 if i%2 else -.6),wave=.006*(-1)**i)
for sg in(1,-1):  # flicks that leave the silhouette
    longlock(180-sg*82,sg*.262,1.115,.115,.021,.016,sg*.022); longlock(180-sg*84,sg*.240,1.030+.03,.125,.024,.0165,-sg*.024); longlock(180-sg*80,sg*.236,1.190,.105,.017,.018,sg*.012)
for a,xe,ze in((116,.225,1.085),(135,.15,1.05),(152,.085,1.06),(208,-.085,1.06),(225,-.15,1.05),(244,-.225,1.085)): longlock(a,xe,ze,.192-.10*abs(xe),.0036,.0215,.012*np.sign(xe),'pink',.55)
# two-side-up tails
TIE=np.array([.0985,.034,1.572])
def w_pt(sd):
    def w(P):
        d=np.linalg.norm(np.abs(P)-TIE,axis=1); k=np.clip(d/.075-.35,0,2.0); i=np.floor(k); W={'head':np.clip(1-d/.03,0,1)}; r=1-W['head']
        for b in range(3): W[f'{sd}Twin{b}']=r*np.clip(1-np.abs(k-b),0,1)
        return W
    return w
vt=np.interp(np.linspace(0,1,18),[0,.15,.6,1],[.80,.72,.55,.30])
for sg,sd in((1,'left'),(-1,'right')):
    for i,(x1,z1,x2,z2,xt,zt,y,w,m) in enumerate(((.128,1.590,.170,1.515,.157,1.372,.030,.0195,'hair'),(.133,1.592,.178,1.505,.192,1.385,.040,.0190,'hair'),(.120,1.585,.150,1.505,.140,1.392,.034,.0170,'hair'),
        (.130,1.588,.166,1.500,.176,1.366,.056,.0190,'hair'),(.135,1.588,.182,1.490,.224,1.432,.045,.0140,'hair'),(.125,1.580,.156,1.480,.150,1.376,.062,.0150,'hair'),(.134,1.582,.176,1.470,.208,1.395,.060,.0100,'hair'),
        (.124,1.590,.152,1.490,.150,1.395,.024,.0026,'pink'),(.136,1.594,.185,1.495,.199,1.395,.034,.0026,'pink'))):
        M=lambda p:np.array(p)*[sg,1,1]
        P=np.array([M(TIE+[-.006,0,0]),M((x1,(y+.034)/2,z1)),M((x2,y,z2)),M(((x2*.6+xt*.4)+.006,y+.004,z2*.45+zt*.55)),M((xt,y+.006,zt))])
        H(P,w,lambda C:N((C-[sg*.12,.045,0])*[1,2.2,0]+[sg*.012,-.012,0]),.45 if m=='hair' else .6,m,vt,w_pt(sd),18,rib(18,.5,.3,.5,1.9))
    # cord, bow, tassel
    M=lambda p:np.array(p)*[sg,1,1]; a=np.linspace(0,2*np.pi,15); acc=[]
    ax_=N(M((.6,0,.5))); u1=N(np.cross(ax_,(0,1,0))); u2=np.cross(ax_,u1)
    acc.append(tube(M(TIE+[.003,0,.003])+.0145*(np.outer(np.cos(a),u1)+np.outer(np.sin(a),u2)),.0030,'pink',w=head,up=ax_))
    for yy in(-1,1):   # visible from front and back
        kn=M((.103,.034+yy*.017,1.560)); acc.append(ellipsoid(kn,(.0045,)*3,'pink',8,6,head))
        for k in(1,-1):
            th=np.linspace(0,1,13); lp=np.stack([k*.020*np.sin(np.pi*th)**.8,0*th+yy*.004*np.sin(np.pi*th),-.004-.012*np.sin(np.pi*th)+.010*np.sin(2*np.pi*th)],1); acc.append(tube(kn+lp,.0016,'pink',5,w=head))
        if yy*1==1 or sg==-1 or True:
            xo=.1035; C=np.array([kn,M((xo+.001,kn[1]+yy*.004,1.530)),M((xo,kn[1]+yy*.004,1.500))]); acc.append(tube(spline(C,6),.0013,'pink',5,w=head))
            zt=np.array([1.503,1.500,1.496,1.492,1.470,1.450]); acc.append(tube(np.c_[0*zt+sg*xo,0*zt+kn[1]+yy*.004,zt],np.array([.002,.0045,.0038,.0050,.0066,.0076]),'pink',8,w=head))
    add('Accessories',*acc)
add('Accessories',*flower((.093,-.052,1.580),(.42,-1,.18),.036,head,up=(0,0,1)))

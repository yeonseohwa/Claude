"""Fox ears, hair and hair ornaments. Hair is built from overlapping volumetric clumps so only the tips separate."""
import numpy as np
from core import *; from figure import *
from parts import add,both,head,rng,rigid
def vz(z): return np.where(z<1.30,(z-.955)/.345*.5,.5+(z-1.30)/.35*.5).clip(.002,.998)
def H(C,w,out,th=.42,mat='hair',v=None,wt=head,prof=None,back=.3,n=5):
    C=np.asarray(C,float); k=len(C); W=w*(taper(k) if prof is None else prof); O=out(C) if callable(out) else out; r=rng.random()*.7
    add('Hair',clump(C,O,W,W*th+.0005,mat,vz(C[:,2]) if v is None else v,(r,r+.3),wt,back,n))
radial=lambda C:N((C-[0,.03,0])*[1,1,0])+np.c_[0*C[:,:2],sstep(1.56,1.64,C[:,2])*1.6]

# ================= ears =================
def ear():
    out=[]; B=np.array([.0785,.018,1.590]); Tp=np.array([.140,.012,1.708]); wv=N(np.array([-.072,-.004,.050])); vv=1-(1-np.linspace(0,1,18))**1.35
    C=along(spline([B,(B+Tp)/2+[-.005,0,.003],Tp],40),vv); ax_=N(Tp-B); fn=N(np.cross(wv,ax_)); fn=fn if fn[1]<0 else -fn; fn=N(fn+[.22,0,0])
    w=.0450*(1-vv**1.45)+.0004; bk=.034*(1-vv)**.8+.0008; a=np.linspace(0,np.pi,11); R=[]
    for c,wi,bi in zip(C,w,bk):
        back=[c+wv*wi*np.cos(t)-fn*bi*np.sin(t) for t in a]; fr=[c+wv*wi*k-fn*bi*.42*(1-k*k) for k in(-.75,-.5,-.25,0,.25,.5,.75)]; R.append(back+fr)
    V,F,uv=loft(R,cap0=True,cap1=True); ix=np.array([i for f in F for i in f])
    uv[:,1]=np.interp((V[ix]@ax_-B@ax_)/np.linalg.norm(Tp-B),[0,.6,1],[.62,.50,.27]); uv[:,0]*=2; out.append(orient(Piece(V,F,'hair',uv)))
    R=[[c+wv*wi*k*.70-fn*(bi*.42*(1-(k*.70)**2)-.0016)+ax_*.004 for k in np.linspace(-1,1,9)] for c,wi,bi in zip(C[:-1],w[:-1],bk[:-1])]
    V,F,uv=loft(R,closed=False); F_=F if np.cross(V[F[0][1]]-V[F[0][0]],V[F[0][2]]-V[F[0][0]])@fn>0 else [f[::-1] for f in F]
    uv=np.concatenate([np.c_[0*V[list(f),0]+.5,(V[list(f)]@ax_-B@ax_)/np.linalg.norm(Tp-B)] for f in F_]); out.append(Piece(V,F_,'earin',uv))
    for k,(o,L,sd,wd) in enumerate(((-.020,.030,-.42,.0105),(-.012,.042,-.22,.012),(-.003,.050,-.05,.0125),(.006,.048,.10,.012),(.015,.040,.26,.0115),(.022,.028,.45,.010))):
        s0=B+wv*o+fn*(-.003+.005*(k%2))+ax_*.012; d_=N(ax_+wv*sd+fn*.34); C2=spline([s0,s0+d_*L*.5+fn*.005+wv*sd*.004,s0+d_*L-fn*.002+wv*sd*.008],9)
        W=wd*1.25*np.array([.8,1,1.06,1.04,.96,.84,.66,.42,.04]); out.append(clump(C2,fn,W,W*.42+.0004,'white',np.linspace(0,1,9),n=4))
    return out,C,w,wv,fn
E_,EC,EW,Ewv,Efn=ear()
for q in E_: both('Hair',q,rigid('leftEar'),rigid('rightEar'))
q=EC[9]-Ewv*EW[9]*.96; a=np.linspace(0,2*np.pi,21); add('Accessories',tube(np.stack([q[0]+.0020+.0080*np.cos(a),q[1]+0*a,q[2]-.002+.0080*np.sin(a)],1),.0017,'gold',8,w=rigid('leftEar')))

# ================= scalp cap =================
zz=np.linspace(1.405,1.6365,40); an=np.linspace(0,2*np.pi,96,endpoint=False)
R=np.array([head_pt(an,z_,.0105) for z_ in zz]); V,F,_=loft(R,cap1=True); T=np.array([t for f in F for t in [(f[0],f[i],f[i+1]) for i in range(1,len(f)-1)]])
ang=np.abs(np.arctan2(V[:,0],-(V[:,1]-.02))); hl=np.interp(ang,[0,.9,1.25,1.55,1.75,3.2],[1.560,1.555,1.530,1.47,1.415,1.39])
a_,b_=clip(V,T,V[:,2]-hl)
if ((np.cross(a_[b_[:,1]]-a_[b_[:,0]],a_[b_[:,2]]-a_[b_[:,0]]))*(a_[b_].mean(1)-[0,.03,1.5])).sum()<0:b_=b_[:,::-1]
Q=a_[b_].reshape(-1,3); add('Hair',Piece(a_,b_,'hair',np.stack([np.arctan2(Q[:,0],-Q[:,1]+.02)/1.2,vz(Q[:,2])],1),head))

# ================= fringe =================
ZH=1.497
def bang(adeg,tip,w,d=.0125,curl=0.,mat='hair',ztop=1.6385,k=26,th=.40,dy=0,prof=None,a0=.72,lift=.004,tipv=.36):
    t=1-(1-np.linspace(0,1,k))**1.15; zz=ztop-(ztop-tip)*t**1.55
    aa=np.radians(adeg)*(a0+(1-a0)*np.minimum(1,t*1.6))+curl*np.maximum(0,t-.55)**2
    P=head_pt(aa,np.maximum(zz,ZH),d+lift*np.sin(np.pi*t)); P[:,2]=zz; P[:,1]+=dy*np.maximum(0,t-.5)
    vv=vz(zz)*(1-sstep(.6,1,t))+tipv*sstep(.6,1,t)
    H(P,w,radial,th,mat,vv,head,prof=np.interp(t,[0,.25,.5],[.34,.8,1])*(1-.985*np.clip((t-.68)/.32,0,1)**1.55) if prof is None else prof)
#   azimuth tip   half-width curl        main layer: big centre chunk between the eyes, sides sweep outward
for a,tp,w,cu in((3,1.4660,.0215,.20),(-23,1.4945,.0205,-.80),(27,1.4950,.0205,.80),(-45,1.4940,.0210,-.70),(48,1.4940,.0210,.70),
    (-65,1.472,.0200,-.5),(67,1.472,.0200,.5),(-82,1.436,.0185,-.3),(83,1.436,.0185,.3)): bang(a,tp,w,curl=cu,dy=.006 if abs(a)<10 else 0)
az=np.radians(np.linspace(-84,84,43)); R=[]      # base sheet so the forehead only shows between the tips
for k in np.linspace(0,1,7): zz=1.570-(1.570-(1.5085+.009*np.abs(np.sin(az*5.3+.4))**1.5+.004*np.sin(az*13)-.022*np.abs(az/1.47)**3))*k; R.append(np.stack([*head_pt(az,np.maximum(zz,ZH),.0082).T[:2],zz],1))
V,F,_=loft(R,closed=False); F=F if np.cross(V[F[20][1]]-V[F[20][0]],V[F[20][2]]-V[F[20][0]])[1]<0 else [f[::-1] for f in F]
add('Hair',Piece(V,F,'hair',np.concatenate([np.c_[np.arctan2(V[list(f),0],-V[list(f),1]+.02)/1.2,vz(V[list(f),2])*.0+.40+.6*(V[list(f),2]-1.50)] for f in F]),head))
for a,tp,w,cu in((-12,1.503,.0190,-.5),(15,1.502,.0190,.5),(-34,1.503,.0190,-.6),(37,1.503,.0190,.6),(-56,1.494,.0185,-.5),(58,1.494,.0185,.5),(-74,1.470,.016,-.3),(75,1.470,.016,.3)): bang(a,tp,w,.0098,cu,lift=.003)
for a,tp,w,cu in((-8,1.486,.0050,-.9),(12,1.490,.0045,.7),(-31,1.492,.0040,-.3),(40,1.494,.0040,.2)): bang(a,tp,w,.0150,cu,th=.7)           # stray strands
for a,tp,zt,cu in((-13,1.494,1.600,-.55),(15,1.492,1.612,.6),(-52,1.478,1.585,-.5),(55,1.476,1.590,.5),(-72,1.452,1.575,-.3)): bang(a,tp,.0034,.0160,cu,'pink',zt,th=.6,tipv=.2)
# face-framing side locks
for sg in(1,-1):
    for a,tp,w,cu,m,d in((89,1.388,.0190,-.80,'hair',.0165),(80,1.415,.0135,-.70,'hair',.0140),(99,1.368,.0170,-.50,'hair',.0152),(85,1.392,.0034,-.9,'pink',.0208),(109,1.345,.0150,-.3,'hair',.0140)):
        bang(sg*a,tp,w,d,sg*cu*1.3,m,1.637 if m=='hair' else 1.560,26,.36 if m=='hair' else .6,dy=-.03,tipv=.42)

# ================= long back hair =================
ZB=np.array([1.42,1.30,1.17,1.04])
def w_long(sideidx):
    def w(P):
        z=P[:,2]; k=np.interp(z,ZB[::-1],[3,2,1,0]); W={'head':sstep(1.38,1.46,z)}; r=1-W['head']
        for b in range(4):W[f'Hair{sideidx}_{b}']=r*np.clip(1-np.abs(k-b),0,1)
        return W
    return w
def onhead(a,z0,z1,d,k,hold=1.50):
    z=z0+(z1-z0)*np.linspace(0,1,k); a=np.broadcast_to(a,z.shape); P=head_pt(a,np.maximum(z,hold),d); P[:,2]=z; return P
def longlock(adeg,xe,ze,ye,w,d,curl,mat='hair',thick=.30,wave=.0,ztop=1.6375):
    s=onhead(np.radians(adeg),ztop,1.50,d,9); s=s[[0,1,2,4,6,8]]; e=s[-1]
    xm=lambda f:e[0]+(xe-e[0])*f; yb=.128+d*1.2-.030*sstep(.10,.2,abs(xe)); zl=lambda f:1.425+(ze-1.425)*f
    P=np.r_[s,[[xm(.08),max(e[1]+.004,yb-.012),1.425],[xm(.42)-wave,yb+.018,zl(.30)],[xm(.84)+wave,yb+.030,zl(.62)],[xm(1.02)-curl*.3,ye,zl(.85)],[xm(1.0)+curl*.4,ye+.006,zl(.95)],[xm(1.0)+curl*1.6,ye+.018,ze]]]
    side=int(np.clip(round((xe+.24)/.48*4),0,4)); t=np.linspace(0,1,30)
    H(spline(P,30),w,lambda C:N(np.c_[C[:,0]*.9,np.maximum(C[:,1],.03),0*C[:,0]]+np.c_[0*C[:,:2],sstep(1.56,1.64,C[:,2])*.2]),thick,mat,None,w_long(side),
      prof=np.interp(t,[0,.2,.45,.7],[.35,.75,.95,1.05])*(1-.985*np.clip((t-.66)/.34,0,1)**2.0))
for i,a in enumerate(np.linspace(112,248,11)):   # under layer
    f=(180-a)/68; longlock(a,f*.200,1.000+.085*abs(f)**1.6,.158-.03*abs(f),.040,.012,.014*np.sign(f+.01))
for i,a in enumerate(np.linspace(106,254,12)):   # outer layer
    f=(180-a)/74; longlock(a,f*.238+rng.uniform(-.008,.008),.985+.120*abs(f)**1.5+rng.uniform(-.012,.02),.178-.035*abs(f),.039,.0175,.026*np.sign(f)*(1 if i%2 else -.7),wave=.008*(-1)**i)
for sg in(1,-1):  # flicks that leave the silhouette
    longlock(180-sg*82,sg*.264,1.115,.115,.023,.016,sg*.024); longlock(180-sg*84,sg*.242,1.06,.125,.026,.0165,-sg*.026); longlock(180-sg*80,sg*.238,1.190,.105,.019,.018,sg*.014)
for a,xe,ze in((116,.225,1.085),(135,.15,1.05),(152,.085,1.06),(170,.03,1.03),(208,-.085,1.06),(225,-.15,1.05),(244,-.225,1.085)): longlock(a,xe,ze,.192-.10*abs(xe),.0040,.0215,.012*np.sign(xe),'pink',.6,ztop=1.585)

# ================= two-side-up tails =================
TIE=np.array([.0985,.034,1.572])
def w_pt(sd):
    def w(P):
        d=np.linalg.norm(np.abs(P)-TIE,axis=1); k=np.clip(d/.075-.35,0,2.0); W={'head':np.clip(1-d/.03,0,1)}; r=1-W['head']
        for b in range(3): W[f'{sd}Twin{b}']=r*np.clip(1-np.abs(k-b),0,1)
        return W
    return w
CORE=spline([TIE+[-.006,0,0],(.127,.031,1.593),(.161,.033,1.556),(.178,.039,1.492),(.179,.045,1.428),(.170,.050,1.370)],30); _,CS,CO=frames(CORE,(0,-1,0))
for sg,sd in((1,'left'),(-1,'right')):
    M=np.array([sg,1,1])
    def strand(ph,L,r0,w,mat='hair',th=.5,sway=.007,flare=1.,k=24):
        t=np.linspace(0,1,k)*L; c,s,o=along(CORE,t),along(CS,t),along(CO,t); d=np.cos(ph)*s+np.sin(ph)*o
        P=c+d*(r0*np.minimum(1,t/.2)**.7*(1+flare*t**2))[:,None]+s*(sway*np.sin(t*6+ph*2)*t)[:,None]+d*(.012*np.clip((t/L-.75)/.25,0,1)**2)[:,None]
        H(P*M,w,d*M,th,mat,np.interp(t,[0,1],[.80,.40]),w_pt(sd),prof=taper(k,.5,.3,.5,1.9))
    strand(0,.97,0,.024,th=.95)
    for i in range(11): strand(2*np.pi*i/11+rng.uniform(-.2,.2),rng.uniform(.80,1.0) if i%2 else rng.uniform(.66,.84),.0175,rng.uniform(.021,.026),flare=rng.uniform(.6,1.3))
    for ph,L in((np.pi*.5,.9),(np.pi*.82,.84),(np.pi*.2,.8),(np.pi*1.5,.86)): strand(ph,L*.86,.0208,.0030,'pink',.6,flare=.9)
    # cord, bow, tassels
    Mx=lambda p:np.array(p)*[sg,1,1]; a=np.linspace(0,2*np.pi,17); acc=[]
    ax_=N(Mx((.6,0,.5))); u1=N(np.cross(ax_,(0,1,0))); u2=np.cross(ax_,u1)
    acc.append(tube(Mx(TIE+[.004,0,.004])+.0165*(np.outer(np.cos(a),u1)+np.outer(np.sin(a),u2)),.0032,'pink',8,w=head,up=ax_))
    for yy in(-1,1):   # visible from front and back
        kn=Mx((.104,.034+yy*.019,1.560)); acc.append(ellipsoid(kn,(.0048,)*3,'pink',10,6,head))
        for k in(1,-1):
            th=np.linspace(0,1,15); lp=np.stack([k*.021*np.sin(np.pi*th)**.8,0*th+yy*.004*np.sin(np.pi*th),-.004-.012*np.sin(np.pi*th)+.010*np.sin(2*np.pi*th)],1); acc.append(tube(kn+lp,.0017,'pink',6,w=head))
        xo=.1045; C=np.array([kn,Mx((xo+.001,kn[1]+yy*.004,1.530)),Mx((xo,kn[1]+yy*.004,1.502))]); acc.append(tube(spline(C,6),.0013,'pink',5,w=head))
        zt=np.array([1.504,1.501,1.497,1.493,1.482,1.468,1.452]); acc.append(tube(np.c_[0*zt+sg*xo,0*zt+kn[1]+yy*.004,zt],np.array([.002,.0046,.0040,.0050,.0060,.0068,.0074]),'pink',10,w=head))
        acc.append(tube(np.c_[[sg*xo]*2,[kn[1]+yy*.004]*2,[1.4985,1.4955]],.0052,'gold',10,w=head))
    add('Accessories',*acc)
# lotus hair ornament (her left), with its gem and cord
def lotus_side(c,up,front,s,w):
    """lotus seen from the side, as on the sheet: a fan of pointed petals in two layers"""
    up=N(np.asarray(up,float)); front=N(front-(front@up)*up); side=np.cross(up,front); out=[]; tt=np.linspace(0,1,10)
    for th,L,lay in((0,1.,0),(38,.93,0),(-38,.93,0),(76,.78,0),(-76,.78,0),(19,.74,1),(-19,.74,1),(57,.62,1),(-57,.62,1),(0,.5,2)):
        r=np.radians(th); d=np.cos(r)*up+np.sin(r)*side
        C=c+s*L*np.outer(tt,d)+np.outer(s*(.10*lay+.16*np.sin(np.pi*tt)*(1+.5*lay)),front)-np.outer(s*.05*tt**2*abs(np.sin(r)),up)
        wd=s*.25*(1.1-.12*lay)*np.sin(np.pi*tt**.65)**.7; wd[0]=s*.09; wd[-1]=s*.008
        out.append(clump(C,front,wd,wd*.30+s*.012,'lotus',tt*0+.5,w=w,back=.15,n=4))
    out.append(ellipsoid(c-up*s*.02,(s*.26,s*.16,s*.10),'lotus',10,6,w,R=np.stack([side,front,up],1)))
    out.append(gem(c+up*s*.36+front*s*.52,front,up,s*.10,s*.19,'cyan',w)); return out
LC=head_pt(np.radians(57),1.570,.019); LA=N(np.array([.50,-.50,1.]))
add('Accessories',*lotus_side(LC,(.34,0,1.),(LC-HC)*[1,1,.25],.047,head))
th=np.linspace(0,1,15); lp=np.stack([.012*np.sin(2*np.pi*th)*np.sin(np.pi*th),-.004*np.sin(np.pi*th),-.030*np.sin(np.pi*th)],1)
add('Accessories',tube(LC+[.004,-.008,-.004]+lp,.0015,'pink',6,w=head),tube(spline(LC+np.array([[.004,-.008,-.004],[.008,-.014,-.03],[.006,-.012,-.058]]),8),.0015,'pink',6,w=head))

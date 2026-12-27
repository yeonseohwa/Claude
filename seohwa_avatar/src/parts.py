"""Builds every piece of the avatar as Piece lists grouped by object."""
import numpy as np
from core import *; from figure import *
rng=np.random.default_rng(7)
G={k:[] for k in('Body','Face','Hair','Outfit','Skirt','Shoes','Tail','Accessories')}
def add(o,*p): G[o]+=p
def both(o,p,wl,wr): p.w=wl; add(o,p,p.mirror(wr))
head=rigid('head')
NF={}
def shell(V,F,s,off,mat,w=w_body):
    n=vnormals(V,F); a,b=clip(V+n*off,F,s); return Piece(a,b,mat,w=w,nfun=NF.get(id(V)))
def band(V,F,s,wd,off,mat,w=w_body):
    n=vnormals(V,F); a,b=clip(V+n*off,F,s); 
    return a,b
def project(sdf,xz,off=0,y0=-.30):
    """front-most surface point for each (x,z)"""
    xz=np.asarray(xz,float); ys=np.arange(y0,.1,.002); P=np.stack([np.repeat(xz[:,0],len(ys)),np.tile(ys,len(xz)),np.repeat(xz[:,1],len(ys))],1)
    s=(sdf(P)<0).reshape(len(xz),-1); i=s.argmax(1); hi=ys[i]; lo=hi-.002
    for _ in range(12):
        m=(lo+hi)/2; q=sdf(np.stack([xz[:,0],m,xz[:,1]],1))<0; hi=np.where(q,m,hi); lo=np.where(q,lo,m)
    P=np.stack([xz[:,0],hi,xz[:,1]],1); return P+N(grad(sdf,P))*off

# ================= body, crop top, stockings =================
BV,BF=mc(body,(-.29,-.17,.06),(.29,.13,1.46),.0060); NF[id(BV)]=gn(body)
def body_uv(V,F):
    """planar projection: front view in the left half of the texture, back view in the right half"""
    F=np.asarray(F); P=V[F]; back=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0])[:,1]>0
    return np.stack([(P[...,0]/.6+.5)*.5+np.where(back,.5,0)[:,None],(P[...,2]-.60)/.90],-1).reshape(-1,2)
def radial_pt(sdf,a,z,off=0,yc=0.):
    a=np.asarray(a,float); z=np.broadcast_to(z,a.shape); lo=np.full(a.shape,.02); hi=np.full(a.shape,.15)
    for _ in range(22):
        m=(lo+hi)/2; q=sdf(np.stack([m*np.sin(a),yc-m*np.cos(a),z],1))<0; lo=np.where(q,m,lo); hi=np.where(q,hi,m)
    P=np.stack([hi*np.sin(a),yc-hi*np.cos(a),z],1); return P+N(grad(sdf,P))*off
def neckline(P):
    x,y,z=np.abs(P[:,0]),P[:,1],P[:,2]
    fr=np.where(x<.058,1.236+.046*(x/.058)**1.15,1.282-.62*(x-.058)); return np.where(y<.0,fr,1.225+0*x)
TV,TF=mc(top_sdf,(-.16,-.18,1.10),(.16,.12,1.33),.0055); NF[id(TV)]=gn(top_sdf)
ftop=lambda P:np.minimum((neckline(P)-P[:,2])*.8,P[:,2]-1.157)
# body skin, minus what clothing always hides
d,t=armparam(BV); isarm=(d-ARMR(t))<np.minimum(torso(BV),bust(BV))-.002
z=BV[:,2]
s=np.minimum(z-.698,np.maximum(.86-z,z-1.040))
hid=np.where(isarm,1,np.minimum(neckline(BV)-z,z-1.157)-.010); s=np.minimum(s,np.where(isarm,1,-hid))
s=np.where(isarm,np.where(t>.72,-1.,np.maximum(s,.01)),s)
a,b=clip(BV,BF,s); add('Body',Piece(a,b,'skin',w=w_body,nfun=gn(body),uvfun=body_uv))
for sg in(1,-1):   # thin hip strings rising from under the skirt
    a_=np.linspace(.22,np.pi,44); C=radial_pt(body,sg*a_,1.052+.046*sstep(.15,1.2,a_),.0012); add('Outfit',tube(C,.0016,'black',6,up=N(grad(body,C)),w=w_body))
add('Outfit',shell(BV,BF,np.where(isarm,-1,np.minimum(1.046-z,z-.845)),.0022,'black'))
f=ftop(TV); add('Outfit',shell(TV,TF,f,0,'black'))
pk=np.minimum(f,.0065-(TV[:,2]-1.157)); add('Outfit',shell(TV,TF,pk,.0020,'pink'))
x_=np.linspace(-.098,.098,45); C=project(top_sdf,np.c_[x_,neckline(np.c_[x_,0*x_-1,0*x_])-.0006],.0004); add('Outfit',tube(C,.0021,'pink',w=w_body,up=(0,-1,.01)))
add('Outfit',shell(BV,BF,.706-z,.0014,'stocking'),shell(BV,BF,np.minimum(.708-z,z-.686),.0030,'black'))
# logo on her left chest
u=np.linspace(0,1,11); U=np.stack(np.meshgrid(u,u),-1).reshape(-1,2)
P=project(top_sdf,np.c_[.075+(U[:,0]-.5)*.044,1.246+(U[:,1]-.5)*.044],.0030)
F=[(j*11+i,j*11+i+1,j*11+i+12,j*11+i+11) for j in range(10) for i in range(10)]
add('Outfit',Piece(P,F,'logo',np.concatenate([U[list(f)] for f in F]),w_body))
for sx in(1,-1):   # halter straps
    x=np.linspace(.056,.027,10)*sx; zz=np.linspace(1.276,1.378,10)
    C=project(body,np.c_[x,zz],.0022); add('Outfit',tube(C,.0038,'black',flat=.55,up=N(grad(body,C)),w=w_body))
def ring(z0,h,off,mat,w):
    a=np.arange(28)*2*np.pi/28; R=[]
    for zz,o in((z0-h,off*.2),(z0-h,off),(z0+h,off),(z0+h,off*.2)):
        yc=.036-(zz-1.31)*.11; r=.0302+o; R.append(np.stack([r*np.sin(a),yc-r*np.cos(a),zz+.10*(-(r*np.cos(a)))*-0.35],1))
    V,F,uv=loft(R); return orient(Piece(V,F,mat,uv,w))
add('Accessories',ring(1.381,.0055,.0048,'black',rigid('neck')))

# ================= hands =================
D=N(np.array([.30,-.04,-1.])); TH=np.array([-.45,-.9,0.]); TH=N(TH-(TH@D)*D); PN=np.cross(D,TH)
if PN[0]>0: PN=-PN              # palm side: toward the body
PB=WR-D*.004
FING={}
for n,o,L,sp,cu in(('Index',.0205,.060,.13,.10),('Middle',.0068,.066,.03,.12),('Ring',-.0068,.062,-.07,.16),('Little',-.0195,.050,-.19,.2)):
    b=PB+D*(.062-abs(o-.004)*.25)+TH*o; dr=N(D+TH*sp); p=[b]
    for i,fr in enumerate((.42,.32,.26)):
        dd=N(dr+PN*cu*(i+.6)); p.append(p[-1]+dd*L*fr)
    FING[n]=np.array(p)
b=PB+D*.016+TH*.018; dr=N(D*.80+TH*.62+PN*.12); FING['Thumb']=np.array([b,b+dr*.024,b+dr*.024+N(dr+D*.25)*.020,b+dr*.024+N(dr+D*.25)*.020+N(dr+D*.45)*.015])
def fingerinfo(P):
    best=np.full(len(P),9.);who=np.zeros(len(P),int);par=np.zeros(len(P))
    for i,(n,p) in enumerate(FING.items()):
        for k in range(3):
            dv=p[k+1]-p[k]; tt=np.clip((P-p[k])@dv/(dv@dv),0,1); q=np.linalg.norm(P-p[k]-tt[:,None]*dv,axis=1); m=q<best
            best=np.where(m,q,best);who=np.where(m,i,who);par=np.where(m,k+tt,par)
    return best,who,par
def palm(P,o=0):
    q=P-(PB+D*.034); u,v,w=q@D,q@TH,q@PN
    hw=.0215+.0055*sstep(-.03,.025,u); f=((np.abs(u/.036)**3+np.abs(v/(hw+o))**3+np.abs(w/(.0105+o))**2.4)**(1/2.6)-1)*.0105
    return smin(f,seg(P,PB-D*.05,PB+D*.012,.0165+o,.0165+o),.016)
def hand(P,o=0):
    f=palm(P,o)
    for i,(n,p) in enumerate(FING.items()):
        r=[.0082,.0074,.0066,.0050] if n=='Thumb' else [.0074,.0067,.0060,.0046]
        g=np.min([seg(P,p[k],p[k+1],r[k]+o,r[k+1]+o) for k in range(3)],0); f=smin(f,g,.006)
    return f
lo=PB+np.array([-.05,-.09,-.145]);hi=PB+np.array([.085,.055,.05])
HV,HF=mc(hand,lo,hi,.0026)
def w_hand(side):
    def w(P):
        Q=P.copy();Q[:,0]=np.abs(Q[:,0]); _,who,par=fingerinfo(Q); fg=sstep(-.004,.006,(Q-PB)@D-.058); th=who==4
        fg=np.where(th,sstep(.0,.5,par),fg); W={side+'Hand':1-fg}
        for i,n in enumerate(FING):
            m=(who==i)*fg; k1=sstep(.85,1.15,par);k2=sstep(1.85,2.15,par)
            nm=('Metacarpal','Proximal','Distal') if n=='Thumb' else('Proximal','Intermediate','Distal')
            W[side+n+nm[0]]=m*(1-k1);W[side+n+nm[1]]=m*k1*(1-k2);W[side+n+nm[2]]=m*k2
        return W
    return w
_,who,par=fingerinfo(HV); beyond=(HV-PB)@D>.055
cutv=np.where((who==4),par-.95,np.where(beyond,par-.62,-1))
a,b=clip(HV,HF,cutv+.12); both('Body',Piece(a,b,'skin',nfun=gn(hand)),w_hand('left'),w_hand('right'))
for n,p in FING.items():   # nails
    fd=N(p[3]-p[2]); dz=-PN if n!='Thumb' else N(-PN*.55+TH*.75); dz=N(dz-(dz@fd)*fd); lat=np.cross(dz,fd); rr=.0056 if n=='Thumb' else .0050
    both('Body',ellipsoid(p[2]+(p[3]-p[2])*.60+dz*rr*.80,(rr*1.05,rr*.78,.0012),'nail',10,6,R=np.stack([fd,lat,dz],1)),w_hand('left'),w_hand('right'))
a,b=clip(HV+vnormals(HV,HF)*.0011,HF,-cutv); both('Outfit',Piece(a,b,'black',nfun=gn(hand)),w_hand('left'),w_hand('right'))

# ================= cropped hoodie =================
JT=tab([(1.345,.080,-.030,.068),(1.32,.102,-.050,.080),(1.285,.115,-.074,.088),(1.25,.126,-.098,.090),(1.21,.129,-.108,.090),(1.16,.129,-.106,.088),(1.10,.127,-.100,.084),(1.0,.127,-.100,.084)])
def jtorso(P):
    x,y,z=P.T; hw,yf,yb=ev(JT,z); f=sect(z,x,y,hw,yf,yb,2.6); return np.maximum(f,np.maximum(z-1.35,1.0-z))
SLR=Pchip([0,.12,.30,.45,.58,.72,.84,.915,.95,1.0],[.047,.049,.050,.054,.062,.069,.066,.044,.031,.029])
AXD=N(WR-EL)
def sleeve(P):
    Q=P.copy();Q[:,0]=np.abs(Q[:,0]); d,t=armparam(Q)
    dn=np.array([.010,-.004,0]); d2,t2=armparam(Q-dn*sstep(.45,.75,t)[:,None]*sstep(.95,.85,t)[:,None])
    ang=np.arctan2(Q[:,1]-.02,Q[:,0]-np.interp(t2,[0,.5,1],[SH[0],EL[0],WR[0]]))
    fold=.0030*np.sin(t2*46+2.2*ang)*sstep(.3,.5,t2)*sstep(.93,.85,t2)+.0020*np.sin(ang*10+t2*9)*sstep(.72,.88,t2)*sstep(.96,.915,t2)
    f=d2-SLR(t2)-fold; return np.maximum(f,(Q-(WR+AXD*.006))@AXD)
def jacket(P):
    t=armparam(P)[1]; k=.03*sstep(.42,.25,t)+.004
    return smin(jtorso(P),sleeve(P),k)
def w_jacket(P):
    """torso cloth follows the torso, sleeve cloth follows the arm (decided by which shape owns the point)"""
    base=w_body(P,arms=False,legs=False); ax=np.abs(P[:,0]); t=armparam(P)[1]
    near=sstep(.022,-.022,sleeve(P)-jtorso(P))*sstep(.075,.12,ax); near=np.where(P[:,2]<1.05,1.,near)
    W={k:v*(1-near) for k,v in base.items()}; U=sstep(.58,.42,t); H=sstep(.95,1.0,t); L=(1-U)*(1-H)
    for sd,mk in(('left',P[:,0]>0),('right',P[:,0]<=0)):
        for b,v in(('UpperArm',U),('LowerArm',L),('Hand',H*(1-U))): W[sd+b]=v*near*mk
        sh=sstep(.045,.10,ax)*sstep(1.27,1.32,P[:,2])*(1-near)*.6*mk
        for k in base: W[k]=W[k]*(1-sh)
        W[sd+'Shoulder']=sh*(1-near)/np.maximum(1-near,1e-6)*(1-near)
    return W
JV,JF=mc(jacket,(-.35,-.15,.85),(.35,.12,1.37),.0060); NF[id(JV)]=gn(jacket)
a=np.arange(28)*2*np.pi/28; e1=N(np.cross(AXD,(0,1,0))); e2=np.cross(AXD,e1); R=[]      # ribbed cuffs
for s_ in np.linspace(-.036,.012,30):
    k=(s_+.036)/.048; r=(.0268+.0011*np.cos(k*2*np.pi*8))*(1-.5*np.clip((abs(k-.5)-.42)/.08,0,1)**2)
    R.append(WR+AXD*s_+r*(np.outer(np.cos(a),e1)+np.outer(np.sin(a),e2)))
v_,f_,uv=loft(R,cap0=True,cap1=True); both('Outfit',orient(Piece(v_,f_,'navydark',uv)),rigid('leftLowerArm'),rigid('rightLowerArm'))
x,y,z=JV.T; ax=np.abs(x); ts=sleeve(JV)<jtorso(JV)
arch=Pchip([1.0,1.10,1.13,1.2165,1.255,1.275,1.288,1.297,1.30],[.100,.104,.110,.110,.098,.078,.052,.022,0])
farch=np.where((y<.0)&(z<1.30),ax-arch(np.clip(z,1.0,1.30)),1.)
armx=np.interp(z,[WR[2],EL[2],SH[2]],[WR[0],EL[0],SH[0]])
tt=np.clip((z-1.150)/(1.338-1.150),0,1); hwid=.0475*np.sin(np.pi*tt**1.25)**.75
fh=np.where((z>1.150)&(z<1.338),np.maximum(np.abs(y-.018)-hwid,armx-.026-ax),np.where(z>=1.338,(z-1.338)+np.abs(y-.018)*.2,(1.150-z)+np.abs(y-.018)))
fbot=np.where(ts|(ax>.140),1.,z-1.092-(-.030*sstep(.0,.06,y)))
phj=np.abs(np.arctan2(x,-(y-.018))); frj=np.clip(1-phj/(np.pi/2),0,1)
fneck=np.where(z>1.28,np.maximum((1.344-.048*frj**.8)-z,np.hypot(x/.100,(y-.024)/.075)*.07-.07),1.)
fend=(WR-AXD*.027-np.c_[ax,y,z])@AXD
fj=np.min([farch,fh,fbot,fneck,fend],0)
add('Outfit',shell(JV,JF,fj,0,'navy',w_jacket))
for sx in(1,-1):   # piping along the front opening
    zz=np.r_[np.linspace(1.095,1.20,10),np.linspace(1.212,1.2965,16)]; C=project(jacket,np.c_[sx*(arch(zz)+.0012),zz],.0006); add('Outfit',tube(C,.0024,'pink',w=w_jacket,up=(0,-1,.01)))
add('Outfit',shell(JV,JF,np.minimum(fj,.0085-fbot),.0020,'pink',w_jacket))
# sleeve stripe along the outer arm, starting at the bottom of the shoulder cut-out
Q=np.c_[ax,y,z]; tj=armparam(JV)[1]
cy=np.interp(tj,[0,.5,1],[.018,.028,.004])
stripe=np.where((ax>armx)&ts,.0105-np.abs(y-cy)+0*y,-1.); stripe=np.minimum(stripe,np.minimum(1.150-z+.010,(.915-tj)*.4))
add('Outfit',shell(JV,JF,np.minimum(fj,stripe),.0020,'pink',w_jacket))
# hood, worn down
ph=np.arange(56)*2*np.pi/56; c,si=np.cos(ph),np.sin(ph); fr=np.clip(1-np.abs(((ph+np.pi)%(2*np.pi))-np.pi)/(np.pi/2),0,1); bk=((1-c)/2)**2.2
fw=np.array([0,.008,.016,.020,.022,.020,.012])
def Hc(rx,ry,yc,zz,_i=[0]):
    k=fw[[2,0,1,3,4,5,6][_i[0]]]; _i[0]+=1; return np.stack([rx*si,yc-ry*c-k*fr**1.2,zz],1)
rim=Hc(.094+0*c,.064+.012*bk,.018+.006*bk,1.369-.054*fr**.8+.012*bk)
ctrl=[Hc(.066+0*c,.040+.01*bk,.020,rim[:,2]-.030+.004*fr),Hc(.083+0*c,.054+.01*bk,.018,rim[:,2]-.010),rim,
 Hc(.106+0*c,.076+.028*bk,.018+.010*bk,rim[:,2]-.008),Hc(.114+0*c,.080+.036*bk,.018+.016*bk,rim[:,2]-.026-.030*bk),
 Hc(.114-.012*bk,.079+.036*bk,.016+.018*bk,rim[:,2]-.040-.095*bk+.014*fr),Hc(.106-.03*bk,.074+.010*bk,.018+.010*bk,rim[:,2]-.050-.135*bk+.020*fr)]
ctrl=np.array(ctrl); from scipy.interpolate import CubicSpline
HR=CubicSpline(np.arange(7),ctrl)(np.linspace(0,6,19))
def w_hood(P): return w_body(P,arms=False,legs=False)
V,F,uv=loft(HR[:7]); add('Outfit',Piece(V,[f[::-1] for f in F],'pink',uv[::-1]*0,w_hood))
V,F,uv=loft(HR[6:]); add('Outfit',Piece(V,[f[::-1] for f in F],'navy',uv*0,w_hood))
RC=np.concatenate([rim,rim[:1]]); add('Outfit',tube(RC,.0022,'pink',w=w_hood,up=(0,.01,1)))
for sx in(1,-1):   # drawstrings
    zz=np.linspace(1.258,1.108,12); C=project(jacket,np.c_[sx*np.interp(zz,[1.1,1.2,1.25,1.29],[.121,.119,.110,.090]),zz],.0045)
    C[-3:]=C[-4]+(C[-3:]-C[-4])*[1,0,1]; add('Accessories',tube(C,.0017,'pink',5,w=w_hood)); add('Accessories',*flower(C[-1]+[0,.002,-.004],(0,-1,-.25),.0105,w_hood,'pink',((6,1,.95),(4,.7,.45))))
add('Accessories',*flower((0,-.0125,1.3610),(0,-.35,1),.0125,rigid('neck'),'pink',((5,.9,.85),(3,1.,.35))),tube(np.array([[0,-.0085,1.3745],[0,-.0115,1.3625]]),.0011,'silver',5,w=rigid('neck')))

# ================= skirt, belts =================
ST=tab([(1.062,.0885,-.0865,.063),(1.03,.106,-.098,.082),(.98,.130,-.114,.110),(.92,.149,-.130,.134),(.834,.171,-.150,.160)])
def skpt(a,z,o=0):
    a=np.asarray(a,float); hw,yf,yb=ev(ST,np.asarray(z,float)); c=(yf+yb)/2; d=(yb-yf)/2
    return np.stack(np.broadcast_arrays((hw+o)*np.sin(a),c-(d+o)*np.cos(a),z),-1)
NP=21; fr_=np.array([0,.45,.93]); of=np.array([1,.45,-.35]); aa=((np.arange(NP)[:,None]+fr_)/NP*2*np.pi).ravel(); oo=np.tile(of,NP)
zs=np.linspace(1.062,.834,9); R=np.array([skpt(aa,zz,oo*(.0014+.0115*k**.9)) for zz,k in zip(zs,np.linspace(0,1,9))])
V,F,_=loft(R); uv=[];ue=[0,.45,.93,1]
for i in range(8):
    for j in range(NP*3):
        u0,u1=ue[j%3],ue[j%3+1]; uv+=[(u0,1-i/8),(u1,1-i/8),(u1,1-(i+1)/8),(u0,1-(i+1)/8)]
def w_skirt(P):
    a=np.arctan2(P[:,0],-(P[:,1]-.005))%(2*np.pi); k=a/(2*np.pi)*8; i=np.floor(k).astype(int); f=k-i
    m=sstep(1.03,.93,P[:,2]); W={'hips':1-m}
    for b in range(8): W[f'Skirt{b}']=m*(np.where(i%8==b,1-f,0)+np.where((i+1)%8==b,f,0))
    return W
sk=orient(Piece(V,F,'skirt',np.array(uv),w_skirt)); 
c0=sk.V[list(sk.F[0])]; 
if np.dot(np.cross(c0[1]-c0[0],c0[2]-c0[0]),c0.mean(0)*[1,1,0])<0: sk=Piece(sk.V,[f[::-1] for f in sk.F],'skirt',np.concatenate([sk.uv[i:i+4][::-1] for i in range(0,len(sk.uv),4)]),w_skirt)
add('Skirt',sk)
def belt(zf,h,o,th,mat,n=72):
    a=np.arange(n)*2*np.pi/n; z0=zf(a); R=[skpt(a,z0+dz,oo) for dz,oo in((-h,o),(-h,o+th),(h,o+th),(h,o),(-h,o))]
    V,F,uv=loft(R); return orient(Piece(V,F,mat,uv,w_skirt))
Z1=lambda a:1.043+0*a
def Z2(a):
    z=np.full_like(a,1.0,float)
    for _ in range(20): z=1.020-.30*skpt(a,z)[...,0]
    return z
add('Skirt',belt(lambda a:1.046+0*a,.0165,.0004,.0016,'navy'),belt(Z1,.0085,.002,.0025,'black'),belt(Z2,.0105,.0095,.003,'black'))
for a_ in(.62,-.62,1.75,-1.75,np.pi):   # belt loops
    p=skpt(np.array([a_-.01,a_,a_+.01]),1.043,.0058); tg=N(p[2]-p[0]); n_=N(np.cross(tg,(0,0,1.))); n_=n_ if n_@(p[1]*[1,1,0]-[0,.005,0])>0 else -n_
    add('Skirt',box(p[1],np.array([tg,[0,0,1.],n_]),(.0042,.0135,.0014),'navy',.2,w_skirt))
def onbelt(x,zf,o):
    a=np.linspace(-1.3,1.3,800); p=skpt(a,zf(a),o); i=np.abs(p[:,0]-x).argmin(); q=p[i]; tg=N(p[min(i+5,799)]-p[max(i-5,0)]); n=N(np.cross(tg,(0,0,1.))); up=np.cross(n,tg)
    if n[1]>0:n=-n
    if up[2]<0:up=-up
    return q,np.array([tg,up,n]),a[i]
def frame_buckle(q,A,w,h,t,mat,wf):
    r=np.array([(-w,-h),(w,-h),(w,h),(-w,h),(-w,-h)]); out=[]
    for i in range(4):
        P=np.array([r[i],r[i+1]]); out.append(tube(q+P@A[:2],t,mat,6,up=A[2],w=wf))
    return out
q,A,_=onbelt(0,Z1,.0065); add('Accessories',*frame_buckle(q,A,.0155,.0115,.0024,'silver',w_skirt),tube(np.array([q-A[0]*.013,q+A[0]*.014]),.0016,'silver',w=w_skirt,up=A[2]))
q,A,_=onbelt(.083,Z2,.0155); add('Accessories',box(q,A,(.030,.0185,.004),'plate',w=w_skirt))
q,A,_=onbelt(-.035,Z2,.0145); add('Accessories',box(q,A,(.011,.0135,.004),'silver',.2,w_skirt)); 
for s1 in(1,-1): add('Accessories',box(q+A[0]*.014,np.array([A[0],A[1],A[2]]),(.005,.009,.003),'silver',.2,w_skirt)) if s1==1 else None
# hanging strap, char's left
_,_,sa=onbelt(.098,lambda a:.95+0*a,0); zz=np.linspace(1.040,.846,12); C=skpt(sa*np.linspace(1.0,.96,12),zz,.017); C[0]=skpt(sa,1.04,.006); C[1]=skpt(sa,zz[1],.012)
C=np.concatenate([C,[C[-1]+[.001,-.004,-.018],C[-1]+[.002,-.006,-.034]]]); O_=N(np.c_[C[:,0]*1.0,-np.ones(len(C))*.12,C[:,0]*0+.03]); T,S,O=frames(C,O_)
def flatstrip(C,S,O,w,t,mat,uv01,wf):
    R=[np.array([c-s*w-o*t,c+s*w-o*t,c+s*w+o*t,c-s*w+o*t]) for c,s,o in zip(C,S,O)]
    V,F,uv=loft(R,cap0=True,cap1=True); v=np.linspace(uv01[0],uv01[1],len(C)); u=[]
    for f in F:
        for i in f:
            r,j=divmod(i,4); u.append((v[r],{0:1,1:0,2:0,3:1}[j]))
    return orient(Piece(V,F,mat,np.array(u),wf))
add('Accessories',flatstrip(C,S,O,.0115,.0013,'strap',(0,1),w_skirt))
add('Accessories',box((C[-2]+C[-3])/2+O[-3]*.002,np.array([S[-2],-T[-2],O[-2]]),(.0095,.013,.0022),'cyan',.15,w_skirt))
q=C[-1]-[0,0,.006]; add('Accessories',*frame_buckle(q,np.array([S[-1],-T[-1],O[-1]]),.0125,.0065,.0026,'black',w_skirt))
# garter, char's right
zz=np.linspace(.885,.700,10); C=project(body,np.c_[-.0765+0*zz,zz],.0030)
nn=N(grad(body,C)); T,S,O=frames(C,nn); add('Accessories',flatstrip(C,S,O,.0042,.0011,'black',(0,0),w_body))
q=project(body,[[-.0765,.692]],.006)[0]; V=np.array([q+[0,0,.017],q+[.007,0,0],q+[0,0,-.017],q+[-.007,0,0],q+[0,-.006,0],q+[0,.004,0]])
add('Accessories',orient(Piece(V,[(0,4,1),(1,4,2),(2,4,3),(3,4,0),(0,1,5),(1,2,5),(2,3,5),(3,0,5)],'cyan',w=w_body)))

# ================= sneakers =================
SHT=tab([(.040,.049,-.147,.069),(.050,.048,-.146,.069),(.066,.0465,-.136,.068),(.082,.0440,-.112,.066),(.098,.0415,-.084,.064),(.120,.0390,-.054,.064),(.145,.0385,-.039,.067),(.176,.0400,-.036,.071)])
def shoe(P):
    x,y,z=P.T; hw,yf,yb=ev(SHT,z); hy=hw*(1+.05*sstep(-.02,-.09,y)-.10*sstep(.0,.05,y)*sstep(.12,.05,z))
    return np.maximum(sect(z,x,y,hy,yf,yb,2.3),np.maximum(z-.174,.036-z))
CX=.0705; toe=lambda V:np.c_[(V[:,0]+ -.05*(V[:,1]))+CX,V[:,1:]]
w_ft=lambda sd:(lambda P:{sd+'Foot':sstep(-.095,-.055,P[:,1])*sstep(.17,.13,P[:,2])*1.,sd+'Toes':(1-sstep(-.095,-.055,P[:,1])),sd+'LowerLeg':sstep(.13,.17,P[:,2])*sstep(-.095,-.055,P[:,1])})
WL,WR_=w_ft('left'),w_ft('right')
V,F=mc(shoe,(-.06,-.16,.02),(.06,.09,.19),.0052); y=V[:,1];z=V[:,2]; capf=-.098-y-.25*(z-.05)-6*V[:,0]**2*1.0
def shoeP(s,off,mat):
    a,b=clip(V+vnormals(V,F)*off,F,s); return Piece(toe(a),b,mat,nfun=lambda P:gn(shoe)(np.c_[P[:,0]-CX+.05*P[:,1],P[:,1:]]))
both('Shoes',shoeP(np.minimum(-capf+.003,.172-z),0,'navy'),WL,WR_); both('Shoes',shoeP(capf,.0010,'white'),WL,WR_)
both('Shoes',shoeP(np.minimum(z-.166,.1755-z),.0014,'navydark'),WL,WR_)
both('Shoes',shoeP(np.minimum(.0022-np.abs(V[:,0]),np.minimum(y-.03,.166-z)),.0012,'sub'),WL,WR_)
a=np.arange(40)*2*np.pi/40; R=[]
for zz,o in((0,-.005),(.003,0),(.043,.001),(.047,-.002),(.047,-.010)):
    hw=(.0535+o)*(1+.05*sstep(-.02,-.09,-.11*np.cos(a))-.12*sstep(.0,.08,-.11*np.cos(a))); c=np.cos(a)
    R.append(toe(np.stack([hw*np.sign(np.sin(a))*np.abs(np.sin(a))**.85,-.0375-(.1160+o)*np.sign(c)*np.abs(c)**.9,zz+.0*c],1)))
v_,f_,uv=loft(R,cap0=True,cap1=True); both('Shoes',orient(Piece(v_,f_,'white',uv)),WL,WR_)
for zz in(.030,.018): both('Shoes',tube(R[1]+[0,0,zz-.003]+(R[1]-R[1].mean(0))*[.012,.012,0],.0013,'navy',5,up=(0,0,1),closed=True),WL,WR_)   # sole stripes
lz=np.linspace(.092,.160,6)
def tongue(x,z,o=.003): return project(shoe,np.c_[x,z],o)
for i in range(6):
    for sg in(1,-1):
        if i<5: x=np.linspace(-.016,.016,6)*sg; zz=np.linspace(lz[i],lz[i+1],6)
        elif sg==1: x=np.linspace(-.016,.016,6); zz=0*x+lz[5]
        else: continue
        both('Shoes',tube(toe(tongue(x,zz,.0028)),.0021,'cyan',5),WL,WR_)
        if sg==1 or i<5: both('Shoes',ellipsoid(toe(tongue(x[:1]*1.12,zz[:1],.0014))[0],(.0034,)*3,'silver',8,5),WL,WR_)
q=tongue([0.],[.160],.006)[0]
for sg in(1,-1):
    th=np.linspace(0,2*np.pi,12); L=.020*np.sin(th/2)**1.2; pts=np.stack([sg*(L*np.cos((th-np.pi)*.16)),-.004*np.sin(th/2),.004+L*np.sin((th-np.pi)*.16)*1.6-.004*np.sin(th/2)],1)
    both('Shoes',tube(toe(q+pts),.0018,'cyan',5),WL,WR_)
    P=np.array([[0,0,0],[sg*.008,-.006,-.012],[sg*.013,-.010,-.030]]); both('Shoes',tube(toe(q+spline(P,6)),.0018,'cyan',5),WL,WR_)

# ================= tail =================
TC=np.array([(0,.075,.985),(.012,.150,.955),(.055,.225,.850),(.115,.262,.690),(.160,.255,.530),(.185,.238,.400),(.215,.250,.285)])
Tq=np.linspace(0,1,40); TP=spline(TC,40); Tr=Pchip([0,.1,.25,.45,.65,.8,.92,1],[.020,.036,.060,.078,.078,.060,.030,.002])(Tq)
tv=lambda t:0+Pchip([0,.38,.62,.80,1],[.62,.50,.30,.14,.0])(np.clip(t,0,1))
def w_tail(P):
    d=((P[:,None]-TP[None])**2).sum(-1); t=Tq[d.argmin(1)]; k=np.clip(t*5-.5,0,4); i=np.floor(k).astype(int); f=k-i; W={'hips':np.where(t<.04,.6,0.)}
    for b in range(5): W[f'Tail{b}']=(np.where(i==b,1-f,0)+np.where(i+1==b,f,0))*(1-W['hips'])
    return W
T,S,O=frames(TP,(0,1,.2)); a=np.arange(24)*2*np.pi/24
R=TP[:,None]+(Tr[:,None]*.93)[...,None]*(np.cos(a)[None,:,None]*S[:,None]+.9*np.sin(a)[None,:,None]*O[:,None])
V,F,uv=loft(R,cap0=True,cap1=True,uvv=tv(Tq)); uv[:,0]*=2; add('Tail',orient(Piece(V,F,'tail',uv,w_tail)))
tt=np.linspace(0,1,16)      # layered fur tufts that hug the core, so only their tips read
for row,(t0,ln,n,wd) in enumerate(((.0,.30,7,.036),(.10,.34,8,.044),(.22,.36,9,.050),(.34,.36,9,.052),(.46,.36,9,.052),(.57,.36,8,.048),(.67,.35,7,.042),(.76,.32,6,.036),(.84,.26,4,.030))):
    for i in range(n):
        an=2*np.pi*(i+.5*(row%2)+rng.uniform(-.12,.12))/n; L=ln*rng.uniform(.9,1.12); g=t0+L*tt; gc=np.clip(g,0,1)
        c=along(TP,gc)+np.outer(np.clip(g-1,0,1)*.75,T[-1]); dr=np.cos(an)*along(S,gc)+.9*np.sin(an)*along(O,gc)
        rad=np.interp(g,Tq,Tr,right=0)*(.86+.22*np.sin(np.pi*tt)**.8)+.010*tt**2.5*rng.uniform(.3,1.4)
        C=c+dr*rad[:,None]+np.outer(tt**2*.010,[0,0,-1]); W=wd*taper(16,.5,.28,.5,1.7); r_=rng.random()
        add('Tail',clump(C,dr,W,W*.36+.0008,'tail',tv(g-.02*rng.random()),(r_,r_+.3),w_tail,back=.25,n=4))

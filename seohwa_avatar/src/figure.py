"""Body / head shape definitions measured from the turnaround sheet (metres, -Y = front, +X = her left)."""
import numpy as np
from core import *

def tab(rows):
    r=np.array(sorted(rows),float); return [Pchip(r[:,0],r[:,i],extrapolate=False) for i in range(1,r.shape[1])],r[0,0],r[-1,0]
def ev(t,z):
    f,a,b=t; z=np.clip(z,a,b); return [g(z) for g in f]

#            z     halfW  yfront yback
TORSO=tab([(1.365,.030,.004,.058),(1.345,.062,-.006,.060),(1.325,.098,-.022,.064),(1.30,.110,-.042,.070),(1.27,.110,-.060,.074),
 (1.22,.104,-.074,.074),(1.16,.092,-.077,.064),(1.10,.080,-.076,.054),(1.07,.081,-.077,.054),(1.02,.100,-.082,.072),
 (.97,.118,-.082,.094),(.92,.126,-.080,.102),(.885,.120,-.074,.096)])
#          z    cx    hw    yf    yb
LEG=tab([(.93,.062,.060,-.074,.088),(.88,.067,.068,-.082,.092),(.80,.0745,.0715,-.086,.076),(.706,.073,.0605,-.074,.060),(.62,.069,.053,-.063,.052),
 (.54,.068,.047,-.056,.050),(.466,.073,.052,-.044,.070),(.35,.075,.041,-.033,.062),(.22,.074,.030,-.020,.050),(.167,.0735,.0285,-.017,.047),(.07,.073,.028,-.02,.045)])
SH=np.array([.113,.022,1.312]); EL=np.array([.186,.028,1.100]); WR=np.array([.246,.004,.888])

def sect(z,x,y,hw,yf,yb,n=2.25):
    c=(yf+yb)/2; d=(yb-yf)/2
    q=(np.abs(x/hw)**n+np.abs((y-c)/d)**n)**(1/n)
    return (q-1)*np.minimum(hw,d)
def torso(P,o=0):
    x,y,z=P.T; hw,yf,yb=ev(TORSO,z)
    f=sect(z,x,y,hw+o,yf-o,yb+o)
    return np.maximum(f,np.maximum(z-1.365-o,.885-o-z))
def leg(P,o=0):
    x,y,z=P.T; cx,hw,yf,yb=ev(LEG,z)
    sq=.0026*np.exp(-((z-.724)/.015)**2)-.0014*np.exp(-((z-.698)/.008)**2)      # thigh squish over the stocking band
    f=sect(z,np.abs(x)-cx,y,hw+o+sq,yf-o-sq,yb+o+sq,2.05)
    return np.maximum(f,np.maximum(z-.93-o,.07-o-z))
def bust(P,o=0):
    x,y,z=P.T; x=np.abs(x)
    q=np.sqrt(((x-.054)/(.056+o))**2+((y+.080)/(.064+o))**2+((z-1.222)/(.057+o))**2)
    return (q-1)*(.056+o)
def armparam(P):
    """distance to arm axis & arc parameter 0..1 (elbow = .5)"""
    Q=P.copy(); Q[:,0]=np.abs(Q[:,0]); best=None
    for a,b,t0 in((SH,EL,0),(EL,WR,.5)):
        d=b-a; t=((Q-a)@d)/(d@d); tc=np.clip(t,0,1)
        dist=np.linalg.norm(Q-a-tc[:,None]*d,axis=1); par=t0+tc*.5
        if best is None: best=(dist,par)
        else:
            m=dist<best[0]; best=(np.where(m,dist,best[0]),np.where(m,par,best[1]))
    return best
ARMR=Pchip([0,.12,.3,.5,.62,.85,1],[.036,.0355,.031,.0265,.0265,.0205,.0175])
def arm(P,o=0):
    d,t=armparam(P); return d-ARMR(t)-o
def seg(P,a,b,ra,rb=None):
    rb=ra if rb is None else rb; a=np.asarray(a);d=np.asarray(b)-a
    t=np.clip((P-a)@d/(d@d),0,1); return np.linalg.norm(P-a-t[:,None]*d,axis=1)-(ra+(rb-ra)*t)
def neck(P,o=0): return seg(P,(0,.036,1.31),(0,.020,1.455),.031+o,.028+o)
def body(P):
    f=smin(torso(P),bust(P),.022)
    f=smin(f,leg(P),.03); f=smin(f,arm(P),.028); return smin(f,neck(P),.035)
def top_sdf(P,o=.0035):
    return smin(torso(P,o),bust(P,o),.045)

# ---- head ---------------------------------------------------------------
#          z     yf     yb    hw    yc
HEAD=tab([(1.394,-.062,-.050,.006,-.056),(1.398,-.0675,-.032,.0260,-.050),(1.408,-.0715,-.008,.0425,-.040),(1.424,-.0735,.030,.0575,-.022),
 (1.445,-.0745,.070,.0690,-.004),(1.470,-.0750,.098,.0775,.008),(1.50,-.0755,.116,.0815,.016),(1.53,-.0775,.125,.0840,.022),
 (1.56,-.0765,.125,.0825,.026),(1.585,-.068,.116,.0745,.028),(1.605,-.050,.096,.0580,.028),(1.617,-.026,.072,.036,.026),(1.623,.018,.030,.004,.024)])
HC=np.array([0,.022,1.515])
def nfz(z): return 2.2+.45*sstep(1.43,1.475,z)      # flatter face plane around the eyes
def features(x,z):
    """relief added along -Y on the face"""
    nose=.0100*np.exp(-(x/.0050)**2-((z-1.4555)/.0060)**2)+.0045*np.exp(-(x/.006)**2-((z-1.470)/.014)**2)
    eye=-.0030*np.exp(-((np.abs(x)-.042)/.022)**2-((z-1.480)/.014)**2)
    lips=.0016*np.exp(-(x/.012)**2-((z-1.4235)/.007)**2)
    cheek=.0018*np.exp(-((np.abs(x)-.045)/.018)**2-((z-1.445)/.016)**2)
    return nose+eye+lips+cheek
def head_pt(a,z,d=0,feat=False):
    """a=0 front, +90deg = her left, 180 back; d = offset outward"""
    a=np.asarray(a,float); z=np.asarray(z,float); s=1+d/.10
    zz=(z-HC[2])/s+HC[2]; yf,yb,hw,yc=ev(HEAD,zz)
    c,si=np.cos(a),np.sin(a); n=np.where(c>0,2/nfz(zz),2/2.25)
    x=hw*np.sign(si)*np.abs(si)**n
    y=np.where(c>0,yc-(yc-yf)*np.abs(c)**n,yc+(yb-yc)*np.abs(c)**n)
    if feat: y=y-np.where(c>0,features(x,zz),0)
    return np.stack(np.broadcast_arrays(x*s,(y-HC[1])*s+HC[1],z),-1)
def face_y(x,z):
    yf,yb,hw,yc=ev(HEAD,z); n=nfz(z)
    q=np.clip(1-np.abs(x/hw)**n,0,1)**(1/n)
    return yc-(yc-yf)*q-features(x,z)
def on_face(xz,off):
    x,z=np.asarray(xz,float).T; e=1e-3; y=face_y(x,z)
    n=N(np.stack([(face_y(x+e,z)-face_y(x-e,z))/(2*e),-np.ones_like(x),(face_y(x,z+e)-face_y(x,z-e))/(2*e)],1))
    # smooth bias so the decals never tilt too far on the temple
    return np.stack([x,y,z],1)+n*np.asarray(off).reshape(-1,1)

# ---- weights ------------------------------------------------------------
def chain(z,levels,blend):
    """levels: [(bone, lower z)], top to bottom"""
    out={};rem=np.ones_like(z)
    for b,zl in levels[:-1]:
        k=sstep(zl-blend,zl+blend,z); out[b]=rem*k; rem=rem*(1-k)
    out[levels[-1][0]]=rem; return out
TCH=[('head',1.405),('neck',1.345),('upperChest',1.245),('chest',1.15),('spine',1.06),('hips',0)]
def w_body(P,arms=True,legs=True):
    x,y,z=P.T; W=chain(z,TCH,.03)
    def over(new,m):
        for k in W: W[k]=W[k]*(1-m)
        for k,v in new.items(): W[k]=W.get(k,0)+v*m
    if legs:
        m=sstep(.945,.84,z)
        L=chain(z,[('UpperLeg',.54),('LowerLeg',.115),('Foot',0)],.035)
        s=sstep(-.02,.02,x)
        over({'left'+k:v*s for k,v in L.items()}|{'right'+k:v*(1-s) for k,v in L.items()},m)
    if arms:
        d,t=armparam(P); ax=np.abs(x)
        da=d-ARMR(t); dt=np.minimum(torso(P),bust(P))
        near=sstep(.018,-.018,da-dt)*sstep(.070,.118,ax)
        near=np.where(z<.86,np.where(ax>.19,1,0),near)
        U=sstep(.56,.44,t); Lw=(1-U)*sstep(1.0,.93,t)
        H=1-U-Lw
        for sd,mk in(('left',x>0),('right',x<=0)):
            over({sd+'UpperArm':U,sd+'LowerArm':Lw,sd+'Hand':H},near*mk)
        sh=sstep(.045,.10,ax)*sstep(1.27,1.32,z)*(1-near)*.6*(z<1.40)
        for sd,mk in(('left',x>0),('right',x<=0)): over({sd+'Shoulder':np.ones_like(x)},sh*mk)
    return W
def rigid(b): return lambda P:{b:np.ones(len(P))}

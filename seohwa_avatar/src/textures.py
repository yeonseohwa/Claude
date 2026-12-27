"""Paints every texture (PIL). Colours sampled from the sheet's palette."""
import numpy as np, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','textures'); os.makedirs(OUT,exist_ok=True)
SKIN=(255,229,217); NAVY=(52,55,92); PINK=(247,112,186); FONT='/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf'
def save(i,n): i.save(f'{OUT}/{n}.png')
def ramp(v,st):
    st=sorted(st); x=[a for a,_ in st]; c=np.array([b for _,b in st],float)
    return np.stack([np.interp(v,x,c[:,k]) for k in range(3)],-1)
def hair():
    W,H=512,1024; v=1-(np.arange(H)+.5)/H; rng=np.random.default_rng(3)
    col=ramp(v,[(0,(240,104,180)),(.13,(221,92,168)),(.24,(160,72,142)),(.34,(96,62,118)),(.46,(64,64,104)),(1,(62,64,104))])
    im=np.repeat(col[:,None],W,1); x=np.arange(W)/W
    s=np.zeros(W)
    for _ in range(26):
        c,w,a=rng.random(),rng.uniform(.002,.008),rng.uniform(-.20,.12); s+=a*np.exp(-(((x-c+.5)%1-.5)/w)**2)
    im*=1+s[None,:,None]
    jag=.012*np.interp(x*16%1,[0,.5,1],[0,1,0])+.008*np.sin(x*2*np.pi*5)
    d=np.abs(v[:,None]-.872-jag[None]); hi=np.clip((.013-d)/.004,0,1)*(np.sin(x*2*np.pi*7)>-.55)
    im=im*(1-hi[...,None]*.5)+np.array([134,138,186])*hi[...,None]*.5
    save(Image.fromarray(im.clip(0,255).astype('uint8')),'hair')
def face():
    W=1024; i=Image.new('RGB',(W,W),SKIN); d=ImageDraw.Draw(i)
    px=lambda x,z:((x/.2+.5)*W,(1-(z-1.38)/.26)*W)
    for s in(-1,1):
        cx,cy=px(s*.047,1.459); d.ellipse((cx-75,cy-34,cx+75,cy+34),fill=(255,190,188))
    i=i.filter(ImageFilter.GaussianBlur(26)); d=ImageDraw.Draw(i)
    cx,cy=px(0,1.4585); d.ellipse((cx-6,cy-3,cx+6,cy+3),fill=(240,170,160))
    cx,cy=px(-.0560,1.4625); d.polygon([(cx,cy-13),(cx+8,cy),(cx,cy+13),(cx-8,cy)],fill=(196,30,62))
    save(i,'face')
def iris():
    n=512; y,x=np.mgrid[0:n,0:n]/(n-1)*2-1; r=np.hypot(x,y)
    c=ramp((y+1)/2,[(0,(18,44,84)),(.32,(24,104,150)),(.6,(56,190,222)),(1,(150,240,250))])
    c[r>.86]=(20,42,80); a=np.arctan2(y,x)
    ray=(np.sin(a*24)>.55)&(r>.45)&(r<.82)&(y>-.1); c[ray]=c[ray]*.75+60
    pu=np.hypot(x/.34,(y+.02)/.40)<1; c[pu]=(12,24,56)
    pr=(np.hypot(x/.34,(y+.02)/.40)<1.12)&~pu; c[pr]=c[pr]*.6
    lo=np.hypot((x)/.42,(y-.62)/.16)<1; c[lo]=c[lo]*.4+np.array([200,250,255])*.6
    c[y<-.52]=c[y<-.52]*.55
    for px,py,rr in((-.34,-.34,.21),(.36,.40,.11)): c[np.hypot(x-px,y-py)<rr]=(255,255,255)
    im=Image.fromarray(np.dstack([c.clip(0,255),np.where(r<.985,255,0)]).astype('uint8'),'RGBA'); save(im,'iris')
def skirt():
    W,H=128,512; a=np.zeros((H,W,3))+NAVY; v=1-(np.arange(H)+.5)/H; u=(np.arange(W)+.5)/W
    a[(v>.07)&(v<.125)]=PINK; a[:,u>.90]*=.62; a[:,(u<.04)]*=1.18; a[v<.012]*=.7
    save(Image.fromarray(a.clip(0,255).astype('uint8')),'skirt')
def lotus(d,cx,cy,s,fill,line,lw=3):
    def petal(ang,L,w):
        t=np.linspace(0,1,24); r=w*np.sin(np.pi*t**.8)
        p=np.r_[np.c_[-r,-L*t],np.c_[r,-L*t][::-1]]; c,q=np.cos(ang),np.sin(ang)
        p=p@np.array([[c,q],[-q,c]]); pts=[(cx+x*s,cy+y*s) for x,y in p]; d.polygon(pts,fill=fill); d.line(pts+pts[:1],fill=line,width=lw,joint='curve')
    for a,L,w in((1.35,.95,.15),(-1.35,.95,.15),(.95,1.0,.19),(-.95,1.0,.19),(.5,1.02,.21),(-.5,1.02,.21),(0,1.05,.24)): petal(a,L,w)
def decals():
    i=Image.new('RGBA',(512,512),PINK+(0,)); d=ImageDraw.Draw(i); lotus(d,256,330,235,PINK+(255,),(120,40,96,255),6)
    d.text((256,425),'Seowha',font=ImageFont.truetype(FONT,130),fill=PINK+(255,),anchor='mm'); save(i,'logo')
    i=Image.new('RGB',(512,320),(205,209,222)); d=ImageDraw.Draw(i); d.rounded_rectangle((16,16,495,303),30,outline=(150,154,176),width=7)
    lotus(d,256,240,170,(222,225,235),(120,124,150),6); save(i,'plate')
    i=Image.new('RGB',(1024,128),(34,34,44)); d=ImageDraw.Draw(i)
    for y in(8,119): d.line((0,y,1024,y),fill=(60,60,76),width=4)
    d.text((560,60),'Seowha',font=ImageFont.truetype(FONT,120),fill=(112,114,140),anchor='mm'); save(i,'strap')
def stocking():
    H=256; v=1-(np.arange(H)+.5)/H; a=np.repeat(ramp(v,[(0,(44,45,66)),(1,(50,51,74))])[:,None],8,1); save(Image.fromarray(a.astype('uint8')),'stocking')
if __name__=='__main__':
    hair();face();iris();skirt();decals();stocking()

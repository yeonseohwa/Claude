"""Paints every texture (PIL + numpy). Colours sampled from the sheet's palette."""
import numpy as np, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','textures'); os.makedirs(OUT,exist_ok=True)
SKIN=(255,229,217); SHADE=(244,180,176); NAVY=(52,55,92); PINK=(247,112,186); FONT='/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf'
def save(i,n): i.save(f'{OUT}/{n}.png')
def ramp(v,st):
    st=sorted(st); x=[a for a,_ in st]; c=np.array([b for _,b in st],float)
    return np.stack([np.interp(v,x,c[:,k]) for k in range(3)],-1)
def over(base,col,alpha):
    """composite colour over base with a float alpha map"""
    a=np.asarray(alpha,float)[...,None]; return base*(1-a)+np.array(col,float)*a
def blur(a,r): return np.asarray(Image.fromarray((np.clip(a,0,1)*255).astype('uint8')).filter(ImageFilter.GaussianBlur(r)),float)/255
def mask(size,draw):
    i=Image.new('L',size,0); draw(ImageDraw.Draw(i)); return np.asarray(i,float)/255
def hair():
    W,H=1024,2048; v=1-(np.arange(H)+.5)/H; rng=np.random.default_rng(3); x=np.arange(W)/W
    col=ramp(v,[(0,(246,112,188)),(.10,(234,100,178)),(.21,(176,78,154)),(.32,(108,64,126)),(.44,(62,60,102)),(.7,(56,58,98)),(1,(50,52,92))])
    im=np.repeat(col[:,None],W,1); s=np.zeros(W)
    for _ in range(90):   # strand streaks, tileable
        c,w,a=rng.random(),rng.uniform(.0012,.007),rng.uniform(-.16,.13); s+=a*np.exp(-(((x-c+.5)%1-.5)/w)**2)
    im*=1+np.clip(s,-.3,.3)[None,:,None]
    jag=.008*np.sin(x*2*np.pi*4)+.005*np.sin(x*2*np.pi*11+1)+.003*np.sin(x*2*np.pi*27)
    for vc,wd,al in((.872,.011,.50),(.848,.0035,.26)):
        d=np.abs(v[:,None]-vc-jag[None]); hi=np.clip((wd-d)/.006,0,1)*np.clip(.65+.5*np.sin(x*2*np.pi*7)+.35*np.sin(x*2*np.pi*31),0,1)[None]
        im=over(im,(150,154,206),hi*al)
    save(Image.fromarray(im.clip(0,255).astype('uint8')),'hair')
def face():
    W=2048; px=lambda x,z:((x/.2+.5)*W,(1-(z-1.38)/.26)*W); m=W/.2
    yy,xx=np.mgrid[0:W,0:W]; X=(xx/W-.5)*.2; Z=1.38+(1-yy/W)*.26
    im=np.zeros((W,W,3))+SKIN
    edge=1.5075+.003*np.sin(X*230)+.002*np.sin(X*520+1)-18*X**2*.35     # shadow cast by the fringe
    im=over(im,(244,198,200),blur(np.clip((Z-edge)/.004,0,1),7)*.62)
    for s in(-1,1):                                                      # blush
        d=np.hypot((X-s*.047)/.021,(Z-1.4525)/.0095); im=over(im,(255,160,170),np.exp(-d**2*1.2)*.50)
    def strokes(d):
        for s in(-1,1):
            for k in(-1,0,1):
                cx,cy=px(s*(.047+k*.0055),1.4525); d.line((cx-7,cy+15,cx+7,cy-15),fill=255,width=4)
    im=over(im,(240,120,138),blur(mask((W,W),strokes),1.2)*.42)
    d=np.hypot((X-.0015)/.0028,(Z-1.4515)/.0020); im=over(im,(226,150,140),np.exp(-d**2)*.42)      # nose
    d=np.hypot(X/.0018,(Z-1.4585)/.0026); im=over(im,(255,246,240),np.exp(-d**2)*.6)
    d=np.hypot(X/.016,(Z-1.4155)/.004); im=over(im,(238,170,166),np.exp(-d**2)*.18)                # under-lip shade
    im=over(im,SHADE,blur(np.clip((1.402-Z)/.01,0,1),8)*.5)
    i=Image.fromarray(im.clip(0,255).astype('uint8')); d=ImageDraw.Draw(i)
    cx,cy=px(-.0585,1.4500); a,b=.0038*m,.0058*m                                                    # red diamond mark
    d.polygon([(cx,cy-b),(cx+a,cy),(cx,cy+b),(cx-a,cy)],fill=(206,34,66)); d.polygon([(cx,cy-b),(cx+a,cy),(cx,cy)],fill=(232,70,96)); d.polygon([(cx,cy-b*.55),(cx+a*.3,cy-b*.1),(cx,cy-b*.1)],fill=(255,170,180))
    save(i.filter(ImageFilter.GaussianBlur(.6)),'face')
def iris():
    n=1024; y,x=np.mgrid[0:n,0:n]/(n-1)*2-1; r=np.hypot(x,y); a=np.arctan2(y,x)
    c=ramp((y+1)/2,[(0,(20,40,104)),(.30,(30,92,190)),(.55,(52,164,232)),(.8,(110,222,250)),(1,(170,244,255))])
    rays=(.5+.5*np.sin(a*36+np.sin(a*7)*2))*np.clip((r-.34)/.2,0,1)*np.clip((.86-r)/.1,0,1); c=c*(1-.16*rays[...,None])
    c=over(c,(150,236,255),np.clip(1-np.abs(r-.60)/.07,0,1)*np.clip(y+.2,0,1)*.55)      # glow ring, lower half
    c=over(c,(16,26,70),np.clip((r-.84)/.05,0,1))                                         # limbal ring
    pu=np.hypot(x/.30,(y+.02)/.37); c=over(c,(10,18,52),np.clip((1.0-pu)/.06,0,1)); c=over(c,(24,60,140),np.clip(1-np.abs(pu-1.08)/.1,0,1)*.45)
    c=over(c,(12,20,62),np.clip((-.30-y)/.5,0,1)*.85)                                     # shadow of the upper lid
    c=over(c,(200,250,255),np.clip((1-np.hypot(x/.40,(y-.66)/.13))/.3,0,1)*.7)          # bounce light
    for px,py,rx,ry in((-.36,-.36,.20,.24),(.38,.36,.085,.10),(.50,.52,.04,.05)): c=over(c,(255,255,255),np.clip((1-np.hypot((x-px)/rx,(y-py)/ry))/.12,0,1))
    al=np.clip((.99-r)/.02,0,1)*255
    save(Image.fromarray(np.dstack([c.clip(0,255),al]).astype('uint8'),'RGBA'),'iris')
def eyewhite():
    v=1-(np.arange(128)+.5)/128; c=ramp(v,[(0,(255,255,255)),(.52,(252,252,255)),(.74,(206,204,232)),(1,(168,164,206))]); save(Image.fromarray(np.repeat(c[:,None],16,1).astype('uint8')),'eyewhite')
def earin():
    v=1-(np.arange(256)+.5)/256; c=ramp(v,[(0,(226,96,160)),(.35,(244,124,186)),(1,(255,160,212))]); save(Image.fromarray(np.repeat(c[:,None],16,1).astype('uint8')),'earin')
def body():
    """front view in the left half, back view in the right half (planar projection)"""
    W=2048; yy,xx=np.mgrid[0:W,0:W]; back=xx>=W//2; X=((xx%(W//2))/(W/2)-.5)*.6; Z=.60+(1-yy/W)*.90; im=np.zeros((W,W,3))+SKIN; F=~back
    g=lambda cx,cz,rx,rz:np.exp(-(((X-cx)/rx)**2+((Z-cz)/rz)**2))
    sh=np.clip((Z-(1.372+9*X**2))/.006,0,1)*(np.abs(X)<.05)*F; im=over(im,SHADE,blur(sh,6)*.85)                  # under the chin
    for s in(-1,1):
        zc=1.3335+.14*np.abs(X); cl=np.exp(-((Z-zc)/.0022)**2)*np.clip((np.abs(X)-.008)/.01,0,1)*np.clip((.078-np.abs(X))/.02,0,1)*(X*s>0)*F
        im=over(im,(238,176,170),cl*.6); im=over(im,(255,244,238),np.exp(-((Z-zc-.005)/.003)**2)*np.clip((np.abs(X)-.015)/.01,0,1)*np.clip((.07-np.abs(X))/.02,0,1)*(X*s>0)*F*.5)
        im=over(im,SHADE,g(s*.030,1.232,.026,.030)*F*.38)                                                            # bust form
        im=over(im,(240,180,176),np.exp(-((np.abs(X)-.062-.25*(1.10-Z))/.0022)**2)*np.clip((1.105-Z)/.01,0,1)*np.clip((Z-1.062)/.01,0,1)*F*.4)   # hip lines
        im=over(im,(248,196,190),g(s*.012,.80,.022,.12)*F*.5)                                                        # inner thigh
        im=over(im,(240,178,172),np.exp(-((np.abs(X)-.046)/.0025)**2)*np.clip((1.31-Z)/.02,0,1)*np.clip((Z-1.19)/.03,0,1)*back*.35)  # shoulder blades
    im=over(im,(226,150,146),np.exp(-(X/.0016)**2)*np.clip((1.272-Z)/.012,0,1)*np.clip((Z-1.218)/.012,0,1)*F*.9)   # cleavage
    im=over(im,(240,180,174),np.exp(-(X/.0030)**2)*np.clip((1.16-Z)/.02,0,1)*np.clip((Z-1.078)/.02,0,1)*F*.38)     # belly centre line
    im=over(im,(216,138,134),np.clip((1-np.hypot(X/.0030,(Z-1.0605)/.0072))/.35,0,1)*F*.95)                          # navel
    im=over(im,(255,246,240),g(.0008,1.0705,.0028,.0022)*F*.8)
    im=over(im,(240,180,174),np.exp(-(X/.0030)**2)*np.clip((1.33-Z)/.03,0,1)*np.clip((Z-1.08)/.03,0,1)*back*.45)    # spine
    im[:40,:40]=SKIN; save(Image.fromarray(im.clip(0,255).astype('uint8')).filter(ImageFilter.GaussianBlur(1.2)),'body')
def skirt():
    W,H=256,1024; a=np.zeros((H,W,3))+NAVY; v=1-(np.arange(H)+.5)/H; u=(np.arange(W)+.5)/W
    a*=(1-.10*np.clip((v-.8)/.2,0,1))[:,None,None]; a[(v>.075)&(v<.130)]=PINK; a[(v>.130)&(v<.134)]=(200,84,150); a[:,u>.90]*=.60; a[:,(u>.86)&(u<=.90)]*=.82; a[:,(u<.035)]*=1.16; a[v<.010]*=.7
    save(Image.fromarray(a.clip(0,255).astype('uint8')),'skirt')
def lotus(d,cx,cy,s,fill,line,lw=3):
    def petal(ang,L,w):
        t=np.linspace(0,1,24); r=w*np.sin(np.pi*t**.8)
        p=np.r_[np.c_[-r,-L*t],np.c_[r,-L*t][::-1]]; c,q=np.cos(ang),np.sin(ang)
        p=p@np.array([[c,q],[-q,c]]); pts=[(cx+x*s,cy+y*s) for x,y in p]; d.polygon(pts,fill=fill); d.line(pts+pts[:1],fill=line,width=lw,joint='curve')
    for a,L,w in((1.35,.95,.15),(-1.35,.95,.15),(.95,1.0,.19),(-.95,1.0,.19),(.5,1.02,.21),(-.5,1.02,.21),(0,1.05,.24)): petal(a,L,w)
def decals():
    i=Image.new('RGBA',(1024,1024),PINK+(0,)); d=ImageDraw.Draw(i); lotus(d,512,660,470,PINK+(255,),(120,40,96,255),10)
    d.text((512,850),'Seowha',font=ImageFont.truetype(FONT,260),fill=PINK+(255,),anchor='mm'); save(i,'logo')
    i=Image.new('RGB',(1024,640),(205,209,222)); d=ImageDraw.Draw(i); d.rounded_rectangle((32,32,991,607),60,outline=(150,154,176),width=14)
    lotus(d,512,480,340,(224,227,237),(120,124,150),11); save(i,'plate')
    i=Image.new('RGB',(2048,256),(34,34,44)); d=ImageDraw.Draw(i)
    for y in(16,239): d.line((0,y,2048,y),fill=(64,64,82),width=7)
    d.text((1120,120),'Seowha',font=ImageFont.truetype(FONT,240),fill=(118,120,148),anchor='mm'); save(i,'strap')
def stocking():
    H=256; v=1-(np.arange(H)+.5)/H; a=np.repeat(ramp(v,[(0,(42,43,64)),(1,(50,51,76))])[:,None],8,1); save(Image.fromarray(a.astype('uint8')),'stocking')
if __name__=='__main__':
    hair();face();iris();eyewhite();earin();body();skirt();decals();stocking()

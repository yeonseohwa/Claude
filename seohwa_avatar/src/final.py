"""python final.py front|left|back|right|face|pose|expr|spinK-N ... : beauty renders -> ../renders"""
import sys; from build import *; from export import aim
os.makedirs(ROOT+'/renders',exist_ok=True); OUT=sys.argv[1]; rig,obs=build(); sun=world(); f=obs['Face'].data.shape_keys.key_blocks
def view(a,z,scale,res,name,pitch=0.,lookz=None,samples=24):
    r=np.radians(a); setup(*res,samples); camera((4*np.sin(r),-4*np.cos(r),z+pitch),(0,0,z if lookz is None else lookz),scale); sun.rotation_euler[2]=r-.45; shot(f'{OUT}/{name}.png')
for n in sys.argv[2:]:
    if n in('front','left','back','right'): view({'front':0,'left':90,'back':180,'right':270}[n],.86,1.78,(1000,1780),n)
    elif n=='face': view(10,1.515,.44,(1400,1400),n)
    elif n=='bust': view(-22,1.36,.80,(1400,1400),n,pitch=.25)
    elif n.startswith('spin'):
        k,N_=map(int,n[4:].split('-'))
        for i in range(k,N_,4): view(i*360/N_,.86,1.86,(540,960),f'spin{i:02d}',pitch=.5,samples=8)
    elif n.startswith('expr'):
        for k in(('neutral','blink','blinkL','happy','angry','sad'),('surprised','aa','ih','ou','ee','oh'))[int(n[4:])]:
            for b in f: b.value=0
            if k in f: f[k].value=1
            view(-8,1.485,.36,(480,480),'e_'+k,samples=8)
        for b in f: b.value=0
    elif n=='pose':
        aim(rig,'leftUpperArm',(.75,-.25,-.62)); aim(rig,'leftLowerArm',(.25,-.35,.9)); aim(rig,'leftHand',(.12,-.1,1)); aim(rig,'rightUpperArm',(-.45,.1,-.88)); aim(rig,'rightLowerArm',(-.25,-.45,-.8))
        aim(rig,'rightUpperLeg',(-.02,-.10,-1)); aim(rig,'rightLowerLeg',(0,.28,-1)); f['happy'].value=1
        for b,d in(('head',(.10,-.03,1)),('spine',(-.03,0,1))): aim(rig,b,d)
        view(-20,.87,1.86,(1100,1700),n,pitch=.3)

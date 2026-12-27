"""python final.py front|left|back|right|face : beauty renders -> ../renders"""
import sys; from build import *
os.makedirs(ROOT+'/renders',exist_ok=True); rig,obs=build(); sun=world()
for n in sys.argv[1:]:
    a={'front':0,'left':90,'back':180,'right':270,'face':12}[n]; r=np.radians(a); z=1.50 if n=='face' else .86
    setup(*((1200,1200) if n=='face' else (900,1600)),16); camera((4*np.sin(r)+0,-4*np.cos(r),z+.02),(0,0 if a%180==0 or n=='face' else .06,z),.46 if n=='face' else 1.78)
    sun.rotation_euler[2]=r-.45; shot(f'{ROOT}/renders/{n}.png')

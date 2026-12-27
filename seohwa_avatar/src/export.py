"""python export.py blend|vrm  -> ../yeonseohwa.blend / ../yeonseohwa.vrm"""
import sys,json,struct,os
if sys.argv[-1]=="vrm": os.environ["SEOHWA_LOD"]="1"
from build import *
from mathutils import Matrix,Vector,Quaternion
def aim(rig,bone,d):
    """rotate pose bone so it points along d (armature space)"""
    bpy.context.view_layer.update(); pb=rig.pose.bones[bone]; cur=(pb.tail-pb.head).normalized(); q=cur.rotation_difference(Vector(d)); M=pb.matrix.copy(); loc=M.to_translation()
    pb.matrix=Matrix.Translation(loc)@q.to_matrix().to_4x4()@Matrix.Translation(-loc)@M
def tpose(rig,obs):
    for sd,s in(('left',1),('right',-1)):
        for b in('UpperArm','LowerArm','Hand'): aim(rig,sd+b,(s,0,0))
    bpy.context.view_layer.update()
    for o in obs.values():
        bpy.context.view_layer.objects.active=o
        for m in list(o.modifiers):
            if m.name=='Outline': o.modifiers.remove(m)
        if o.data.shape_keys: continue
        bpy.ops.object.modifier_apply(modifier='Armature')
    bpy.context.view_layer.objects.active=rig; rig.select_set(True); bpy.ops.object.mode_set(mode='POSE'); bpy.ops.pose.armature_apply(selected=False); bpy.ops.object.mode_set(mode='OBJECT')
    for o in obs.values():
        if not any(m.type=='ARMATURE' for m in o.modifiers): m=o.modifiers.new('Armature','ARMATURE'); m.object=rig
def export_mats():
    for m in bpy.data.materials:
        if 'Export' not in m.node_tree.nodes: continue
        nt=m.node_tree; pr=nt.nodes['Export']; out=[n for n in nt.nodes if n.type=='OUTPUT_MATERIAL'][0]; keep={pr,out}|{n for n in nt.nodes if n.type=='TEX_IMAGE'}
        for n in list(nt.nodes):
            if n not in keep: nt.nodes.remove(n)
        nt.links.new(pr.outputs[0],out.inputs[0])
def glb_io(path,js=None,bin_=None):
    if js is None:
        d=open(path,'rb').read(); n=struct.unpack('<I',d[12:16])[0]; return json.loads(d[20:20+n]),d[28+n:]
    j=json.dumps(js,ensure_ascii=False,separators=(',',':')).encode(); j+=b' '*(-len(j)%4); bin_+=b'\0'*(-len(bin_)%4)
    open(path,'wb').write(struct.pack('<4sII',b'glTF',2,28+len(j)+len(bin_))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(bin_),b'BIN\0')+bin_)
def patch(path):
    g,b=glb_io(path); nd={n.get('name'):i for i,n in enumerate(g['nodes'])}; ch=lambda i:g['nodes'][i].get('children',[])
    hb=[x for x in bones() if not any(k in x for k in('Skirt','Tail','Twin','Hair','Ear'))]; human={k:{'node':nd[k]} for k in hb}
    face=nd['Face']; names=g['meshes'][g['nodes'][face]['mesh']]['extras']['targetNames']
    ex=lambda *k,**o:{'morphTargetBinds':[{'node':face,'index':names.index(q),'weight':w} for q,w in k],'isBinary':False,'overrideBlink':'none','overrideLookAt':'none','overrideMouth':'none',**o}
    preset={k:ex((k,1.)) for k in('aa','ih','ou','ee','oh','angry','sad','surprised','blink')}
    preset.update(happy=ex(('happy',1.),overrideBlink='block',overrideMouth='blend'),relaxed=ex(('blink',.35)),blinkLeft=ex(('blinkL',1.)),blinkRight=ex(('blinkR',1.)),neutral=ex())
    rm=lambda o:{'inputMaxValue':90.,'outputScale':o}
    vrm={'specVersion':'1.0','meta':{'name':'연서화 (Yeon Seohwa)','version':'1.0','authors':['연서화'],'licenseUrl':'https://vrm.dev/licenses/1.0/','avatarPermission':'onlyAuthor','commercialUsage':'personalNonProfit','creditNotation':'required','allowRedistribution':False,'modification':'prohibited','allowExcessivelyViolentUsage':False,'allowExcessivelySexualUsage':False,'allowPoliticalOrReligiousUsage':False,'allowAntisocialOrHateUsage':False},
     'humanoid':{'humanBones':human},'expressions':{'preset':preset},'lookAt':{'offsetFromHeadBone':[0,.075,.06],'type':'bone','rangeMapHorizontalInner':rm(7.),'rangeMapHorizontalOuter':rm(7.),'rangeMapVerticalDown':rm(5.),'rangeMapVerticalUp':rm(5.)},
     'firstPerson':{'meshAnnotations':[{'node':nd[k],'type':'thirdPersonOnly' if k in('Face','Hair') else 'both'} for k in G]}}
    col=[];cidx={}
    def C(name,bone,off,r,tail=None):
        s={'capsule':{'offset':off,'radius':r,'tail':tail}} if tail else {'sphere':{'offset':off,'radius':r}}; cidx[name]=len(col); col.append({'node':nd[bone],'shape':s})
    # colliders are written in bone space: +Y runs along the bone
    C('head','head',[0,.10,0],.088); C('neck','neck',[0,0,0],.045,[0,.06,0]); C('chest','upperChest',[0,.03,0],.088); C('spine','chest',[0,0,0],.085,[0,.09,0]); C('hips','hips',[0,.02,0],.098)
    for s in('left','right'): C(s+'Leg',s+'UpperLeg',[0,.03,0],.074,[0,.26,0]); C(s+'Arm',s+'UpperArm',[0,.02,0],.042,[0,.2,0])
    grp=[{'name':'upper','colliders':[cidx[k] for k in('neck','chest','spine','hips','leftArm','rightArm')]},{'name':'lower','colliders':[cidx[k] for k in('hips','leftLeg','rightLeg')]}]
    def chainj(root,**k):
        i=nd[root]; o=[]
        while True:
            o.append({'node':i,'gravityDir':[0,-1,0],**k}); c=ch(i)
            if not c: return o
            i=c[0]
    sp=[]
    for k in range(5): sp.append({'name':f'hair{k}','joints':chainj(f'Hair{k}_0',hitRadius=.018,stiffness=1.1,gravityPower=.12,dragForce=.45),'colliderGroups':[0]})
    for s in('left','right'): sp+= [{'name':s+'Twin','joints':chainj(s+'Twin0',hitRadius=.015,stiffness=1.2,gravityPower=.05,dragForce=.4)},{'name':s+'Ear','joints':chainj(s+'Ear',hitRadius=.01,stiffness=3.5,gravityPower=0.,dragForce=.4)}]
    sp.append({'name':'tail','joints':chainj('Tail0',hitRadius=.05,stiffness=1.5,gravityPower=0.,dragForce=.4),'colliderGroups':[1]})
    for k in range(8): sp.append({'name':f'skirt{k}','joints':chainj(f'Skirt{k}',hitRadius=.012,stiffness=1.8,gravityPower=.08,dragForce=.5),'colliderGroups':[1]})
    g.setdefault('extensions',{}).update({'VRMC_vrm':vrm,'VRMC_springBone':{'specVersion':'1.0','colliders':col,'colliderGroups':grp,'springs':sp}})
    lin=lambda c:[float(x) for x in srgb(c)[:3]]
    for m in g['materials']:
        n=m['name']; base,sh=MATS[n]; p=m['pbrMetallicRoughness']; p['metallicFactor']=0.; flat=n in FLAT; t=p.get('baseColorTexture'); bc=p.get('baseColorFactor',[1,1,1,1])[:3]
        mt={'specVersion':'1.0','transparentWithZWrite':False,'renderQueueOffsetNumber':0,'shadeColorFactor':[a*b_ for a,b_ in zip(bc,sh)],'shadingShiftFactor':(.6 if flat else -.05 if n not in('face','lid') else .15),'shadingToonyFactor':.92,'giEqualizationFactor':.9,'matcapFactor':[0,0,0],'parametricRimColorFactor':[0,0,0],'rimLightingMixFactor':1.,
            'outlineWidthMode':'none' if flat or n in('logo','lid') else 'worldCoordinates','outlineWidthFactor':0. if flat or n in('logo','lid') else .0009,'outlineColorFactor':lin((34,28,52)),'outlineLightingMixFactor':0.}
        if t: mt['shadeMultiplyTexture']={'index':t['index']}
        if n in ALPHA: m['alphaMode']='MASK'; m['alphaCutoff']=.5
        m.setdefault('extensions',{}).update({'VRMC_materials_mtoon':mt,'KHR_materials_unlit':{}})
    g['extensionsUsed']=sorted(set(g.get('extensionsUsed',[]))|{'VRMC_vrm','VRMC_springBone','VRMC_materials_mtoon','KHR_materials_unlit'}); g['asset']['generator']='seohwa_avatar / Blender '+bpy.app.version_string
    glb_io(path,g,b)
if __name__=='__main__':
    what=sys.argv[1]
    if what=='blend':
        rig,obs=build(); world(); setup(1200,1800,32); camera((0,-6,.95),(0,0,.86),lens=95)
        for im in bpy.data.images:
            if im.source=='FILE': im.pack()
        bpy.ops.wm.save_as_mainfile(filepath=ROOT+'/yeonseohwa.blend',compress=True)
    else:
        rig,obs=build(outline=False); tpose(rig,obs); export_mats(); p=ROOT+'/yeonseohwa.glb'
        bpy.ops.export_scene.gltf(filepath=p,export_format='GLB',export_yup=True,export_apply=False,export_skins=True,export_morph=True,export_morph_normal=False,export_animations=False,export_extras=True,export_all_influences=False,export_rest_position_armature=True)
        os.replace(p,ROOT+'/yeonseohwa.vrm'); patch(ROOT+'/yeonseohwa.vrm')

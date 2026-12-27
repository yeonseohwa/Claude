"""Assemble: python build.py -> ../yeonseohwa.blend ; other scripts import build()"""
import bpy,sys,os,numpy as np
import addon_utils
import parts,face,hair
from core import *; from figure import *
from parts import G,FING,PB,TP
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); TEX=ROOT+'/textures/'
def srgb(c): c=np.array(c)/255; return tuple(np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4))+(1.,)
#       base rgb / texture , shade multiplier (tint), outline
MATS={'skin':('body',(.97,.76,.76)),'nail':((255,196,206),(.94,.72,.78)),'face':('face',(.97,.78,.78)),'lid':('face',(.97,.78,.78)),'hair':('hair',(.66,.62,.80)),'tail':('hair',(.66,.60,.78)),'navy':((55,58,97),(.62,.62,.76)),'navydark':((44,46,80),(.62,.62,.76)),'sub':((92,98,145),(.7,.7,.8)),
 'black':((40,40,53),(.60,.60,.72)),'pink':((247,112,186),(.80,.62,.80)),'lotus':((255,142,208),(.90,.62,.82)),'earpink':((248,140,196),(.86,.68,.82)),'white':((246,246,252),(.80,.80,.93)),'cyan':((84,212,240),(.66,.76,.88)),
 'silver':((206,210,222),(.66,.68,.78)),'gold':((226,178,70),(.78,.62,.52)),'stocking':('stocking',(.64,.64,.78)),'skirt':('skirt',(.62,.62,.76)),'logo':('logo',(.8,.7,.85)),'plate':('plate',(.72,.74,.84)),'strap':('strap',(.65,.65,.75)),
 'eyewhite':('eyewhite',(1,1,1)),'iris':('iris',(1,1,1)),'lash':((40,28,50),(1,1,1)),'crease':((178,104,108),(1,1,1)),'teeth':((250,250,252),(1,1,1)),'earin':('earin',(.86,.68,.82)),'brow':((60,56,92),(1,1,1)),'lip':((168,74,86),(1,1,1)),'mouthin':((140,42,62),(1,1,1)),'tongue':((236,120,130),(1,1,1))}
FLAT={'teeth','eyewhite','iris','lash','crease','brow','lip','mouthin','tongue'}; ALPHA={'logo','iris'}
def material(n):
    """cel-shaded material: 2-tone ramp x contact shadow, shade tint, rim light. Also carries a Principled node (unused here) for export."""
    m=bpy.data.materials.new(n); m.use_nodes=True; nt=m.node_tree; N_=nt.nodes; L=nt.links; base,sh=MATS[n]; N_.clear()
    def mix(kind,fac,a,b):
        x=N_.new('ShaderNodeMixRGB'); x.blend_type=kind
        for i,v in enumerate((fac,a,b)):
            if isinstance(v,(int,float)): x.inputs[i].default_value=v
            elif isinstance(v,tuple): x.inputs[i].default_value=(*v[:3],1)
            else: L.new(v,x.inputs[i])
        return x.outputs[0]
    def ramp(src,lo,hi,c1=(1,1,1,1)):
        r=N_.new('ShaderNodeValToRGB'); r.color_ramp.elements[0].position=lo; r.color_ramp.elements[1].position=hi; r.color_ramp.elements[1].color=c1; L.new(src,r.inputs[0]); return r.outputs[0]
    out=N_.new('ShaderNodeOutputMaterial'); em=N_.new('ShaderNodeEmission'); pr=N_.new('ShaderNodeBsdfPrincipled'); pr.name='Export'; pr.inputs['Roughness'].default_value=.9
    if isinstance(base,str):
        t=N_.new('ShaderNodeTexImage'); t.image=bpy.data.images.load(TEX+base+'.png',check_existing=True); col=t.outputs[0]; L.new(col,pr.inputs['Base Color'])
        if n in ALPHA: L.new(t.outputs[1],pr.inputs['Alpha'])
    else:
        t=N_.new('ShaderNodeRGB'); t.outputs[0].default_value=srgb(base); col=t.outputs[0]; pr.inputs['Base Color'].default_value=srgb(base); m.diffuse_color=srgb(base)
    if n in FLAT: L.new(col,em.inputs[0])
    else:
        lw=N_.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value=.3
        if n=='stocking': col=mix('MIX',ramp(lw.outputs[1],.15,.75,(0,0,0,1)),col,srgb((92,76,104)))      # sheer where it faces the viewer
        d=N_.new('ShaderNodeBsdfDiffuse'); s=N_.new('ShaderNodeShaderToRGB'); bw=N_.new('ShaderNodeRGBToBW'); L.new(d.outputs[0],s.inputs[0]); L.new(s.outputs[0],bw.inputs[0])
        lo,hi=(.07,.12) if n in('face','lid') else (.13,.19) if n in('skin','nail') else (.30,.37); lit=ramp(bw.outputs[0],lo,hi)
        if n not in('face','lid'):
            ao=N_.new('ShaderNodeAmbientOcclusion'); ao.inputs['Distance'].default_value=.05; ao.samples=8; lit=mix('MULTIPLY',1.,lit,ramp(ao.outputs['AO'],.50,.80))
        c=mix('MIX',lit,mix('MULTIPLY',1.,col,tuple(sh)),col)
        dark=n in('hair','tail','navy','skirt','stocking','black','navydark','strap')
        rim=ramp(lw.outputs[1],.58,.95,(.11,.11,.19,1) if dark else (.07,.05,.06,1)); c=mix('ADD',.6 if dark else .5,c,mix('MULTIPLY',1.,rim,lit) if not dark else rim)
        L.new(c,em.inputs[0])
    if n in ALPHA:
        tr=N_.new('ShaderNodeBsdfTransparent'); ms=N_.new('ShaderNodeMixShader'); L.new(t.outputs[1],ms.inputs[0]); L.new(tr.outputs[0],ms.inputs[1]); L.new(em.outputs[0],ms.inputs[2]); L.new(ms.outputs[0],out.inputs[0])
    else: L.new(em.outputs[0],out.inputs[0])
    m['toon_out']=True; return m
def outline_mat():
    m=bpy.data.materials.new('outline'); m.use_nodes=True; nt=m.node_tree; nt.nodes.clear(); e=nt.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value=srgb((34,28,52)); o=nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(e.outputs[0],o.inputs[0]); m.use_backface_culling=True; return m
def bones():
    B={}; c=lambda *a:np.array(a,float)
    def b(n,h,t,p): B[n]=(np.array(h,float),np.array(t,float),p)
    b('hips',c(0,.012,.96),c(0,.008,1.055),None); b('spine',c(0,.008,1.055),c(0,-.002,1.15),'hips'); b('chest',c(0,-.002,1.15),c(0,.006,1.25),'spine'); b('upperChest',c(0,.006,1.25),c(0,.034,1.35),'chest')
    b('neck',c(0,.034,1.35),c(0,.026,1.41),'upperChest'); b('head',c(0,.026,1.41),c(0,.026,1.62),'neck')
    for sd,s in(('left',1),('right',-1)):
        M=lambda p:np.asarray(p,float)*[s,1,1]
        b(sd+'Eye',M((.040,-.02,1.4855)),M((.040,-.06,1.4855)),'head'); b(sd+'Ear',M((.078,.018,1.600)),M((.139,.012,1.706)),'head')
        b(sd+'Shoulder',M((.025,.026,1.322)),M(SH),'upperChest'); b(sd+'UpperArm',M(SH),M(EL),sd+'Shoulder'); b(sd+'LowerArm',M(EL),M(WR),sd+'UpperArm'); b(sd+'Hand',M(WR),M(PB+N(WR-EL)*.06),sd+'LowerArm')
        for n,p in FING.items():
            pr=sd+'Hand'
            for i,nm in enumerate(('Metacarpal','Proximal','Distal') if n=='Thumb' else('Proximal','Intermediate','Distal')): b(sd+n+nm,M(p[i]),M(p[i+1]),pr); pr=sd+n+nm
        b(sd+'UpperLeg',M((.070,.006,.915)),M((.068,-.004,.54)),'hips'); b(sd+'LowerLeg',M((.068,-.004,.54)),M((.073,.016,.115)),sd+'UpperLeg'); b(sd+'Foot',M((.073,.016,.115)),M((.075,-.075,.035)),sd+'LowerLeg'); b(sd+'Toes',M((.075,-.075,.035)),M((.078,-.140,.035)),sd+'Foot')
        for i,(h,t) in enumerate((((.112,.036,1.580),(.160,.045,1.530)),((.160,.045,1.530),(.172,.048,1.455)),((.172,.048,1.455),(.172,.052,1.380)))): b(f'{sd}Twin{i}',M(h),M(t),'head' if i==0 else f'{sd}Twin{i-1}')
    zb=[1.42,1.30,1.17,1.04,.95]
    for k in range(5):
        xs=(k-2)*.11
        for i in range(4):
            f=lambda j:np.array([xs*(.35+.65*j/3),.128+.012*j-.10*abs(xs),zb[j]]); b(f'Hair{k}_{i}',f(i),f(min(i+1,4)),'head' if i==0 else f'Hair{k}_{i-1}')
    for i in range(5):
        q=[int(39*min((j+.15)/5.15,1)) for j in range(6)]; b(f'Tail{i}',TP[q[i]],TP[q[i+1]],'hips' if i==0 else f'Tail{i-1}')
    for k in range(8):
        a=k/8*2*np.pi; b(f'Skirt{k}',parts.skpt(a,1.0),parts.skpt(a,.845),'hips')
    for n in [f'Hair{k}_3' for k in range(5)]+[f'Skirt{k}' for k in range(8)]+['Tail4']+[s+x for s in('left','right') for x in('Twin2','Ear')]:
        h,t,_=B[n]; b(n.split('_')[0]+'_end',t,t+(t-h)*.25,n)   # tips for spring-bone chains
    return B
def make(name,ps,rig,mats,weld=True):
    V=[];F=[];UV=[];MI=[];off=0;W={};used=[]
    keys=sorted({k for p in ps for k in p.keys}); K={k:[] for k in keys}
    for p in ps:
        if p.mat not in used: used.append(p.mat)
        mi=used.index(p.mat); fl=[tuple(int(i)+off for i in f) for f in p.F]; F+=fl; MI+=[mi]*len(fl); UV.append(p.uv if p.uvfun is None else p.uvfun(p.V,p.F)); V.append(p.V)
        for k in keys: K[k].append(p.keys.get(k,p.V))
        for b,w in p.w(p.V).items():
            W.setdefault(b,[]).append((off,np.asarray(w,float)))
        off+=len(p.V)
    me=bpy.data.meshes.new(name); V=np.concatenate(V); me.from_pydata(V.tolist(),[],F); 
    for u in used: me.materials.append(mats[u])
    me.polygons.foreach_set('material_index',MI); me.polygons.foreach_set('use_smooth',[True]*len(F))
    uv=me.uv_layers.new(name='UVMap'); uv.data.foreach_set('uv',np.concatenate(UV).ravel()); me.update()
    cn=None
    if name=='Face': cn=N((V-[0,.035,1.475])*[1,1.1,.75])
    elif any(p.nfun is not None for p in ps):
        cn=np.zeros(len(V)*3); me.vertices.foreach_get('normal',cn); cn=cn.reshape(-1,3); o_=0
        for p in ps:
            if p.nfun is not None: cn[o_:o_+len(p.V)]=p.nfun(p.V)
            o_+=len(p.V)
    if cn is not None: me.normals_split_custom_set_from_vertices(cn.tolist())
    ob=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(ob)
    T=np.zeros((len(V),len(W))); 
    for j,(b,l) in enumerate(W.items()):
        for o,w in l:T[o:o+len(w),j]+=w
    kth=np.sort(T,1)[:,-4][:,None] if T.shape[1]>4 else 0; T=np.where(T>=np.maximum(kth,.004),T,0); T/=np.maximum(T.sum(1,keepdims=True),1e-9)
    for j,b in enumerate(W):
        if T[:,j].max()<=0: continue
        g=ob.vertex_groups.new(name=b); nz=np.nonzero(T[:,j])[0]; q=np.round(T[nz,j]*50)/50
        for val in np.unique(q):
            if val>0:g.add(nz[q==val].tolist(),float(val),'REPLACE')
    if keys:
        ob.shape_key_add(name='Basis')
        for k in keys: s=ob.shape_key_add(name=k); s.value=0; s.data.foreach_set('co',np.concatenate(K[k]).ravel())
    ob.parent=rig; md=ob.modifiers.new('Armature','ARMATURE'); md.object=rig; return ob
RATIO={'Body':.40,'Outfit':.28,'Shoes':.30} if LOD else {'Body':.55,'Outfit':.45,'Shoes':.5}
def reduce(p,ratio):
    """collapse-decimate one marching-cubes piece (trims stay dense so their edges are clean)"""
    if not isinstance(p.F,np.ndarray): return p
    me=bpy.data.meshes.new('t'); me.from_pydata(p.V.tolist(),[],p.F.tolist()); o=bpy.data.objects.new('t',me); bpy.context.scene.collection.objects.link(o)
    d=o.modifiers.new('d','DECIMATE'); d.ratio=.8 if p.mat=='pink' else ratio; e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    V=np.array([v.co[:] for v in e.vertices]); F=np.array([f.vertices[:] for f in e.polygons]); bpy.data.objects.remove(o); return Piece(V,F,p.mat,w=p.w,nfun=p.nfun,uvfun=p.uvfun)
def build(outline=True,decimate=True):
    bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
    ar=bpy.data.armatures.new('Armature'); rig=bpy.data.objects.new('YeonSeohwa',ar); sc.collection.objects.link(rig); bpy.context.view_layer.objects.active=rig; bpy.ops.object.mode_set(mode='EDIT')
    for n,(h,t,p) in bones().items():
        e=ar.edit_bones.new(n); e.head=h; e.tail=t
        if p:e.parent=ar.edit_bones[p]
    bpy.ops.object.mode_set(mode='OBJECT'); ar.display_type='STICK'; rig.show_in_front=True
    mats={n:material(n) for n in MATS}; ol=outline_mat(); obs={}
    for n,ps in G.items():
        if decimate and n in RATIO: ps=[reduce(p,RATIO[n]) for p in ps]
        o=make(n,ps,rig,mats); obs[n]=o
        if outline:
            o.data.materials.append(ol); s=o.modifiers.new('Outline','SOLIDIFY'); s.thickness={'Face':.0009,'Hair':.0010,'Tail':.0010,'Accessories':.0006}.get(n,.0011); s.offset=1; s.use_flip_normals=True; s.use_rim=False; s.material_offset=len(o.data.materials)-1
            if n=='Face':
                g=o.vertex_groups.new(name='OutlineMask'); g.add(list(range(face.NSKULL)),1,'REPLACE'); s.vertex_group='OutlineMask'; s.thickness_vertex_group=0
    return rig,obs
def world():
    sc=bpy.context.scene; w=bpy.data.worlds.new('W'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(1,1,1,1); w.node_tree.nodes['Background'].inputs[1].default_value=.12
    l=bpy.data.lights.new('Key','SUN'); l.energy=3.2; l.angle=.05; o=bpy.data.objects.new('Key',l); sc.collection.objects.link(o); o.rotation_euler=(np.radians(52),0,np.radians(-28)); return o
def camera(loc,tgt,ortho=None,lens=60):
    from mathutils import Vector
    sc=bpy.context.scene; c=bpy.data.cameras.new('Cam'); o=bpy.data.objects.new('Cam',c); sc.collection.objects.link(o); o.location=loc; o.rotation_euler=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y').to_euler(); c.lens=lens
    if ortho:c.type='ORTHO';c.ortho_scale=ortho
    sc.camera=o; return o
def setup(rx,ry,samples=8,bg=(1,1,1)):
    s=bpy.context.scene; s.render.engine='BLENDER_EEVEE'; s.eevee.taa_render_samples=samples; s.render.resolution_x=rx; s.render.resolution_y=ry; s.view_settings.view_transform='Standard'; s.render.film_transparent=True; s.render.image_settings.color_mode='RGBA'
def shot(path): bpy.context.scene.render.filepath=path; bpy.ops.render.render(write_still=True)

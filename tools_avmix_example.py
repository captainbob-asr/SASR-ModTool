import re,shutil,os,sys
def parse(path):
    V,T,N=[],[],[];objs=[];cur=None;mat=None
    for l in open(path):
        p=l.split()
        if not p: continue
        if p[0]=='v':V.append(l.strip())
        elif p[0]=='vt':T.append(l.strip())
        elif p[0]=='vn':N.append(l.strip())
        elif p[0]=='o':cur=dict(name=p[1],faces=[]);objs.append(cur)
        elif p[0]=='usemtl':mat=p[1]
        elif p[0]=='f':
            cur['faces'].append((mat,[tuple(int(x) for x in t.split('/')) for t in p[1:]]))
    return V,T,N,objs
mV,mT,mN,mO=parse('miiobj/Mii_tree00.obj')
aV,aT,aN,aO=parse('avobj/Avatar_tree01.obj')
body=[o for o in aO if o['name'].startswith('MainBodyShape')][0]
# avatar material base -> mii slot (LOD1 body, MiiBodyShape_26 slots)
slot={'AvCarMatte':'MiiCarMatte_15','AvCarGlow':'MiiCarMatte_15','AvCarTyres':'MiiTyre_16','AvWheelGloss':'MiiTyre_17','WHEELCHROME':'MiiTyre_17',
 'AvCarIntMatte':'MiiCarMatte1_18','AvCarIntGloss':'MiiCarMatte1_18','AvCarGloss':'GLOSS_19','AvCarShiney':'GLOSS_20','CHROME':'GLOSS_21',
 'AvCarGlass':'MiiWindscreen_22','CHROME1':'CHROME1_23','AvCarIntShiney':'CHROME1_23','AvWheelShiney':'MiiWheelHub_24'}
tex={'MiiCarMatte_15':'AVCARMAIN_DF','MiiTyre_16':'AVCARWHL_DF','MiiTyre_17':'AVCARWHL_DF','MiiCarMatte1_18':'AVCARINT_DF','GLOSS_19':'AVCARMAIN_DF',
 'GLOSS_20':'AVCARMAIN_DF','GLOSS_21':'AVCARMAIN_DF','MiiWindscreen_22':'AVCARGLASS','CHROME1_23':'AVCARINT_DF','MiiWheelHub_24':'AVCARWHL_DF'}
# avatar: material name 'AvCarMatte_0' -> base
def base(m): return re.sub(r'_\d+$','',m)
newfaces=[]
for m,f in body['faces']:
    b=base(m)
    if b in slot: newfaces.append((slot[b],f,'A'))
    else: print('unmapped',m)
out=['mtllib Mii_tree00.mtl']
vi=ti=ni=0
mt=open('miiobj/Mii_tree00.mtl').read()
def emit(vs,ts,ns,faces,name):
    global vi,ti,ni
    out.append('o '+name)
    used_v=sorted({c[0] for _,f in faces for c in f});used_t=sorted({c[1] for _,f in faces for c in f});used_n=sorted({c[2] for _,f in faces for c in f})
    mv={x:i+1+vi for i,x in enumerate(used_v)};mtt={x:i+1+ti for i,x in enumerate(used_t)};mn={x:i+1+ni for i,x in enumerate(used_n)}
    for x in used_v:out.append(vs[x-1])
    for x in used_t:out.append(ts[x-1])
    for x in used_n:out.append(ns[x-1])
    last=None
    for m,f in faces:
        if m!=last: out.append('usemtl '+m);last=m
        out.append('f '+' '.join('%d/%d/%d'%(mv[a],mtt[b],mn[c]) for a,b,c in f))
    vi+=len(used_v);ti+=len(used_t);ni+=len(used_n)
for o in mO:
    if o['name']=='MiiBodyShape_26':
        # group avatar faces by slot, order as mii slots
        order=['MiiCarMatte_15','MiiTyre_16','MiiTyre_17','MiiCarMatte1_18','GLOSS_19','GLOSS_20','GLOSS_21','MiiWindscreen_22','CHROME1_23','MiiWheelHub_24']
        fs=[(s,f) for sl in order for s,f,_ in newfaces if s==sl]
        emit(aV,aT,aN,fs,o['name'])
    else:
        emit(mV,mT,mN,o['faces'],o['name'])
os.makedirs('avmix',exist_ok=True)
open('avmix/Mii_tree00.obj','w').write('\n'.join(out)+'\n')
# mtl: copy mii mtl, retarget textures for slots
res=[];cur=None
for l in mt.split('\n'):
    if l.startswith('newmtl'):cur=l.split()[1]
    if l.startswith('map_Kd') and cur in tex: l='map_Kd textures/%s.png'%tex[cur]
    res.append(l)
open('avmix/Mii_tree00.mtl','w').write('\n'.join(res))
os.makedirs('avmix/textures',exist_ok=True)
for d in ('miiobj','avobj'):
    for f in os.listdir(d+'/textures'):shutil.copy(d+'/textures/'+f,'avmix/textures/'+f)
for f in os.listdir('miiobj'):
    if f.endswith('.obj') and 'tree00' not in f or f.endswith('.mtl') and 'tree00' not in f: shutil.copy('miiobj/'+f,'avmix/'+f)

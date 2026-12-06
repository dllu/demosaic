from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw
from fixed_qualitative import sha,CACHE,REGISTRY,checked

d=Path(__file__).resolve().parent;out=Path('docs/results/unified-compact-readout-controls/optics-transfer')
ids=['circular-pupil-576','aperture-conditioned-rank4','cfa-rank4-static','cfa-joint-6000']
sources=[CACHE/'runs'/n for n in ids];runs=[json.loads((p/'receipt.json').read_bytes())for p in sources];assert len(runs[0]['cases'])==37
rows={};views=[]
for case,initial in runs[0]['cases'].items():
    s,profile,k=case.split('/');arrays=[];images=[]
    for p,rec in zip(sources,runs,strict=True):
        c=rec['cases'][case];assert c['sensor_xywh']==initial['sensor_xywh'] and c['display_ev']==initial['display_ev'] and c['noise']==initial['noise']
        arrays.append(c['sensor_chw_sha256']);images.append(Image.open(checked(p/case/'restored.png',c['png_sha256'])).convert('RGB'))
    delta=np.asarray(images[1],np.int16)-np.asarray(images[0],np.int16)
    blur=initial.get('joint_ca',{}).get('blur') or {}
    rows[case]=dict(parent_linear=arrays[0],conditioned_linear=arrays[1],identical_linear=arrays[0]==arrays[1],blur=blur,rms_display=float(np.sqrt((delta.astype(float)**2).mean())),max_display=int(abs(delta).max()),xywh=initial['sensor_xywh'],ev=initial['display_ev'],noise=initial['noise'])
    include=case.startswith('plaque/') or case.startswith('cab/iso6400') or k in ('chain-link-fence','overcast-sky') or case=='ifc/iso700/helipad'
    if include:
        reference=CACHE/'references'/runs[0]['registry_sha256']/s/k
        suffix='camera-jpeg' if s in ('ifc','plaque')else'iso100-ahd'
        ims=[Image.open(reference/'noisy.png'),*images,Image.open(reference/(suffix+'.png'))]
        w,h=images[0].size;cw,ch=min(116,w),min(78,h);x=(w-cw)//2;y=(h-ch)//2 if s!='plaque' else 27
        views.append((case,[im.convert('RGB').crop((x,y,x+cw,y+ch))for im in ims]))
b=Image.new('RGB',(6*121,len(views)*108),'#202023');draw=ImageDraw.Draw(b)
for i,(case,crops)in enumerate(views):
    draw.text((0,i*108),case,fill='white')
    for j,(key,im)in enumerate(zip(['Noisy Bayer','Parent','Aperture rank 4','Fixed rank 4','Crossed Bayer','JPEG / ISO 100'],crops,strict=True)):
        draw.text((j*121,i*108+13),key,fill='white');b.paste(im,(j*121,i*108+27))
pic=out/'aperture-native.png';b.save(pic)
(out/'aperture-native.json').write_text(json.dumps(dict(program=sha(Path(__file__)),registry=sha(REGISTRY),receipts={n:sha(p/'receipt.json')for n,p in zip(ids,sources)},image=sha(pic),rows=rows),indent=2)+'\n')
print([(k,x['identical_linear'])for k,x in rows.items()if k.startswith(('bark','fur','commons'))])

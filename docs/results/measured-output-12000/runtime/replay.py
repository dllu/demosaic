"""Compare the same checkpoint on two grids and two implementations of the larger grid."""
from pathlib import Path
import json,hashlib,numpy as np,gzip,shutil
from PIL import Image,ImageDraw
from fixed_qualitative import REGISTRY,sha
root=Path('.cache/fixed-qualitative/runs');out=Path('docs/results/measured-output-12000/runtime')
tags=['measured-output-12000','measured-output-12000-torch1024','measured-output-12000-trt1024']
j=[json.loads((root/t/'receipt.json').read_text()) for t in tags]
assert len({x['checkpoint_sha256'] for x in j})==1 and len({x['registry_sha256'] for x in j})==1 and len(j[0]['cases'])==37
assert j[1]['policy']==j[2]['policy'] and j[1]['policy']['tile']==1024
rows={};worst=[]
for key in j[0]['cases']:
 meta=[z['cases'][key] for z in j]
 for k in ('noise','sensor_xywh','display_ev'):
  assert all(m[k]==meta[0][k] for m in meta)
 lin=[];png=[]
 for tag,m in zip(tags,meta):
  p=root/tag/key/'linear.npy';q=p.with_name('restored.png')
  assert sha(p)==m['sensor_chw_sha256'] and sha(q)==m['png_sha256']
  lin.append(np.load(p).astype('f'));png.append(np.array(Image.open(q)).astype('f'))
 row={}
 for name,a,b in [('grid',0,1),('engine',1,2),('combined',0,2)]:
  x=lin[a]-lin[b];y=png[a]-png[b]
  row[name]=dict(linear_rms_dn16=float(np.sqrt((x*x).mean())*65535),linear_abs_p99_dn16=float(np.quantile(abs(x),.99)*65535),display_rms=float(np.sqrt((y*y).mean())),display_abs_p99=float(np.quantile(abs(y),.99)),display_abs_max=float(abs(y).max()))
 rows[key]=row
for k in ('grid','engine','combined'):
 print(k,sorted([(v[k]['display_rms'],c) for c,v in rows.items()],reverse=True)[:5],flush=True)
 worst+=sorted(rows,key=lambda c:rows[c][k]['display_rms'],reverse=True)[:2]
for case in ['cab/iso6400/fine-green-mesh-left','platform/station-fit/overcast-sky','ifc/iso700/open-sky-west','ifc/iso700/tower-sky','plaque/plaque-fit/celebration']:
 worst.append(case)
worst=list(dict.fromkeys(worst))
cv=Image.new('RGB',(3*165,len(worst)*128),'#181818');dr=ImageDraw.Draw(cv);selections={}
for i,key in enumerate(worst):
 dr.text((2,128*i),key,fill='white');ims=[Image.open(root/t/key/'restored.png') for t in tags]
 # Locate the worst signed display difference by RMS in native 160x90 windows.
 a,b=[np.asarray(im,dtype='f') for im in [ims[0],ims[-1]]];e=np.square(a-b).mean(-1);h,w=e.shape;rh=min(h,90);rw=min(w,160)
 xs=sorted(set([*range(0,w-rw+1,16),w-rw]));ys=sorted(set([*range(0,h-rh+1,16),h-rh]))
 _,x,y=max((e[y:y+rh,x:x+rw].mean(),x,y) for x in xs for y in ys)
 selections[key]=[x,y,rw,rh]
 for col,(t,im) in enumerate(zip(('Default 512','PyTorch 1024','TensorRT 1024'),ims)):dr.text((165*col,128*i+17),t,fill='white');cv.paste(im.crop((x,y,x+rw,y+rh)),(165*col,128*i+35))
cv.save(out/'fixed-grid.png')
for t in tags[1:]:
 with gzip.open(out/(t+'-fixed.json.gz'),'wb') as f:f.write((root/t/'receipt.json').read_bytes())
shutil.copyfile(__file__,out/'replay.py')
(out/'fixed-grid.json').write_text(json.dumps(dict(checkpoint=j[0]['checkpoint_sha256'],registry=sha(REGISTRY),source=sha(Path(__file__)),policies={t:m['policy'] for t,m in zip(tags,j)},replays={t:sha(root/t/'receipt.json') for t in tags},engine=j[-1]['unified_neural_engine'],cases=rows,native_crops=selections,board=sha(out/'fixed-grid.png')),indent=2)+'\n')

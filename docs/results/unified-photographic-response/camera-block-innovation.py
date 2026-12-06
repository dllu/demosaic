"""Original-site block color innovation. Estimate on one Bayer half and score its sign on the other."""
from pathlib import Path
import json,hashlib
import numpy as np,torch
from torch.nn import functional as F
from demosaic.restore import load_mode
from demosaic.precision import ieee_fp32
from demosaic.cfa import unpack
from evaluate_packed_research import ARGUMENTS,CANONICAL,INDEX_SHA,sha
root=Path('/content/v10');r=Path('.cache/unified-v10');dest=Path('/content/gain-analysis/camera-block-innovation.json')
assert sha(CANONICAL)==INDEX_SHA
paths={'Quality':next(p for p in root.rglob('quality.safetensors') if sha(p)=='9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09'),'paired8k':r/'paired-lens-remote/ema-008000.safetensors','source6k':r/'source-radiance-remote/ema-006000.safetensors'}
nets={k:load_mode('quality' if k=='Quality' else 'unified',p,sha(p))[0] for k,p in paths.items()};rows=[]
def split(v,width):
 return F.avg_pool2d(v.double(),width,width)*width**2
with torch.inference_mode(),ieee_fp32():
 for i,rec in enumerate(v for v in json.loads(CANONICAL.read_text())['records'] if v['stage']!='photo'):
  ctx=rec['context'];f=Path(rec['arrays']['path']);assert sha(f)==rec['arrays']['sha256']
  with np.load(f) as a:b={k:torch.from_numpy(a[k]).cuda() for k in a.files}
  args=[b[k] for k in ARGUMENTS];a,read=[ctx['noise'][k] for k in ('shot','read')];col=b['colors']
  raw=unpack(b['packed']).expand(-1,3,-1,-1);yy,xx=torch.meshgrid(torch.arange(raw.shape[-2],device=raw.device),torch.arange(raw.shape[-1],device=raw.device),indexing='ij');halves=((yy//2+xx//2)%2).bool()
  pattern=F.one_hot(col,3).permute(0,2,1)[:,:,:,None,None].expand(-1,-1,-1,raw.shape[-2]//2,raw.shape[-1]//2);pattern=F.pixel_shuffle(pattern.flatten(1,2).float(),2)
  mask=b['sensor_mask'].float();observed=pattern*mask.any(1,keepdim=True)
  reference=b['sensor_reference'];cut=(...,slice(32,-32),slice(32,-32))
  row=dict(stage=rec['stage'],scene=ctx['scene'],ids=ctx['ids'],input=sha(f),shot=a,read=read,models={})
  for name,net in nets.items():
   net.set_noise(a,read);pred=net(*args).clamp(0,1);store={}
   for width in (8,32,64):
    terms=[]
    for half in (halves,~halves):
     train=(observed*half)[cut];test=(mask*~half)[cut];r0=split(train,width);r1=split(test,width)
     innovation=split(((raw-pred)[cut])*train,width)/r0.clamp_min(1)
     residual=split(((pred-reference)[cut])*test,width)/r1.clamp_min(1)
     # Require both Bayer halves, enough valid registered sites per color and no saturated measurements.
     valid=(r0>=width**2/16)&(r1>=width**2/16)&(split(((raw>=.995)*pattern)[cut],width)==0)
     weight=r1*valid;sw=lambda v:(weight*v).sum((-1,-2))
     terms.append(torch.stack((sw(1),sw(residual),sw(innovation),sw(residual.square()),sw(innovation.square()),sw(residual*innovation)),dim=-1))
    store[str(width)]=torch.stack(terms).sum(0).cpu().tolist()
   row['models'][name]=store
  rows.append(row)
  if (i+1)%8==0:print(i+1,flush=True)
record=dict(program=sha(Path(__file__)),input=INDEX_SHA,weights={k:sha(p) for k,p in paths.items()},columns=['count','sum_err','sum_innovation','sum_err2','sum_innovation2','sum_product'],rows=rows)
dest.write_text(json.dumps(record)+'\n')

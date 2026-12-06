from pathlib import Path
import json,sys,subprocess
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
from fixed_qualitative import CACHE,REGISTRY,sha
d=Path(__file__).resolve().parent;root=Path('docs/results/channel-student-512');reg=sha(REGISTRY);label='channel-projection-48-development';archive=json.loads((root/'checkpoint.json').read_bytes());t=json.loads((root/'training.json').read_bytes());w=Path(archive['archive']).with_name('proposal-48.safetensors');assert sha(w)==t['initialization_sha256']
initial=CACHE/'runs'/label
if not (initial/'receipt.json').exists():subprocess.run([sys.executable,'scripts/fixed_qualitative.py','render','--mode','unified','--checkpoint',str(w),'--label',label],check=True)
receipt=json.loads((initial/'receipt.json').read_bytes());assert len(receipt['cases'])==37 and receipt['registry_sha256']==reg and receipt['checkpoint_sha256']==sha(w)
tags=['plaque-v1-quality','circular-pupil-576',label,'channel-student-512'];labels=['Quality','Original decoder','After channel fit','After distillation'];stats={};source={}
from fixed_qualitative import checked
cases=[k for k in receipt['cases'] if k.split('/')[0]in ['bark','fur','commons-sheet']]
b=Image.new('RGB',(6*117,len(cases)*139),'#252526');pen=ImageDraw.Draw(b)
for i,k in enumerate(cases):
 scene,prof,key=k.split('/');ref=CACHE/'references'/reg/scene/key
 target=np.array(Image.open(ref/'exact-target.png').convert('RGB'),dtype=float)
 height,width=target.shape[:2];x=(width-112)//2;y=(height-104)//2;box=[x,y,x+112,y+104]
 imgs=[('Noisy Bayer',ref/'noisy.png')];results={};hashes={}
 for tag,readable in zip(tags,labels):
  run=CACHE/'runs'/tag;r=json.loads((run/'receipt.json').read_bytes());c=r['cases'][k];p=checked(run/k/'restored.png',c['png_sha256']);a=np.array(Image.open(p),dtype=float);diff=a-target
  # Color channel disagreement after removing the luminance-like mean across channels.
  chroma=diff-diff.mean(2,keepdims=True);low=gaussian_filter(chroma,(3,3,0))
  results[tag]=dict(display_psnr=float(-10*np.log10((diff**2).mean()/255**2)),chroma_error_rms=float(np.sqrt((chroma**2).mean())),low_frequency_chroma_rms=float(np.sqrt((low**2).mean())))
  hashes[tag]=dict(checkpoint=r['checkpoint_sha256'],receipt=sha(run/'receipt.json'),output=sha(p),linear=c['sensor_chw_sha256']);imgs.append((readable,p))
 imgs.append(('Exact target',ref/'exact-target.png'));stats[k]=results;source[k]=dict(models=hashes,target=sha(ref/'exact-target.png'),noisy=sha(ref/'noisy.png'),xywh=receipt['cases'][k]['sensor_xywh'],ev=receipt['cases'][k]['display_ev'],noise=receipt['cases'][k]['noise'],view_xyxy=box)
 for j,(nm,p) in enumerate(imgs):
  pen.text((j*117,i*139+2),nm,fill='white');pen.text((j*117,i*139+14),key if j==0 else '',fill='white');b.paste(Image.open(p).convert('RGB').crop(box),(j*117,i*139+30))
p=root/'channel-fit-and-distillation.png';b.save(p);(root/'channel-fit-and-distillation.json').write_text(json.dumps(dict(rows=stats,provenance=source,board=sha(p),program=sha(Path(__file__)),registry=reg,initialization_replay=sha(initial/'receipt.json')),indent=2)+'\n')

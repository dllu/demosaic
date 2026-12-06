"""Record additive color-band/optics components against exact radiance and signed translations."""
from pathlib import Path
import torch,numpy as np,json,hashlib
from fixed_qualitative import sha
from phase_exposure_training import translated_exposures,translation_differences
from unified_frame_training import calibrate_adc
from train_spectral_ca import PROFILES
from demosaic.precision import ieee_fp32
from demosaic.restore import load_mode
r=Path('/content/heldout-phase');p=Path('/content/v10/.cache/unified-v10/continuous-sensor/ema-008000.safetensors')
plan=json.loads((r/'plan.json').read_text());bank=np.load(r/'bank.npz')['crops'];assert sha(r/'bank.npz')==plan['bank']
net=load_mode('unified',p,sha(p))[0];spec=net.spectral_coordinates;assert spec.green_reference
old=spec.separate;parts=[]
def save(*args,**kwargs):
 out=old(*args,**kwargs);parts.extend(out);return out
spec.separate=save
def stats(error,plain,sharp,target):
 # The 2 by 2 Gram matrix and numerator give exact linear MSE at any tested pair of gains.
 a,b=plain,sharp-plain
 return torch.stack([v.mean((-2,-1)) for v in (error.square(),a.square(),b.square(),a*b,a*error,b*error,a*target,b*target,target.square())],dim=-1).double().cpu().tolist()
rows=[]
with torch.inference_mode(),ieee_fp32():
 for i,(src,im) in enumerate(zip(plan['rows'],bank,strict=True)):
  pixels=torch.from_numpy(im.copy()).cuda()[None];assert hashlib.sha256(im.tobytes()).hexdigest()==src['crop']
  for k,(a,b) in enumerate((PROFILES[3],PROFILES[6])):
   g=torch.Generator(device='cuda').manual_seed(610984+i);batch=translated_exposures(pixels,192,g,(a,b));calibrate_adc(batch,g,states=4)
   raw=batch['raw'];col=batch['colors'];wb=batch['wb'];mat=batch['matrix'];truth=batch['target'];parts.clear();net.set_noise(a,b)
   out=net(raw,raw.clamp_min(0)*a+b,col,wb,mat,lens_offsets=batch['truth_field'],blur_sigma=batch['sigma']);plain,sharp=parts
   def cut(x):return x[...,12:-12,12:-12]
   row=dict(id=src['id'],group=src['group'],raw=hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest(),shot=a,read=b)
   for label,fn in [('radiance',lambda y:y),('translation',lambda y:translation_differences(y).flatten(0,1))]:
    row[label]=stats(*[cut(fn(t)) for t in (out-truth,plain,sharp,truth)])
   rows.append(row)
  if (i+1)%24==0:print(i+1,flush=True)
(r/'phase-band-moments.json').write_text(json.dumps(dict(weights=sha(p),code=sha(Path(__file__)),plan=sha(r/'plan.json'),optical_mix=float(spec.optical_mix.sigmoid()),columns=['err2','band2','extra2','band_extra','band_err','extra_err','band_target','extra_target','target2'],rows=rows))+'\n')

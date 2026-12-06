"""Score identical center pixels on the same exposure with 192 and 384 native pixels of support."""
import sys,json,hashlib
from pathlib import Path
import torch,numpy as np
from fixed_qualitative import sha
from phase_exposure_training import translated_exposures,translation_differences
from unified_frame_training import calibrate_adc
from train_spectral_ca import PROFILES
from demosaic.restore import load_mode
from demosaic.precision import ieee_fp32
d=Path('/content/heldout-phase/wide');r=Path('/content/v10/.cache/unified-v10');p=r/'continuous-sensor/ema-008000.safetensors'
j=json.loads((d/'plan.json').read_text());assert sha(d/'bank.npz')==j['bank'];imgs=np.load(d/'bank.npz')['crops']
net=load_mode('unified',p,sha(p))[0];rows=[]
with torch.inference_mode(),ieee_fp32():
 for i,(src,im) in enumerate(zip(j['rows'],imgs,strict=True)):
  assert hashlib.sha256(im.tobytes()).hexdigest()==src['wide_sha'];pixels=torch.from_numpy(im.copy()).cuda()[None]
  for k,(a,b) in enumerate((PROFILES[3],PROFILES[6])):
   g=torch.Generator(device='cuda').manual_seed(372180+i);v=translated_exposures(pixels,384,g,(a,b));calibrate_adc(v,g,states=4)
   t=v['target'][...,128:256,128:256];dt=translation_differences(t);row=dict(id=src['id'],group=src['group'],gain=a,read=b,raw=sha(d/'plan.json'),detector=hashlib.sha256(v['raw'].cpu().numpy().tobytes()).hexdigest(),methods={})
   for mode in ('384','192'):
    raw=v['raw'];field=v['truth_field'];cut=128
    if mode=='192':raw=raw[...,48:144,48:144];field=field[...,96:288,96:288];cut=32
    net.set_noise(a,b);obj={}
    h=net.spectral_coordinates.register_forward_hook(lambda m,x,y:obj.update(band=y[3]))
    try:pred=net(raw,raw.clamp_min(0)*a+b,v['colors'],v['wb'],v['matrix'],lens_offsets=field,blur_sigma=v['sigma'])
    finally:h.remove()
    pred=pred[...,cut:cut+128,cut:cut+128];band=obj['band'][...,cut:cut+128,cut:cut+128];change=translation_differences(pred);dband=translation_differences(band)
    row['methods'][mode]=dict(mse=float((pred-t).square().mean()),band_power=float(band.square().mean()),signal=dt.square().mean((-1,-2)).tolist(),projection=(dt*change).mean((-1,-2)).tolist(),band_projection=(dt*dband).mean((-1,-2)).tolist(),floor=((a*t.mean((0,2,3)).clamp_min(0)+b)/(.25*128**2)).tolist())
   rows.append(row)
  if (i+1)%4==0:print(i+1,flush=True)
(d/'results.json').write_text(json.dumps(dict(code=sha(Path(__file__)),plan=sha(d/'plan.json'),weight=sha(p),rows=rows))+'\n')

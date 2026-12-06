"""Conditional response to a supplied PSF on two identical ADC observations."""
from pathlib import Path
import hashlib,json,sys
import torch,numpy as np
from fixed_qualitative import sha
from paired_optical_training import optical_pair,calibrated_psf_response
from unified_frame_training import calibrate_adc
from train_spectral_ca import PROFILES
from demosaic.precision import ieee_fp32
from demosaic.restore import load_mode
from demosaic.unified_gat import signed_gat
from demosaic.color import render
from PIL import Image
r=Path('/content/psf-confirm');dest=r/'scores';dest.mkdir(exist_ok=True);tag=sys.argv[1];p=Path(sys.argv[2])
model=load_mode('spectral-ca' if tag=='optical-joint' else 'unified',p,sha(p))[0]
plan=json.loads((r/'plan.json').read_text());assert sha(r/'bank.npz')==plan['bank'];bank=np.load(r/'bank.npz')['crops'];rows=[]
with torch.inference_mode(),ieee_fp32():
 for i,(src,crop) in enumerate(zip(plan['rows'],bank,strict=True)):
  assert hashlib.sha256(crop.tobytes()).hexdigest()==src['crop'];pixels=torch.from_numpy(crop.copy()).cuda()[None]
  for flat in ([False,True] if i%4==0 else [False]):
   image=pixels if not flat else pixels.float().mean((1,2),keepdim=True).expand_as(pixels).round()
   for k,(a,b) in enumerate((PROFILES[3],PROFILES[6])):
    g=torch.Generator(device='cuda').manual_seed(1074852+i);batch=optical_pair(image,192,g,a,b,shared_psf=True);calibrate_adc(batch,g,states=2)
    raw=batch['raw'];assert torch.equal(raw[0],raw[1]);truth=batch['target'];col=batch['colors'];wb=batch['wb'];mat=batch['matrix']
    model.set_noise(a,b)
    if tag=='optical-joint':
     y=[]
     for sl in (slice(0,1),slice(1,2)):
      model.optical_sigma=batch['sigma'][sl];y.append(model(raw[sl],raw[sl].clamp_min(0)*a+b,col[sl],wb[sl],mat[sl],lens_offsets=batch['truth_field'][sl]))
     out=torch.cat(y)
    else:out=model(raw,raw.clamp_min(0)*a+b,col,wb,mat,lens_offsets=batch['truth_field'],blur_sigma=batch['sigma'])
    target=(truth[1]-truth[0])[:,10:-10,10:-10];change=(out[1]-out[0])[:,10:-10,10:-10];energy=target.square().mean((1,2));cross=(target*change).mean((1,2))
    row=dict(source=src['id'],group=src['group'],flat=flat,shot=a,read=b,raw=hashlib.sha256(raw[0].cpu().numpy().tobytes()).hexdigest(),sigma=batch['sigma'][1].tolist(),signal=energy.tolist(),projected=cross.tolist(),response=change.square().mean((1,2)).tolist(),floor=((a*truth[0].mean((1,2)).clamp_min(0)+b)/64).tolist(),mse=(out-truth).square()[...,10:-10,10:-10].mean((1,2,3)).tolist(),risk=float(calibrated_psf_response(signed_gat(out,a,b),batch)))
    if not flat:
     gt=truth[1:2];rendered=out[1:2]
     from torch.nn import functional as F
     hi=F.max_pool2d(gt,3,1,1);lo=-F.max_pool2d(-gt,3,1,1)
     wide=F.max_pool2d(gt,17,1,8)+F.max_pool2d(-gt,17,1,8)
     noise=(a*gt.clamp_min(0)+b).sqrt()
     sel=((hi-lo)<.06*wide)&(wide>6*noise)&(raw.new_ones(gt.shape).bool())
     valid=sel[...,12:-12,12:-12];exc=((rendered-hi).relu()+(lo-rendered).relu())/(wide+1e-9)
     changes=(out[1:2]-out[:1]).abs()
     if valid.any():row['edge_shoulders']=dict(sites=int(valid.sum()),mean=float(exc[...,12:-12,12:-12][valid].mean()),p95=float(exc[...,12:-12,12:-12][valid].quantile(.95)),rms_difference=float(changes[...,12:-12,12:-12][valid].square().mean().sqrt()))
    if not flat and i in (0,24) and k==0:
     ev=2 if truth[0].mean()<.06 else 0;row.update(native_roi=[48,48,96,96],ev=ev)
     for label,v in [('target',truth),(tag,out)]:
      im=render(v*2**ev,wb,mat)[:,:,48:144,48:144].mul(255).round().clamp(0,255).byte().cpu()
      for j,suffix in enumerate(('soft','sharp')):Image.fromarray(im[j].permute(1,2,0).numpy()).save(dest/f'{i}-{label}-{suffix}.png')
    rows.append(row)
  if (i+1)%24==0:print(tag,i+1,flush=True)
f=dest/f'{tag}.json';tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(dict(model=tag,weights=sha(p),plan=sha(r/'plan.json'),code=sha(Path(__file__)),simulator=sha(Path('scripts/paired_optical_training.py')),rows=rows))+'\n');tmp.replace(f)

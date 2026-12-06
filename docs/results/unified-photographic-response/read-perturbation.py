"""Symmetric electronic dither on natural exposures at a frozen optical calibration."""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import torch
from torch.nn import functional as F
from fixed_qualitative import sha
from demosaic.cfa import mosaic
from demosaic.restore import load_mode
from demosaic.release_models import checkpoint_path
from demosaic.precision import ieee_fp32
from phase_exposure_training import translated_exposures
from train_spectral_ca import PROFILES
from demosaic.unified_naf import SensorNAF
root=Path('.cache/unified-v10');d=root/'read-perturbation';bank=root/'heldout-phase'
plan=json.loads((bank/'plan.json').read_text())
assert sha(bank/'bank.npz')==plan['bank']
imgs=np.load(bank/'bank.npz')['crops']
models={'quality':checkpoint_path('quality'),'packed-parent-7500':root/'remote/ema-007500.safetensors','prox-only-7500':root/'prox-only-remote/ema-007500.safetensors','continuous-sensor-8000':root/'continuous-sensor-remote/ema-008000.safetensors','repeat-variance-4000':root/'repeat-variance-remote/ema-004000.safetensors'}
selection=np.random.default_rng(841904);sub=sorted(np.concatenate([selection.choice(np.arange(lo,lo+24),12,False) for lo in (0,24,48)]))
for tag,p in models.items():
 file=d/(tag+'.json')
 if file.exists():continue
 net=load_mode('quality' if tag=='quality' else 'unified',p,sha(p))[0].eval()
 captured={};hooks=[]
 if isinstance(net,SensorNAF):
  original=net.detector_update
  def capture(proposal,*args,**kw):
   captured['proposal']=proposal
   return original(proposal,*args,**kw)
  net.detector_update=capture
 elif spec:=getattr(net,'spectral_coordinates',None):
  hooks.append(spec.register_forward_hook(lambda module,args,out:captured.update(band=out[3])))
 rows=[]
 with torch.inference_mode(),ieee_fp32():
  for i in sub:
   im=imgs[i];src=plan['rows'][i];assert hashlib.sha256(im.tobytes()).hexdigest()==src['crop']
   pixels=torch.from_numpy(im.copy()).cuda()[None]
   for gain,(a,b) in enumerate([PROFILES[3],PROFILES[6]]):
    gen=torch.Generator(device='cuda').manual_seed(989141+int(i))
    data=translated_exposures(pixels,128,gen,(a,b));col=data['colors'][:1];wb=data['wb'][:1];mat=data['matrix'][:1]
    for flat in (False,True):
     target=data['target'][:1]
     if flat:target=target.mean((-1,-2),keepdim=True).expand_as(target)
     sites=mosaic(target,col);gen.manual_seed(972081+16*int(i)+4*gain+int(flat))
     level=torch.poisson(sites.clamp_min(0)/a,generator=gen)*a
     level+=torch.randn(level.shape,device='cuda',generator=gen)*b**.5
     perturb=torch.randn(level.shape,device='cuda',generator=gen)*(b**.5/4)
     raw=torch.cat([level-perturb,level+perturb]).clamp(-.03,1)
     raw=((raw+.03)/1.03*65535).round()/65535*1.03-.03
     colors=col.expand(2,-1);net.set_noise(a,b)
     kw={} if tag=='quality' else {'lens_offsets':raw.new_zeros(2,4,128,128),'blur_sigma':raw.new_zeros(2,3)}
     out=net(raw,raw.clamp_min(0)*a+b,colors,wb.expand(2,-1),mat.expand(2,-1,-1),**kw)
     versions={'full':out}
     if 'proposal' in captured:versions['proposal']=captured.pop('proposal')
     if 'band' in captured:versions['before_band']=out-captured.pop('band')
     order=col[0].argsort(stable=True)
     def diff(v):return .5*(v[1:2]-v[:1])
     noise=diff(raw)
     row=dict(id=src['id'],flat=flat,shot=a,read=b,observation=hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest(),methods={})
     for policy,image in versions.items():
      delta=diff(image)
      neighbor=F.pixel_unshuffle(delta,2).unflatten(1,(3,4)) # B C phase H W
      shotphase=mosaic(delta,col)
      def center(t):return t[...,8:-8,8:-8].double()
      def hp(t):return t-F.avg_pool2d(t,5,1,2,count_include_pad=False)
      interior=(raw>-.02995).all(0,keepdim=True)&(raw<.99995).all(0,keepdim=True)
      mask=center(interior)
      x=center(noise);y=center(shotphase);high=center(hp(shotphase));xh=center(hp(noise))
      # Signed gain at the identical actual measured site. Also measure energy of
      # the complete response, including changes orthogonal to that site's noise.
      def sums(x,y):return torch.stack([(mask*x.square()).sum((-1,-2)),(mask*x*y).sum((-1,-2)),(mask*y.square()).sum((-1,-2)),mask.sum((-1,-2))])[:,0,order].cpu().tolist()
      row['methods'][policy]=dict(native=sums(x,y),phase_highpass=sums(xh,high),neighbor_cross=(center(neighbor)*x[:,None]*mask[:,None]).sum((-1,-2))[0,:,order].cpu().tolist(),mse=float(center((image-target).square()).mean()))
     rows.append(row)
   if len(rows)%32==0:print(tag,len(rows),flush=True)
 for hook in hooks:hook.remove()
 if isinstance(net,SensorNAF):del net.detector_update
 file.with_suffix('.tmp').write_text(json.dumps(dict(weight=sha(p),code=sha(Path(__file__)),plan=sha(bank/'plan.json'),selection=[int(x) for x in sub],columns=['sum_input_sq','sum_input_output','sum_output_sq','valid_sites'],phases=['R','first G','second G','B'],rows=rows))+'\n')
 file.with_suffix('.tmp').replace(file);del net

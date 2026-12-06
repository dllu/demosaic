"""Crossed physical Bayer readouts at fixed radiance and fixed optics on withheld source shards."""
from pathlib import Path
import sys,json,hashlib,gzip
import torch,numpy as np
from PIL import Image,ImageDraw
from demosaic.precision import ieee_fp32
from demosaic.color import render
from demosaic.spectral_coordinates import align_components
from demosaic.unified_inference import load_unified
from demosaic.release_models import mode_digest,checkpoint_path
from demosaic.restore import load_mode
from paired_optical_training import optical_pair
from cfa_repeat_training import crossed_cfa_readouts,crossed_cfa_risk
from fixed_qualitative import sha
from unified_frame_training import calibrate_adc
from naf_sensor_training import continuous_sensor_profile
from torch.nn import functional as F

d=Path(__file__).resolve().parent;r=d.parent;out=Path('docs/results')
tag='circular-pupil-576'
root=Path('.cache/unified-gat-v1/bank2');ix=json.loads((root/'bank.json').read_bytes())
binding=json.loads((out/tag/'training.json').read_bytes())['binding'];held=binding['test_shards'];assert len(held)==86
c=json.loads((out/tag/'checkpoint.json').read_bytes());net=load_unified(Path(c['archive']),c['checkpoint_sha256'])[0].eval()
quality=load_mode('quality',checkpoint_path('quality'),mode_digest('quality'))[0].eval()
def rep(z):return z.repeat((8,)+(1,)*(z.ndim-1))
def sample(i,heldout=True):
 j=(held if heldout else binding['train_shards'])[i%(len(held) if heldout else len(binding['train_shards']))];sh=ix['shards'][j];q=root/sh['file'];assert sha(q)==sh['sha256']
 rng=np.random.default_rng(881534+i+(632100 if heldout else 0));gen=torch.Generator(device='cuda').manual_seed(int(rng.integers(2**47)))
 arr=np.load(q,mmap_mode='r');index=int(rng.integers(len(arr)));im=torch.from_numpy(np.array(arr[index:index+1],dtype='int32')).cuda()
 profile=i%7+1;shot,read=continuous_sensor_profile(profile,gen.initial_seed(),wide_read=True)
 optical=i%3!=0;kind=('circular' if i%3==1 else 'matched-gaussian') if optical else None
 pair=optical_pair(im,128,gen,shot,read,shaded=i%4==1,shared_psf=optical,pupil_model=kind,retain_detector_rgb=True)
 k=int(optical);target=pair['target'][k:k+1];data=pair['detector_rgb'][k:k+1]
 # In the nonoptical half, the simulator uses exactly the critically sampled target as its acquired image.
 if not optical:assert torch.equal(data,target)
 raw,cols=crossed_cfa_readouts(data,pair['shot'][:1],pair['read'][:1],gen)
 b={k2:rep(pair[k2][k:k+1]) for k2 in ('wb','matrix','shot','read','truth_field','sigma','sensor_frame')}
 b.update(raw=raw,colors=cols,mask=None)
 # Isolate the CFA from any artificial color/phase-specific ADC cap. Quantize each read independently to a common white.
 adu=float(2**int(rng.integers(12,17))-1);b['raw']=(raw.clamp(-.03,1)*adu).round()/adu;b['saturation_cutoff']=raw.new_full((8,4,1,1),1-.5/adu)
 return b,target,dict(shard=sh['sha256'],source_index=index,shot=shot,read=read,pattern_order=cols[:4].tolist(),pupil=kind,adu=adu,simulated_scene=i)
def predict(m,b,teacher):
 m.set_noise(b['shot'],b['read'])
 if teacher:
  z=m(b['raw'],b['raw'].clamp_min(0)*b['shot'][:,None,None,None]+b['read'][:,None,None,None],b['colors'],b['wb'],b['matrix'])
  return align_components(z[:,:,None],b['truth_field'])[:,:,0]
 return m(b['raw'],None,b['colors'],b['wb'],b['matrix'],lens_offsets=b['truth_field'],blur_sigma=b['sigma'],sensor_frame=b['sensor_frame'],saturation_cutoff=b['saturation_cutoff'])
def metrics(y,target,b):
 c=(...,slice(12,-12),slice(12,-12));yuv=lambda t:t[:,[0,2]]-t[:,1:2]
 display=render(y,b['wb'],b['matrix']);truth=render(target,b['wb'][:1],b['matrix'][:1])
 parts={}
 for k,z,t in [('sensor',y,target),('display',display,truth),('local chroma',yuv(y),yuv(target))]:
  if k=='local chroma':
   z=z-F.avg_pool2d(z,5,1,2);t=t-F.avg_pool2d(t,5,1,2)
  total,common,cfa,repeat=crossed_cfa_risk(z[c],t[c]);v=[float(x.detach()) for x in (total,common,cfa,repeat)]
  assert abs(v[0]-sum(v[1:]))<max(v[0]*1e-5,1e-11);parts[k]=v
 return parts
if __name__=='__main__':
 n=86;rows=[];seen=d/'cfa-results.json.gz'
 with torch.inference_mode(),ieee_fp32():
  for i in range(n):
   b,t,meta=sample(i)
   meta['models']={label:metrics(predict(m,b,teacher),t,b) for label,m,teacher in [(tag,net,False),('Quality',quality,True)]};rows.append(meta)
   if (i+1)%8==0:print(i+1,flush=True)
 receipt=dict(candidate=c['checkpoint_sha256'],quality=mode_digest('quality'),program=sha(Path(__file__)),operator=sha(Path('scripts/cfa_repeat_training.py')),optics=sha(Path('scripts/paired_optical_training.py')),source_bank=sha(root/'bank.json'),columns=['single_view_mse','common_bias','pattern_bias','repeat_variance'],rows=rows)
 seen.write_bytes(gzip.compress(json.dumps(receipt,separators=(',',':')).encode(),mtime=0))

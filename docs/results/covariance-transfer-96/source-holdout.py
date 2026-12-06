"""Independent training-bank splits and phase/variance coverage of the merged decoder."""
from pathlib import Path
from collections import defaultdict
import sys,time,math,gzip,json
import numpy as np
import torch
from PIL import Image,ImageDraw
from demosaic.cfa import malvar
from demosaic.release_models import mode_digest,checkpoint_path
from demosaic.restore import load_mode
from demosaic.spectral_coordinates import align_components
from demosaic.color import render
d=Path(__file__).resolve().parent;tag='covariance-transfer-96';out=Path('docs/results')/tag
while not (out/'checkpoint.json').exists():time.sleep(5)
ns={'__file__':str(d.parent/'texture-transfer/fit.py'),'__name__':'evaluation_acquisition'}
saved=sys.argv;sys.argv=[str(d.parent/'texture-transfer/fit.py'),'unused'];code=(d.parent/'texture-transfer/fit.py').read_text().split('rows=[];first=0;before=0')[0];exec(compile(code,str(d.parent/'texture-transfer/fit.py'),'exec'),ns);sys.argv=saved
read=lambda p:json.loads(p.read_text())
from demosaic.unified_inference import load_unified
from demosaic.precision import ieee_fp32
from fixed_qualitative import sha
initial=ns['model'];w=read(out/'checkpoint.json');candidate=load_unified(Path(w['archive']),w['checkpoint_sha256'])[0].eval()
control=load_unified(Path(w['matched_scalar_archive']),w['matched_scalar_sha256'])[0].eval()
quality=load_mode('quality',checkpoint_path('quality'),mode_digest('quality'))[0];rows=[];gallery={};images=0
def restore(net,z,is_quality):
 net.set_noise(z['shot'],z['read'])
 if is_quality:
    est=net(z['raw'],z['shot'][:,None,None,None]*z['raw'].clamp_min(0)+z['read'][:,None,None,None],z['colors'],z['wb'],z['matrix'])
    if z['field'] is not None:
     est=align_components(est[:, :, None],z['field']*z['available'].reshape(-1,1,1,1))[:,:,0]
    return est
 return net(z['raw'],None,z['colors'],z['wb'],z['matrix'],lens_offsets=z['field'],prior_present=z['available'],blur_sigma=z['blur_prior'],sensor_frame=z.get('sensor_frame'),saturation_cutoff=z['saturation_cutoff'])
def photo_stats(y,z):
 pred=y.reshape(2,4,*y.shape[1:]).mean(0);truth=z['target'][:4];out={}
 for side in range(2):
    delta=(truth[1+2*side]-truth[2*side])[...,12:-12,12:-12]
    response=(pred[1+2*side]-pred[2*side])[...,12:-12,12:-12]
    unit=delta.square().mean();out['signed_response_'+str(side)]=float((response*delta).mean()/(unit+(2/65535)**2));out['truth_rms_'+str(side)]=float(unit.sqrt())
    if side:
     null=delta.abs().amax(0)<1/65535
     out['unchanged_region_rms_dn16']=float(65535*(response.square()*null).sum().div((null.sum()*3).clamp_min(1)).sqrt()) if null.any() else None
 return out
def image(v,wb,mat,ev,box):
 rgb=render(v[None]*2**ev,wb[None],mat[None])[0].permute(1,2,0).clamp(0,1).mul(255).round().byte().cpu().numpy()
 return Image.fromarray(rgb).crop(box)
tick=time.monotonic()
with torch.inference_mode(),ieee_fp32():
 for i in range(144):
    z,k,sources=ns['draw'](i,True);images+=len(z['raw']);results={};outs={}
    for label,net in [('Quality',quality),('Initial decoder',initial),('Scalar at matched noise',control),('Noise projection',candidate)]:
     y=restore(net,z,label=='Quality');outs[label]=y;results[label]=ns['losses'](y,z,k)[1]
     if k.startswith('photographic-'):results[label].update(photo_stats(y,z))
    rows.append(dict(step=i,kind=k,sources=sources,metrics=results,noise=[z['shot'].tolist(),z['read'].tolist()]))
    if k.startswith('photographic-') and k not in gallery:
     j=3;gt=z['target'][j];h,wid=gt.shape[-2:];x=(wid-112)//2;y=(h-112)//2
     raw=z['raw'][j:j+1];col=z['colors'][j:j+1];qq=malvar(raw,col)[0];ev=2 if gt.mean()<.08 else 0
     ims=[('Noisy Bayer',qq),*[(l,v[j]) for l,v in outs.items()],('Exact target',gt)]
     board=Image.new('RGB',(6*117,139),'#202023');pen=ImageDraw.Draw(board)
     for ci,(lab,tile) in enumerate(ims):board.paste(image(tile,z['wb'][j],z['matrix'][j],ev,(x,y,x+112,y+112)),(ci*117,25));pen.text((ci*117,3),lab,fill='white')
     path=out/(k+'-triplet.png');board.save(path)
     gallery[k]=dict(source=sources,step=i,subroi_in_simulated_frame=[x,y,112,112],exposure_ev=ev,gain=float(z['shot'][j]),read=float(z['read'][j]),checkpoint=read(out/'checkpoint.json')['checkpoint_sha256'],model_inputs_chw=[list(z['raw'][j].shape),z['colors'][j].tolist(),z['wb'][j].tolist(),z['matrix'][j].tolist()],board=sha(path),state='opaque textured physical acquisition, draw 1',raw_sha256=__import__('hashlib').sha256(raw.cpu().numpy().tobytes()).hexdigest())
    if (i+1)%24==0:print(i+1,k,flush=True)
summary={}
for kind in sorted({q['kind'] for q in rows}):
 group=[q for q in rows if q['kind']==kind];summary[kind]={}
 for name in ('Quality','Initial decoder','Scalar at matched noise'):
  ss={}
  for metric in group[0]['metrics'][name]:
   paired=[q['metrics']['Noise projection'][metric]-q['metrics'][name][metric] for q in group if q['metrics']['Noise projection'][metric] is not None and q['metrics'][name][metric] is not None]
   if paired:ss[metric]=float(np.mean(paired))
  summary[kind][name]=ss
rec=out/'heldout-photos.json.gz';rec.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));(out/'heldout-photos.json').write_text(json.dumps(dict(summary=summary,examples=images,acquisitions=len(rows),rows=sha(rec),program=sha(Path(__file__)),seconds=time.monotonic()-tick,gallery=gallery,parent=ns['binding']['parent'],matched_noise_control=w['matched_scalar_sha256'],quality=mode_digest('quality'),candidate=read(out/'checkpoint.json')['checkpoint_sha256'],quality_optics='Relative geometric alignment only where a prior was supplied; no deconvolution.'),indent=2)+'\n')

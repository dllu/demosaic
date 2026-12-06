from pathlib import Path
import json,sys,torch,numpy as np,gzip
from demosaic.unified_inference import load_unified,camera_prior,camera_blur,detector_cutoffs
from demosaic.restore import load_mode
from demosaic.precision import ieee_fp32
from demosaic.inference import restore_tiled
from fixed_qualitative import REGISTRY,observation,display,sha
from evaluate_packed_research import CANONICAL,INDEX_SHA,_primary_batch
from score_cab_contrast import spectra,measure
d=Path(__file__).resolve().parent;r=Path('docs/results');info=json.loads((d/'recipes.json').read_bytes());scene=json.loads(REGISTRY.read_bytes());cab=scene['scenes']['cab'];src=scene['sources'][cab['input']];assert sha(Path(src['path']))==src['sha256']
raw,c,wb,m,meta=observation(cab,Path(src['path']),with_metadata=True);field,_=camera_prior(Path(src['path']),raw.shape);sigma,_=camera_blur(Path(src['path']))
pack=Path('docs/results/spectral-ca-detail-v1/cab-observations.npz');obs=np.load(pack);assert sha(pack)==json.loads(pack.with_suffix('.json').read_bytes())['bundle_sha256'];assert sha(CANONICAL)==INDEX_SHA
records=[v for v in json.loads(CANONICAL.read_bytes())['records'] if v['stage'] in ('known','unseen')]
for v in records:assert sha(Path(v['arrays']['path']))==v['arrays']['sha256']
with ieee_fp32(),torch.inference_mode():
 for tag,obj in info['paths'].items():
  p=d/(tag+'.safetensors');key=obj['sha256'];model,_,policy=load_mode('unified',p,key)
  cam=load_unified(p,key)[0].eval()
  model.saturation_cutoff=detector_cutoffs(meta);model.optical_sigma=sigma
  for prof in cab['profiles']:
   for name,reg in cab['regions'].items():
    freq=[(.1171875,.07421875),(-.08984375,.0703125 if name.endswith('left') else .07421875)]
    ref=[spectra(obs[name+'_reference_rgb'],f) for f in freq];noisy=[spectra(obs[name+'_noisy_rgb'],f) for f in freq];shift,_=measure(ref,noisy,noisy)
    img,stats=restore_tiled(model,raw,c,wb=wb,matrix=m,roi=reg['sensor_xywh'],**scene['profiles'][prof],lens_profile=field,**policy);case=prof+'-'+name
    _,metrics=measure(ref,noisy,[spectra(img[1].numpy(),f) for f in freq],shift)
    dest=d/(tag+'-'+case+'.png');display(img,wb,m,cab['display_ev']).save(dest)
    obj.setdefault('cab',{})[case]=dict(sensor_xywh=reg['sensor_xywh'],metrics=metrics,png=sha(dest),noise=scene['profiles'][prof],display_ev=cab['display_ev'])
  rows=[row for rec in records for row in _primary_batch(cam,rec)];assert len(rows)==162
  obj['cameras']={s:float(np.mean([z['metrics']['sensor_psnr'] for z in rows if z['stage']==s])) for s in ('known','unseen')}
  (d/(tag+'-cameras.json.gz')).write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
  (d/(tag+'.json')).write_text(json.dumps(dict(model=obj,source=src['sha256'],registry=sha(REGISTRY),program=sha(Path(__file__)),recipe=sha(d/'recipes.json'),canonical=INDEX_SHA,policy=policy),indent=2)+'\n')
  print(tag,obj['cameras'],{k:[round(v['coherent_relative_contrast'],3) for v in z['metrics']] for k,z in obj['cab'].items()},flush=True)

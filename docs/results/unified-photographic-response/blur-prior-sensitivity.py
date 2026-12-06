"""Use the same full-frame CA, exposure and sensor samples while varying only the excess PSF."""
from pathlib import Path
import json,numpy as np,torch
from fixed_qualitative import CACHE,REGISTRY,sha,checked,observation,display
from report_unified_plaque import registered_detail
from review_ca_plaque import edge_metrics
from demosaic.inference import restore_tiled
from demosaic.restore import load_mode
from demosaic.unified_inference import detector_cutoffs
from demosaic.lateral_ca import RadialCA
r=Path('.cache/unified-v10');d=r/'blur-prior-sensitivity';d.mkdir(exist_ok=True);cfg=json.loads(REGISTRY.read_text());scene=cfg['scenes']['plaque'];region=scene['regions']['celebration'];casekey='plaque/plaque-fit/celebration'
cap=Path(cfg['sources'][scene['input']]['path']);assert sha(cap)==cfg['sources'][scene['input']]['sha256']
raw,col,wb,mat,meta=observation(scene,cap,with_metadata=True);old=CACHE/'runs/refined-field-v7';ref=json.loads((old/'receipt.json').read_text());case=ref['cases'][casekey];prior=case['joint_ca'];field=RadialCA(**prior['profile']);sigma=np.array(prior['blur']['sigma_rgb_px']);star=region['star_profile']
jp=CACHE/'references'/ref['registry_sha256']/'plaque/celebration/camera-jpeg.png'
weights={'v7':Path('src/demosaic/weights/unified-gat-frame.safetensors'),'continuous8k':r/'continuous-sensor-remote/ema-008000.safetensors','psf8k':r/'psf-teaching-control-remote/ema-008000.safetensors'}
assert sha(weights['v7'])==ref['checkpoint_sha256']
rows=[];curves={};bind={}
for name,w in weights.items():
 model,_,policy=load_mode('unified',w,sha(w));model.saturation_cutoff=detector_cutoffs(meta);assert policy==ref['policy']
 for excess in ('internal',0,.5,1.,1.5):
  key=f'{name}_{excess}';model.optical_sigma=None if excess=='internal' else (sigma**2+excess**2)**.5
  if model.optical_sigma is not None:model.optical_sigma=model.optical_sigma.tolist()
  out,stats=restore_tiled(model,raw,col,wb=wb,matrix=mat,roi=case['sensor_xywh'],**case['noise'],lens_profile=field,**policy)
  array=out.numpy();curves[key]=array;bind[key]=sha(w);path=d/(key+'.npy');np.save(path,array)
  if name=='v7' and excess==0:
   original=np.load(checked(old/casekey/'linear.npy',case['sensor_chw_sha256']));assert abs(original-array).max()<3e-5
  display(out,wb,mat,case['display_ev']).save(d/(key+'.png'));edges={rr:[edge_metrics(array,rr,c,h,side) for c,hs in zip(star['centers_in_crop'],star['dark_window_distances'],strict=True) for side,h in zip((-1,1),hs,strict=True)] for rr in (star['row_in_crop'],*star['verification_rows'])}
  rows.append(dict(name=key,weight=sha(w),excess=excess,sigma=model.optical_sigma,edges=edges,linear=sha(path)));print(key,flush=True)
  (d/'rows.json').write_text(json.dumps(dict(source=sha(cap),program=sha(Path(__file__)),parent_policy=sha(old/'receipt.json'),case=casekey,policy=policy,rows=rows))+'\n')
registered_detail(d/'detail.json',curves,jp,bind,np.array(wb),np.array(mat).reshape(3,3),case)

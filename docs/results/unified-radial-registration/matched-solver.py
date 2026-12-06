import json,time,sys,numpy as np,torch,importlib.util
from pathlib import Path
from fixed_qualitative import REGISTRY,CACHE,sources,observation,sha
from demosaic.lateral_ca import RadialCA
from demosaic import radial_registration as m
r=Path('.cache/unified-v10');source=Path(m.__file__);d=r/'registration-confirmation';d.mkdir(exist_ok=True)
cfg=json.loads(REGISTRY.read_text());files=sources(cfg,None);control=Path('.cache/fixed-qualitative/runs/refined-field-paired2000/receipt.json');cc=json.loads(control.read_text())['cases'];res=[]
for name in ['plaque','platform','cab','ifc']:
 meta=cfg['scenes'][name];path=files[meta['input']];raw,colors,*_=observation(meta,path);pattern=''.join('RGB'[c] for c in colors.tolist());base=RadialCA.from_raf(path)
 for profile in meta['profiles']:
  ref=next(v['joint_ca'] for k,v in cc.items() if k.startswith(name+'/'+profile+'/'));h,w=raw.shape;axis=np.linspace(0,1,201);radius=np.hypot(h,w)/2
  torch.cuda.synchronize();t=time.monotonic();fit,b=m.refine_radial(raw,pattern,base,device='cuda',**cfg['profiles'][profile]);torch.cuda.synchronize();sec=time.monotonic()-t
  field_error=[np.interp(axis,fit.radii,getattr(fit,c))-np.interp(axis,ref['profile']['radii'],ref['profile'][c]) for c in ('red','blue')]
  shift=np.asarray(field_error)*radius*axis
  row=dict(scene=name,profile=profile,seconds=sec,patches=b['counts'],baseline_count=ref['residual_fit']['counts'],rms_vs_cpu=np.sqrt(np.mean(shift**2,1)).tolist(),max_abs_vs_cpu=np.abs(shift).max(1).tolist(),field=vars(fit));res.append(row);print(name,profile,b['counts'],row['rms_vs_cpu'],sec,flush=True)
(d/'fixed-field-equivalence.json').write_text(json.dumps(dict(source=sha(source),control=sha(control),device=torch.cuda.get_device_name(),rows=res),indent=2)+'\n')

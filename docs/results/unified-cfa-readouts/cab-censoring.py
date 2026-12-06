"""Measure coherent attenuation from robust peak selection on independent green samples."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.ndimage import uniform_filter,gaussian_filter
from fixed_qualitative import REGISTRY,observation,sha
d=Path(__file__).parent;cfg=json.loads(REGISTRY.read_bytes());sc=cfg['scenes']['cab'];p=Path(cfg['sources'][sc['input']]['path'])
assert sha(p)==cfg['sources'][sc['input']]['sha256'];raw,c,_,_=observation(sc,p)
c=np.asarray(c).ravel();raw=np.asarray(raw);rows=[]
for case,region in sc['regions'].items():
 x,y,w,h=region['sensor_xywh']
 for profile in sc['profiles']:
  params=cfg['profiles'][profile]
  freq=[(.1171875,.07421875),(-.08984375,.0703125 if case.endswith('left') else .07421875)]
  components=[]
  for j in np.flatnonzero(c==1):
   gy,gx=divmod(int(j),2);gy=(gy-y)%2;gx=(gx-x)%2
   obs=raw[y-16+gy:y+h+16:2,x-16+gx:x+w+16:2]
   mean=uniform_filter(obs,9,mode='nearest')[8:-8,8:-8];obs=obs[8:-8,8:-8]
   stdev=np.sqrt(params['shot']*np.maximum(mean,0)+params['read']+1e-11)
   yy,xx=np.indices(obs.shape);X=2*xx+gx;Y=2*yy+gy
   win=np.outer(np.hanning(obs.shape[0]),np.hanning(obs.shape[1]));z=obs-mean
   arm=[]
   for q in (4,8,10000):
    value=np.clip(z,-q*stdev,q*stdev)
    arm.append([np.sum(win*value*np.exp(-2j*np.pi*(fx*X+fy*Y)))/win.sum() for fx,fy in freq])
   components.append(arm)
   clipped=(abs(z)>4*stdev);rows.append(dict(case=case,profile=profile,green_phase=int(j),clipped_fraction=float(clipped.mean()),clipped_window_energy=float((win*clipped*z*z).sum()/(win*z*z).sum()),shot=params['shot'],read=params['read']))
  a=np.array(components);u=a.mean(0);den=np.maximum(abs(u[-1])**2,1e-30);att=(u*u[-1].conj()).real/den
  stable=(a[0]*a[1].conj()).real;stable=stable/np.maximum(stable[-1],1e-30)
  record=dict(case=case,profile=profile,frequency=freq,ratio_signed_to_unclipped=att.tolist(),ratio_cross_green=stable.tolist())
  rows.append(record);print(case,profile,att[0].round(4),flush=True)
(d/'results.json').write_text(json.dumps(dict(program=sha(Path(__file__)),capture=sha(p),registry=sha(REGISTRY),definition='Native phase-corrected two-green sinusoidal projections before and after capping residuals at 4 / 8 standard deviations. Both use identical 9-packed-pixel local trend and 160 native pixels. Isolates the amplitude term before applying support or the decoder.',rows=rows),indent=2)+'\n')

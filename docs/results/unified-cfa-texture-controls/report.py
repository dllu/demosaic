from pathlib import Path
import json
import numpy as np
d=Path('docs/results/unified-cfa-texture-controls');out=Path('docs/comparisons/unified-frame/photographic-transfer.md');title='## What happens beyond a real strand ending in the simulator'
kinds=('crossing','boundary','flat');data={k:json.loads((d/(k+'.json')).read_bytes())for k in kinds}
labels={'Quality':'Quality','circular-pupil-576':'Circular pupil','texture-transfer-768':'Photographic transfer','covariance-transfer-96':'Noise covariance projection','frame-teacher-24000':'Optical teacher 24k','physical-camera-24000':'Physical camera 24k'}
rng=np.random.default_rng(781294);resample=rng.integers(0,96,(10000,96));stats={}
for k in kinds:
 rows=data[k]['rows'];assert len(rows)==96
 names=['green_highpass_rms_dn16','chroma_highpass_rms_dn16','largest_green_sinusoid_dn16'] if k=='flat' else ['intact','outside-6-12','outside-12-24']
 for n in labels:
  for other in ('Quality','circular-pupil-576'):
   for metric in names:
    def grab(key):
     return np.array([r['models'][key][metric] if k=='flat' else r['methods'][key][metric]['signed_transfer'] for r in rows])
    v,u=grab(n),grab(other);methods={'mean':(v-u).mean(),'mean95':np.quantile((v-u)[resample].mean(1),[.025,.975]).tolist()}
    if k!='flat':
     methods.update(p95_abs=np.quantile(abs(v),.95)-np.quantile(abs(u),.95),p95_abs95=np.quantile(np.quantile(abs(v)[resample],.95,axis=1)-np.quantile(abs(u)[resample],.95,axis=1),[.025,.975]).tolist())
    stats.setdefault(k,{}).setdefault(n,{}).setdefault(other,{})[metric]=methods
dest=d/'paired.json';dest.write_text(json.dumps(dict(seeds=96,draws=10000,rng_seed=781294,interval='Paired percentile bootstrap across sensor acquisitions; marginal intervals for individual comparisons.',comparisons=stats),indent=2)+'\n')
outlines=[title,'','Each model sees the same two RAW observations of a surface. One contains the test wire and the other omits it. The noise is coupled so the difference isolates the model’s response to that wire. On 96 crossings the other wire continues. On another 96 boundaries the test wire ends against a flat, an edge or a different texture. The exterior is 6–12 pixels beyond the true ending. We separately measured 96 flat or sloping surfaces.','',
'| Model | Intact crossing, mean signed response | Beyond crossing, mean signed | Beyond crossing, p95 absolute | Beyond isolated ending, p95 absolute | Flat residual green / chroma, mean DN16 |','| --- | ---: | ---: | ---: | ---: | ---: |']
for n,l in labels.items():
 c,b,f=[data[k]['summary'][n] for k in kinds]
 v=[100*c['intact']['signed_transfer']['mean'],100*c['outside-6-12']['signed_transfer']['mean'],100*c['outside-6-12']['signed_transfer']['p95_abs'],100*b['outside-6-12']['signed_transfer']['p95_abs']]
 outlines+=['| '+l+' | '+' | '.join(f'{a:.1f}%' for a in v)+' | '+' / '.join(f"{f['all'][m]['mean']:.2f}" for m in ('green_highpass_rms_dn16','chroma_highpass_rms_dn16'))+' |']
x=stats['crossing']['texture-transfer-768']['circular-pupil-576']['outside-6-12'];y=stats['flat']['texture-transfer-768']['circular-pupil-576']['green_highpass_rms_dn16']
outlines+=['',f"The photographic fit changes average transfer past a crossing by {100*x['mean']:+.2f} percentage points against its parent (paired 95% interval {100*x['mean95'][0]:+.2f} to {100*x['mean95'][1]:+.2f}). Its flat green residual changes by {y['mean']:+.2f} DN16 ({y['mean95'][0]:+.2f} to {y['mean95'][1]:+.2f}). The native crossing board shows clearer intersections within the subject. On the isolated flat-ending board, faint diagonals extend beyond the wire. A smooth-looking sky on one capture is insufficient to rule out this texture transfer. [Crossing observations](../../results/unified-cfa-texture-controls/crossing.json) · [Boundary observations](../../results/unified-cfa-texture-controls/boundary.json) · [Flat and sloping surfaces](../../results/unified-cfa-texture-controls/flat.json) · [Paired uncertainty](../../results/unified-cfa-texture-controls/paired.json)",'','![Same interrupted wire observed by the six models](../../results/unified-cfa-texture-controls/boundary.png)','','[Two-wire intersections and separate background](../../results/unified-cfa-texture-controls/crossing.png) · [Amplified flat residuals](../../results/unified-cfa-texture-controls/flat.png) · [Evaluator and checkpoint identities](../../results/unified-cfa-texture-controls/manifest.json)','']
s=out.read_text().split('\n'+title)[0].rstrip();out.write_text(s+'\n\n'+'\n'.join(outlines))

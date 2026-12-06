"""Summarize paired natural-scene readouts at equal source weight."""
from pathlib import Path
import json,hashlib,gzip,sys
import numpy as np
from fixed_qualitative import sha
d=Path(__file__).parent;c=d.parent/'texture-context';t=d.parent/'independent-material-teacher';root=Path('docs/results');out=root/'texture-transfer-768';raw={}
for name in ('quality-geometric','circular-pupil-576','photographic-phase-1152','texture-transfer-768','optical-joint'):
 p=(t if name=='optical-joint' else c)/(name+'.json')
 if not p.exists():continue
 j=json.loads(p.read_bytes())
 if len(j['rows'])==48:raw[name]=j
assert {'quality-geometric','circular-pupil-576','texture-transfer-768'}<=raw.keys()
def measures(row):
 z=row['384'];k=z['128'];return np.array([z['sensor_db'],*k['gain'],k['bias'],k['variance']])
outrows={};source=raw['circular-pupil-576']['rows']
for name,v in raw.items():
 rows=v['rows'];assert len(rows)==len(source) and all(x['source']==y['source'] and x['shot']==y['shot'] for x,y in zip(source,rows));outrows[name]={}
 for label in ['multiple','single','control']:
  groups={}
  for i,z in enumerate(rows):
   if z['class']=='photographic-'+label:groups.setdefault(z['source'][0],[]).append(i)
  arr=np.stack([np.mean([measures(rows[i]) for i in inds],axis=0) for inds in groups.values()])
  base=np.stack([np.mean([measures(source[i]) for i in inds],axis=0) for inds in groups.values()]);diff=arr-base
  draws=np.random.default_rng(653422).integers(len(arr),size=(5000,len(arr)));ci=np.quantile(diff[draws].mean(1),[.025,.975],axis=0)
  outrows[name][label]=dict(sources=len(groups),acquisitions=sum(map(len,groups.values())),mean=arr.mean(0).tolist(),delta=diff.mean(0).tolist(),paired_95=ci.tolist())
archive=out/'matched-context.json.gz';archive.write_bytes(gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0))
(out/'matched-context.json').write_text(json.dumps(dict(program=sha(Path(__file__)),rows=sha(archive),inputs=[384,384],scored_center=[160,160],frequencies='Two exact-target-selected directions under a 128-pixel window',metrics=['Sensor PSNR','First signed response','Second signed response','Signed complex bias squared','Repeat variance'],reference='circular-pupil-576',results=outrows),indent=2)+'\n')
print({k:[round(float(a),4) for a in v['multiple']['mean']] for k,v in outrows.items()})

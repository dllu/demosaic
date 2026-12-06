"""Score true latent optical targets under a matched physical acquisition on previously withheld shards."""
from pathlib import Path
import sys,json,gzip,time,hashlib
import numpy as np
import torch
from fixed_qualitative import sha
from demosaic.precision import ieee_fp32
from demosaic.unified_inference import load_unified
d=Path(__file__).resolve().parent;r=d.parent;script=r/'shared-plaque/pupil.py';s=script.read_text();env={'__name__':'optical_draws','__file__':str(script)};old=sys.argv;sys.argv=[str(script),'measurement'];exec(s[:s.index("state=d/'state.pt'")],env);sys.argv=old
tags=['circular-pupil-576','channel-student-512','cfa-joint-6000'];out=Path('docs/results/unified-compact-readout-controls');out.mkdir(exist_ok=True);dest=out/'optical-holdout.json';done=out/'optical-holdout-rows.json.gz'
def fetch(tag):
 c=json.loads((Path('docs/results')/tag/'checkpoint.json').read_bytes());assert sha(Path(c['archive']))==c['checkpoint_sha256']
 return load_unified(c['archive'],c['checkpoint_sha256'])[0].requires_grad_(False).eval(),c['checkpoint_sha256']
# Immutable dataset observations allow the model evaluations to finish independently.
for name in tags:
 target=d/(name+'-optical-heldout.json.gz')
 if target.exists():continue
 while not Path('docs/results',name,'checkpoint.json').exists():time.sleep(8)
 m,w=fetch(name);rows=[];start=time.monotonic()
 with torch.inference_mode(),ieee_fp32():
  for i in range(32):
   for family in ('circular','matched-gaussian'):
    z,shard,indices=env['draw'](13760+i,family,True);y=env['predict'](m,z);vals=env['evaluate'](y,z)[1]
    rows.append(dict(i=i,family=family,shard=shard,images=indices,shot=z['shot'].tolist(),read=z['read'].tolist(),psf=z['sigma'].tolist(),raw=hashlib.sha256(z['raw'].cpu().numpy().tobytes()).hexdigest(),scores=vals))
  print(name,len(rows),flush=True)
 target.write_bytes(gzip.compress(json.dumps(dict(checkpoint=w,rows=rows,seconds=time.monotonic()-start)).encode(),mtime=0));del m
 torch.cuda.empty_cache()
allresults={n:json.loads(gzip.decompress((d/(n+'-optical-heldout.json.gz')).read_bytes()))for n in tags}
summ={};base=allresults[tags[0]]['rows'];rng=np.random.default_rng(819104)
for n in tags[1:]:
 summ[n]={}
 for family in ('circular','matched-gaussian'):
  vals={}
  for q,b in zip(allresults[n]['rows'],base,strict=True):
   assert q['raw']==b['raw'] and q['shard']==b['shard']
   if q['family']!=family:continue
   for k in ('sensor_db','display_db','shoulder','phase','transfer'):
    a,t=np.array(q['scores'][k]),np.array(b['scores'][k]);entries={'sharp_'+k:(a[2:]-t[2:]).mean(),'optically_soft_'+k:(a[:2]-t[:2]).mean()} if k in ('sensor_db','display_db') else {k:(a-t).mean()}
    for metric,v in entries.items():vals.setdefault(metric,[]).append(v)
  nrow=len(next(iter(vals.values())));idx=rng.integers(0,nrow,(10000,nrow));summ[n][family]={k:dict(mean=float(np.mean(v)),paired_95pct=np.quantile(np.asarray(v)[idx].mean(1),[.025,.975]).tolist())for k,v in vals.items()}
done.write_bytes(gzip.compress(json.dumps(allresults).encode(),mtime=0));dest.write_text(json.dumps(dict(summary=summ,rows=sha(done),sampler=sha(script),scorer=sha(Path(__file__)),bank=env['binding']['bank'],model_hashes={k:v['checkpoint']for k,v in allresults.items()},units='Thirty-two held-out QI shards; two latent pairs per family and shard, full native green-reference single-pass in FP32. Both optical variants use the same received sensor samples.'),indent=2)+'\n')

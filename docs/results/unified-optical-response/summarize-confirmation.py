"""Paired intervals across untouched sources; share the resample across both noise levels."""
from pathlib import Path
import sys,json,hashlib
from collections import defaultdict
import numpy as np
d=Path(__file__).parent
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ci(a):
 v=np.array(a);g=np.random.default_rng(7570732)
 return [float(v.mean()),*np.quantile(v[g.integers(len(v),size=(10000,len(v)))].mean(1),[.025,.975]).tolist()]
def response(v):
 t,c,n=(np.array(v[k]) for k in ('signal','projected','floor'));w=t/(t+n)
 return float((w*c/(t+1e-18)).sum()/max(1e-16,w.sum()))
def score(v,u):
 psnr=10*np.log10(np.array(u['mse'])/v['mse'])
 return [response(v)*100,(response(v)-response(u))*100,*psnr]
base=json.loads((d/'continuous.json').read_text());out={}
for name in sys.argv[1:]:
 p=d/(name+'.json');j=json.loads(p.read_text());assert base['plan']==j['plan']==sha(d/'plan.json')
 groups={k:defaultdict(list) for k in ('all','over045','edge','flat')}
 for v,u in zip(j['rows'],base['rows'],strict=True):
  assert v['source']==u['source'] and v['shot']==u['shot'] and u['raw']==v['raw']
  if v['flat']:
   groups['flat'][v['source']].append([np.sqrt(np.mean(v['response']))*65535])
   continue
  a=score(v,u);groups['all'][v['source']].append(a)
  if np.mean(v['sigma'])>.45:groups['over045'][v['source']].append(a)
  if 'edge_shoulders' in v:
   e=v['edge_shoulders'];f=u['edge_shoulders'];assert e['sites']==f['sites']
   groups['edge'][v['source']].append([e['mean']*100,(e['mean']-f['mean'])*100, (e['p95']-f['p95'])*100])
 result={k:dict(n=len(b),scores=[ci(t) for t in np.array([np.mean(v,axis=0) for v in b.values()]).T]) for k,b in groups.items()}
 # Pool information over all observations before dividing. Near-zero true
 # changes do not independently identify a fractional response.
 from collections import defaultdict
 proj=defaultdict(lambda:np.zeros(2));reference=defaultdict(lambda:np.zeros(2))
 for v,u in zip(j['rows'],base['rows'],strict=True):
  if v['flat']:continue
  for rec,store in [(v,proj),(u,reference)]:
   t,c,n=(np.array(rec[k]) for k in ('signal','projected','floor'))
   store[rec['source']]+=np.array([(c/(t+n)).sum(),(t/(t+n)).sum()])
 a=np.stack(list(proj.values()));b=np.stack(list(reference.values()))
 rng=np.random.default_rng(7570732);ix=rng.integers(len(a),size=(10000,len(a)))
 def slope(z):return 100*z[...,0].sum(axis=-1)/z[...,1].sum(axis=-1)
 def interval(z,zs):return [float(z),*np.quantile(zs,[.025,.975]).tolist()]
 result['all']['scores'][:2]=[interval(slope(a),slope(a[ix])),interval(slope(a)-slope(b),slope(a[ix])-slope(b[ix]))]
 result.update(null_median=float(np.median([np.sqrt(np.mean(x['response']))*65535 for x in j['rows'] if x['flat']])),weights=j['weights'],rows=sha(p))
 out[name]=result
 print(name,'n',result['over045']['n'],'response%',result['over045']['scores'][0], 'sharp dB',result['over045']['scores'][3], 'null median',result['null_median'],'shoulder diff pp',result['edge']['scores'][1])
(d/'summary.json').write_text(json.dumps(dict(plan=sha(d/'plan.json'),calculations=sha(Path(__file__)),labels=['response_pct','delta_response_pp','delta_soft_db','delta_sharp_db'],edge=['mean_excursion_pct','delta_mean_pp','delta_p95_pp'],models=out),indent=2)+'\n')

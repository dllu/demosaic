from pathlib import Path
import hashlib,json,numpy as np
d=Path('.cache/unified-v10/spatial-psf/confirm');d.mkdir(exist_ok=True);r=d.parent.parent
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
cfg=json.load(open('configs/ca-corpus.json'));m=Path(cfg['manifest']);assert sha(m)==cfg['manifest_sha256'];seen=set();excluded={}
for name in ['heldout-phase/plan.json','camera-gain-grid/gain-plan.json','read-factorial/gain-plan.json']:
 p=r/name;j=json.load(p.open());excluded[name]=sha(p);seen.update(row.get('id',row.get('source_id')) for row in j['rows'])
for p in [Path('docs/results/full-corpus-long100k-primary-v1/primary.json'),Path('docs/results/spectral-ca-boundary-v1/confirm-snr-plan.json'),Path('docs/results/paired-lens-2000/optical.json'),Path('docs/results/paired-lens-2000/headroom.json')]:
 j=json.load(p.open());seen.update(j.get('source_averages',{}));seen.update(v.get('id',v.get('source_id')) for v in j.get('rows',[])+j.get('fresh_rows',[]));excluded[str(p)]=sha(p)
eligible=[v for v in map(json.loads,m.open()) if v['split']=='val' and v['id'] not in seen and min(v['shape'][:2])>=385];rng=np.random.default_rng(862049)
bank=[];rows=[]
for i in rng.choice(len(eligible),48,replace=False):
 v=eligible[i];p=m.parent/v['cache'];assert sha(p)==v['cache_sha256']
 y,x=[int(n) for n in rng.integers([0,0],np.array(v['shape'][:2])-384)]
 crop=np.ascontiguousarray(np.load(p,mmap_mode='r')[y:y+385,x:x+385]);bank.append(crop);rows.append(dict(id=v['id'],xy=[x,y],source=v['cache_sha256'],crop=hashlib.sha256(crop.tobytes()).hexdigest(),group='random'))
np.savez_compressed(d/'bank.npz',crops=np.stack(bank));(d/'plan.json').write_text(json.dumps(dict(seed=862049,code=sha(Path(__file__)),bank=sha(d/'bank.npz'),excluded=excluded,manifest=sha(m),rows=rows),indent=2)+'\n')

"""Bind both sets of trained conditioning tables and aggregate genuinely separate draws."""
from pathlib import Path
import hashlib,gzip,json,sys,time,subprocess,shutil
import numpy as np
d=Path(__file__).resolve().parent;r=d.parent;fdir=r/'final-native';dest=Path('docs/results/unified-local-evidence');dest.mkdir(exist_ok=True);root=dest.parent
names=['exposure-conditioned-384','green-evidence-384']
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def wait(p):
 while not p.exists():time.sleep(6)
wait(d/'heldout.json')
h=read(d/'heldout.json');t=read(d/'fit.json');assert h['binding']==t['binding'] and h['state']==t['state']==sha(d/'state.pt')
assert sha(d/'source.tar.xz')==t['binding']['source'] and len(h['rows'])==144
for k in ('source.tar.xz','fit.json','fit.py','conditioning.py','replay.py','cameras.py','bench.json','null.py','publish.py','bind.py','freeze.py'):
 shutil.copyfile(d/k,dest/k)
for k in ('heldout','nulls'):(dest/(k+'.json.gz')).write_bytes(gzip.compress((d/(k+'.json')).read_bytes(),mtime=0))
stats={}
for k in sorted({row['kind'] for row in h['rows']}):
 rows=[v for v in h['rows']if v['kind']==k];summary={}
 for arm in ('exposure','local'):
  summary[arm]={m:float(np.mean([v[arm][m]-v['parent'][m]for v in rows]))for m in rows[0]['parent']}
 stats[k]=dict(acquisitions=len(rows),parent_delta=summary)
(d/'study.json').write_text(json.dumps(dict(binding=h['binding'],state=h['state'],fit=sha(dest/'fit.json'),source=sha(dest/'source.tar.xz'),validation=sha(dest/'heldout.json.gz'),nulls=sha(dest/'nulls.json.gz'),groups=stats),indent=2)+'\n');shutil.copyfile(d/'study.json',dest/'summary.json')
for n in names:
 wait(root/n/'three-cameras.json');wait(root/n/'plaque-detail.json')
subprocess.run([sys.executable,str(fdir/'crops.py'),*names],check=True)
p=d/'registered.py';p.write_bytes((fdir/'registered.py').read_bytes())
subprocess.run([sys.executable,str(p),'circular-pupil-576',*names],check=True)
print('paired native review ready',flush=True)

"""Bind the scoped two-arm internal threshold study and matched independent observations."""
from pathlib import Path
import json,gzip,shutil,hashlib
import numpy as np
d=Path(__file__).parent
out=Path('docs/results/unified-threshold-controls');out.mkdir(exist_ok=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
j=read(d/'holdout.json');t=read(d/'fit.json')
assert t['binding']==j['binding'] and t['source_sha256']==j['source_sha256']==sha(d/'source.tar.xz') and t['state']==j['state']==sha(d/'state.pt')
assert t['binding']['program']==sha(d/'fit.py') and len(j['rows'])==168
for name in ['fit.py','fit.json','source.tar.xz','replay.py','bind.py','study.py']:shutil.copyfile(d/name,out/name)
archive=out/'heldout.json.gz';archive.write_bytes(gzip.compress((d/'holdout.json').read_bytes(),mtime=0))
stats={}
for k in sorted({r['kind'] for r in j['rows']}):
    group=[r for r in j['rows'] if r['kind']==k];g={}
    for arm in ['fixed','calibrated']:
        g[arm]={m:float(np.mean([r[arm][m]-r['parent'][m] for r in group])) for m in group[0]['parent']}
    stats[k]=dict(acquisitions=len(group),delta=g)
(out/'summary.json').write_text(json.dumps(dict(fit=sha(out/'fit.json'),holdout=sha(archive),source=t['source_sha256'],runner=sha(out/'replay.py'),arm_endpoint={'fixed':'constant-threshold-480','calibrated':'noise-threshold-480'},groups=stats),indent=2)+'\n')

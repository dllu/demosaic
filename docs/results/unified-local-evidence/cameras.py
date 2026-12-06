from pathlib import Path
import gzip,json,sys,hashlib
import numpy as np,torch
from demosaic.precision import ieee_fp32
from replay import load as load_unified
from evaluate_packed_research import CANONICAL,INDEX_SHA,_primary_batch
from fixed_qualitative import sha
d=Path('docs/results');rec=[r for r in json.loads(CANONICAL.read_bytes())['records'] if r['stage'] in ('known','unseen')];assert sha(CANONICAL)==INDEX_SHA
for r in rec:assert sha(Path(r['arrays']['path']))==r['arrays']['sha256']
def camera_mean(rows,phase):
    groups={}
    for row in rows:
        if row['stage']==phase:
            groups.setdefault(row['scene'],{}).setdefault(row['pair'],[]).append(row['metrics']['sensor_psnr'])
    return float(np.mean([np.mean([np.mean(x) for x in pairs.values()]) for pairs in groups.values()]))

with ieee_fp32(),torch.inference_mode():
 for tag in ['exposure-conditioned-384','green-evidence-384']:
    out=d/tag;ck=json.loads((out/'checkpoint.json').read_bytes());model,state,policy=load_unified(ck['archive'],ck['checkpoint_sha256']);assert state['parent']==ck['metadata']['parent']
    rows=[v for r in rec for v in _primary_batch(model,r)];assert len(rows)==162
    dest=out/'camera-observations.json.gz';dest.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
    result=dict(checkpoint=ck['checkpoint_sha256'],parent=state['parent'],runner=state['runner'],canonical=INDEX_SHA,rows=sha(dest),policy=policy,scope='All 72 known and 90 unseen canonical sensor observations, blind CUDA IEEE FP32',means={g:camera_mean(rows,g) for g in ['known','unseen']})
    (out/'camera-panels.json').write_text(json.dumps(result,indent=2)+'\n');print(tag,result['means'],flush=True)

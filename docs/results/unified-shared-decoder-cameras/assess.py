from pathlib import Path
import json,sys,time,gzip
import torch,numpy as np
from fixed_qualitative import sha
from evaluate_packed_research import CANONICAL,INDEX_SHA,_primary_batch
from demosaic.unified_inference import load_unified
from demosaic.precision import ieee_fp32
from demosaic.restore import load_mode
from demosaic.release_models import checkpoint_path,mode_digest
from collections import defaultdict
root=Path('docs/results');wd=Path(__file__).resolve().parent;assert sha(CANONICAL)==INDEX_SHA
records=[v for v in json.loads(CANONICAL.read_text())['records'] if v['stage'] in ('known','unseen')]
for r in records:assert sha(Path(r['arrays']['path']))==r['arrays']['sha256']
for tag in sys.argv[1:]:
 dest=wd/(tag+'.json')
 if dest.exists():continue
 if tag=='quality':
    ck=checkpoint_path('quality');digest=mode_digest('quality');model=load_mode('quality',ck,digest)[0]
 else:
    if tag=='physical-camera-19000':
     ck=wd.parent/'physical-camera-remote/ema-019000.safetensors';digest=sha(ck)
    else:
     while not (root/tag/'checkpoint.json').exists():time.sleep(4)
     c=json.loads((root/tag/'checkpoint.json').read_text());ck=Path(c['archive']);digest=c['checkpoint_sha256']
    model=load_unified(ck,digest)[0]
 with torch.inference_mode(),ieee_fp32():
    rows=[row for rec in records for row in _primary_batch(model,rec)]
 groups=defaultdict(list)
 for x in rows:groups[x['stage']].append(x['metrics']['sensor_psnr'])
 assert {k:len(v) for k,v in groups.items()}==dict(known=72,unseen=90)
 means={k:np.mean(v) for k,v in groups.items()};print(tag,means,flush=True)
 dest.write_text(json.dumps(dict(rows=rows,means=means,binding=dict(checkpoint=digest,canonical=INDEX_SHA,implementation=sha(Path('src/demosaic/unified_inference.py')),program=sha(Path(__file__)),precision='CUDA IEEE FP32',device=torch.cuda.get_device_name())),indent=2)+'\n')
 del model

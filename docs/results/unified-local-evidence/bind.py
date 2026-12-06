from pathlib import Path
import json,hashlib,shutil
from safetensors.torch import save_file
import torch
d=Path(__file__).resolve().parent;arc=Path('/mnt/external/demosaic/unified-spatial-optics-20261206/local-evidence');arc.mkdir(exist_ok=True)
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,j):p.write_text(json.dumps(j,indent=2)+'\n')
t=read(d/'fit.json');st=torch.load(d/'state.pt',weights_only=True,map_location='cpu');assert t['state']==sha(d/'state.pt') and t['step']==st['step']==384 and t['binding']==st['binding']
assert t['binding']['conditioning']==sha(d/'conditioning.py') and t['binding']['source']==sha(d/'source.tar.xz')
parent=read(Path('docs/results/circular-pupil-576/checkpoint.json'));assert parent['checkpoint_sha256']==t['binding']['checkpoint']
for file in ['source.tar.xz','state.pt','replay.py','fit.json','bench.json','conditioning.py','fit.py','null.py','nulls.json']:
 if not (arc/file).exists():shutil.copyfile(d/file,arc/file)
 assert sha(arc/file)==sha(d/file)
for i,name in [(3,'exposure-conditioned-384'),(7,'green-evidence-384')]:
 dest=Path('docs/results')/name;dest.mkdir(exist_ok=True);w=arc/(name+'.safetensors')
 meta=dict(architecture='CameraStemGAT',step='384',weights='EMA of measured camera conditioning',parent=parent['checkpoint_sha256'],conditioning=sha(d/'conditioning.py'),runner=sha(d/'replay.py'),state_sha256=t['state'])
 if not w.is_file():save_file(dict(table=st['ema'][i],scale=st['scale']),str(w),metadata=meta)
 write(dest/'checkpoint.json',dict(archive=str(w),optimizer_archive=str(arc/'state.pt'),optimizer_sha256=t['state'],parent_archive=parent['archive'],checkpoint_sha256=sha(w),metadata=meta,training_source_sha256=t['binding']['source'],replay_sha256=meta['runner']))
 write(dest/'training.json',dict(t,experiment=name,arm=i,weights=meta['weights'],checkpoint_sha256=sha(w),timing_scope='Joint alternating fit of two paired sets of weights',parent_ema_sha256=meta['parent']))
print('Archived the two fitted tables and parent')

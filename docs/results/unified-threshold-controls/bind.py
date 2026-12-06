from pathlib import Path
import json,shutil,hashlib,torch
from safetensors.torch import save_file
d=Path(__file__).parent
arc=Path('/mnt/external/demosaic/unified-spatial-optics-20261206/noise-thresholds');arc.mkdir(exist_ok=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(f):return json.loads(f.read_bytes())
def write(f,v):f.write_text(json.dumps(v,indent=2)+'\n')
r=read(d/'fit.json');s=torch.load(d/'state.pt',map_location='cpu',weights_only=True);assert r['state']==sha(d/'state.pt') and s['step']==r['step']==480 and s['binding']==r['binding']
parent=read(Path('docs/results/circular-pupil-576/checkpoint.json'))
assert parent['checkpoint_sha256']==r['binding']['parent']
for x in ['fit.py','fit.json','source.tar.xz','state.pt','replay.py']:
    shutil.copyfile(d/x,arc/x)
    assert sha(d/x)==sha(arc/x)
for k,label in [(1,'constant-threshold-480'),(3,'noise-threshold-480')]:
    dest=Path('docs/results')/label;dest.mkdir(exist_ok=True)
    w=arc/(label+'.safetensors')
    meta=dict(architecture='CameraStemGAT',weights='EMA of internal activation thresholds',step='480',threshold_parent=parent['checkpoint_sha256'],runner=sha(d/'replay.py'),state_sha256=r['state'])
    if not w.exists():save_file(dict(table=s['avg'][k].clone(),scale=s['scale'].clone()),w,metadata=meta)
    write(dest/'checkpoint.json',dict(archive=str(w),optimizer_archive=str(arc/'state.pt'),optimizer_sha256=r['state'],parent_archive=parent['archive'],checkpoint_sha256=sha(w),metadata=meta,training_source_sha256=r['source_sha256'],training_program_sha256=sha(d/'fit.py'),replay_sha256=sha(d/'replay.py')))
    write(dest/'training.json',dict(r,experiment=label,arm=k,examples=r['examples_per_arm'],weights=meta['weights'],checkpoint_sha256=sha(w),timing_scope='Joint alternating measurement for both threshold fits on the identical draws',parent_ema_sha256=parent['checkpoint_sha256'],optimizer_archive=str(arc/'state.pt')))
print('bound two composed pilots')

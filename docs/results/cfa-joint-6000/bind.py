"""Collect immutable training states and score the signed-GAT CFA continuation."""
from pathlib import Path
import hashlib,io,os,tarfile,subprocess,json,sys,shutil,time
from safetensors import safe_open
import torch
d=Path(__file__).resolve().parent
data=d.parent/'cfa-joint-remote'
arc=Path('/mnt/external/demosaic/unified-spatial-optics-20261206/cfa-joint-6000')
arc.mkdir(parents=True,exist_ok=True)
out=Path('docs/results/cfa-joint-6000')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def cp(p,dst):
    if not dst.exists():
        tmp=dst.with_suffix('.archiving');shutil.copyfile(p,tmp);tmp.replace(dst)
    assert sha(p)==sha(dst)
def write(path,obj):
    tmp=path.with_suffix('.binding');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
def load(path):return json.loads(path.read_bytes())
def dev(weight,step):
    path=d/f'dev-{step:06}.json'
    if not path.exists():
        with path.with_suffix('.log').open('a') as f:
            subprocess.Popen(['/usr/bin/python3','.cache/unified-v10/review-gpu-slot.py',sys.executable,'scripts/monitor_native_sensor.py',str(weight),str(path)],stdout=f,stderr=subprocess.STDOUT)
parent=load(Path('docs/results/circular-pupil-576/checkpoint.json'))
args=load(d/'args.json');assert args[args.index('--initial-decoder-sha256')+1]==parent['checkpoint_sha256']
archive=d/'source.tar.xz'
assert sha(archive)=='13becaf3fb68c3cdb3f985ebeedb127a39068ee25b4a589be238e8e6581ca27b'
dev(Path(parent['archive']),0)
for step in range(500,6001,500):
    k=f'{step:06}';receipt=data/(k+'.json')
    while not receipt.is_file():time.sleep(8)
    cert=load(receipt);t=cert['training'];assert t['step']==step
    ck=data/('ema-'+k+'.safetensors');state=data/('state-'+k+'.pt')
    assert sha(ck)==t['checkpoint_sha256']==cert['files']['ema']['sha256']
    assert sha(state)==cert['files']['state']['sha256']
    st=torch.load(state,mmap=True,map_location='cpu',weights_only=True)
    assert st['step']==step and st['opt']['state'];del st
    for file in [receipt,ck,state,data/(k+'.jsonl')]:cp(file,arc/file.name)
    print('archived',step,flush=True)
    if step in (500,1500,3000,4500,6000):dev(arc/ck.name,step)
out.mkdir(exist_ok=True); source=out/'training-source.tar.xz'
with tarfile.open(archive) as ar, tarfile.open(source,'w:xz') as small:
    found=set()
    for path in ar:
        name=Path(path.name).name
        if name in t['binding']['sources']:
            content=ar.extractfile(path).read()
            if hashlib.sha256(content).hexdigest()!=t['binding']['sources'][name]:continue
            assert name not in found
            entry=tarfile.TarInfo(name);entry.size=len(content);small.addfile(entry,io.BytesIO(content));found.add(name)
    assert found==set(t['binding']['sources'])
with safe_open(ck,'pt') as f:metadata=f.metadata()
run=dict(t,experiment='cfa-joint-6000',examples=sum(t['counts'].values()),weights='EMA in FP16',parent_ema_sha256=parent['checkpoint_sha256'],fork_updates=step,fork_seconds=t['seconds'],training_device='NVIDIA L4',training_receipt_sha256=sha(receipt),hardware_segments=[dict(device='NVIDIA L4',updates=step,examples=sum(t['counts'].values()),seconds=t['seconds'])])
assert run['examples']==step*16 and metadata['weights']=='EMA' and int(metadata['step'])==step
write(out/'training.json',run)
for file in ['args.json','start.py','worker.py','pub.py','retrieve.py','bind.py','first-status.log','retry-status.log']:cp(d/file,out/file)
cp(archive,out/'complete-training-source.tar.xz')
write(out/'checkpoint.json',dict(archive=str(arc/ck.name),optimizer_archive=str(arc/state.name),optimizer_sha256=sha(state),checkpoint_sha256=sha(ck),checkpoint_bytes=ck.stat().st_size,metadata=metadata,training_source_sha256=sha(source),complete_source_sha256=sha(archive),training_receipt_sha256=sha(out/'training.json'),original_receipt=str(arc/receipt.name),parent=parent['checkpoint_sha256']))
print('verified endpoint',flush=True)

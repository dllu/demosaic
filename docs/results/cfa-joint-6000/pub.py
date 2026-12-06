"""Snapshot completed atomic training writes; expose small checksum-bound chunks to the host."""
import hashlib,json,os,time
from pathlib import Path
import torch
root=Path('/content/v10/.cache/unified-v10/cfa-joint')
dest=Path('/content/cfa-joint-checkpoints');dest.mkdir(exist_ok=True)
while True:
 for ack in dest.glob('*.ack'):
  key=ack.stem
  if (dest/(key+'.json')).exists():
   for label in ('ema','state'):
    for part in dest.glob(key+'.'+label+'.*'):part.unlink()
   ack.unlink()
 rec_file=root/'training.json'
 if not rec_file.exists():time.sleep(2);continue
 rec=json.loads(rec_file.read_text());step=rec['step'];key=f'{step:06d}'
 if (dest/(key+'.json')).exists():time.sleep(2);continue
 weight=root/f'ema-{key}.safetensors'
 tmp=dest/(key+'.state.tmp')
 if tmp.exists():tmp.unlink()
 os.link(root/'state.pt',tmp)
 state=torch.load(tmp,mmap=True,map_location='cpu',weights_only=True)
 match=state['step']==step
 del state
 if not match:tmp.unlink();time.sleep(2);continue
 files={'ema':weight,'state':tmp}
 index={}
 for label,file in files.items():
  h=hashlib.sha256();parts=[]
  with file.open('rb') as stream:
   while buf:=stream.read(8<<20):
    name=f'{key}.{label}.{len(parts):03d}';piece=dest/name;piece.write_bytes(buf)
    h.update(buf);parts.append({'name':name,'sha256':hashlib.sha256(buf).hexdigest()})
  index[label]={'sha256':h.hexdigest(),'bytes':file.stat().st_size,'parts':parts}
 if index['ema']['sha256']!=rec['checkpoint_sha256']:raise RuntimeError('EMA changed')
 data=dict(training=rec,files=index)
 pending=dest/(key+'.tmp');pending.write_text(json.dumps(data));pending.replace(dest/(key+'.json'));tmp.unlink()
 print('published',step,flush=True)
 if step>=6000:break

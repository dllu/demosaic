import hashlib,json,os,subprocess,time,concurrent.futures,tempfile
from pathlib import Path
r=Path('.cache/unified-v10/cfa-joint-remote');r.mkdir(exist_ok=True)
session='unified-sensor-v10'
def download(remote,local,retries=4):
 for attempt in range(retries):
  try:
   result=subprocess.run(['colab','download','-s',session,remote,str(local)],capture_output=True,timeout=170)
   if result.returncode==0:return True
  except subprocess.TimeoutExpired:pass
  if attempt+1<retries:time.sleep(2+attempt)
 return False
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch_index(step):
 key=f'{step:06d}'
 if (r/(key+'.json')).exists():return
 with tempfile.TemporaryDirectory(dir=r) as d:
  d=Path(d);index=d/'index'
  while not download('/content/cfa-joint-checkpoints/'+key+'.json',index,1):time.sleep(20)
  meta=json.loads(index.read_text())
  for label,info in meta['files'].items():
   def part(p):
    f=d/p['name']
    if not download('/content/cfa-joint-checkpoints/'+p['name'],f) or sha(f)!=p['sha256']:raise ValueError(p['name'])
   with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(part,info['parts']))
   dst=r/(f'ema-{key}.safetensors' if label=='ema' else f'state-{key}.pt')
   tmp=dst.with_suffix('.tmp')
   with tmp.open('wb') as out:
    for p in info['parts']:
     file=d/p['name'];out.write(file.read_bytes());file.unlink()
   if sha(tmp)!=info['sha256'] or tmp.stat().st_size!=info['bytes']:raise ValueError(label)
   os.replace(tmp,dst)
  if not download('/content/cfa-joint.log',r/(key+'.jsonl')):raise RuntimeError('logs')
  os.replace(index,r/(key+'.json'))
  ack=d/(key+'.ack');ack.write_text(meta['files']['state']['sha256'])
  subprocess.run(['colab','upload','-s',session,str(ack),'/content/cfa-joint-checkpoints/'+ack.name],capture_output=True,timeout=80)
  print('verified',step,meta['files']['ema']['sha256'],flush=True)

for step in range(500,6001,500):
 while True:
  try:fetch_index(step);break
  except Exception as error:print(step,str(error)[:200],flush=True);time.sleep(12)

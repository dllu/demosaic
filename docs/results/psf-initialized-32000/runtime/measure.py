"""Bracket student exports with independently verified parent and Quality on identical RAWs."""
from pathlib import Path
import json,hashlib,gzip,subprocess,time,fcntl,sys,shutil
from fixed_qualitative import REGISTRY,sha
d=Path(__file__).resolve().parent;r=d.parent;parent=r/'pupil-engine';root=Path('docs/results')
tag='psf-initialized-32000';base='circular-pupil-576';dst=root/tag/'runtime'
cfg=json.loads(REGISTRY.read_bytes())
while not (d/'engine1024/benchmark.json').exists():time.sleep(5)
dst.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_bytes())
def wait_idle():
 while active():time.sleep(3)
def active():
 raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
 relevant=set()
 for pid in raw.split():
  if not pid.isdigit():continue
  try:cwd=(Path('/proc')/pid/'cwd').readlink()
  except (FileNotFoundError, ProcessLookupError, PermissionError):continue
  if cwd==Path.cwd():relevant.add(int(pid))
 return relevant
jobs={}
for n,e in [(tag,d/'engine1024'),(base,parent/'official1024')]:
 ck=read(root/n/'checkpoint.json');w=Path(ck['archive']);b=read(e/'benchmark.json');assert sha(w)==ck['checkpoint_sha256']==b['checkpoint'] and sha(e/'hidden.plan')==b['engine_sha256']
 jobs[n]=(str(w),str(e),ck['checkpoint_sha256'])
if not (d/'engine1024/graph.json').is_file():raise RuntimeError('Missing source-bound graph')
arc=Path(jobs[tag][0]).parent/'engine1024-GB10';arc.mkdir(exist_ok=True)
for n in ['benchmark.json','hidden.onnx','hidden.plan','graph.json']:
 source=d/'engine1024'/n;f=arc/n
 if not f.exists():shutil.copyfile(source,f)
 assert sha(source)==sha(f)
 if n.endswith('.json'):shutil.copyfile(source,dst/n)
def trial(scope,mode,i):
 key=f'{scope}-{i}-{mode}';file=d/(key+'.tiff');log=d/(key+'.log');s=cfg['scenes']['cab' if scope=='full'else'plaque'];src=cfg['sources'][s['input']]
 assert sha(Path(src['path']))==src['sha256']
 cmd=['.venv/bin/demosaic','infer',src['path'],str(file),'--mode','quality' if mode=='quality'else'unified']
 if mode!='quality':cmd+=['--checkpoint',jobs[mode][0],'--unified-engine-dir',jobs[mode][1]]
 if scope=='plaque':cmd+=['--roi',*map(str,s['regions']['celebration']['sensor_xywh'])]
 for _ in range(8):
  wait_idle();clock=time.monotonic()
  with log.open('w') as f:p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
  seen=set()
  while p.poll() is None:seen|=active()-{p.pid};time.sleep(.45)
  sec=time.monotonic()-clock;assert p.returncode==0,log
  if not seen:break
 else:raise RuntimeError('Independent processes repeatedly overlap timing')
 meta=read(file.with_suffix('.json'));assert meta['checkpoint_sha256']==('9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09' if mode=='quality' else jobs[mode][2])
 if mode!='quality':assert meta['unified_neural_engine']['tiles']==meta['tiles']
 print(key,meta['end_to_end_seconds'],flush=True);return dict(scope=scope,mode=mode,trial=i,end_to_end=meta['end_to_end_seconds'],wall_s=sec,tiff=sha(file),source=src['sha256'],receipt=meta,cmd=cmd)
# The existing three-policy tile-size trial owns the GPU timing slot first.
while not (root/base/'runtime/tile1280.json').exists():time.sleep(6)
with (r/'review-slots/queue.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);results=[trial(scope,mode,i)for scope in ['plaque','full']for i,mode in enumerate(['quality',base,tag,tag,base,'quality'])]
for scope in ('full','plaque'):
 for mode in ('quality',base,tag):assert len(set(z['tiff']for z in results if z['mode']==mode and z['scope']==scope))==1
p=dst/'timings.json.gz';p.write_bytes(gzip.compress(json.dumps(results).encode(),mtime=0));shutil.copyfile(Path(__file__),dst/'measure.py')
(dst/'summary.json').write_text(json.dumps(dict(checkpoint=jobs[tag][2],parent=jobs[base][2],archive=str(arc),engine=sha(arc/'hidden.plan'),onnx=sha(arc/'hidden.onnx'),trials=sha(p),driver=sha(Path(__file__)),results={sc:{mode:[z['end_to_end']for z in results if z['scope']==sc and z['mode']==mode]for mode in ['quality',base,tag]}for sc in ('full','plaque')}),indent=2)+'\n')

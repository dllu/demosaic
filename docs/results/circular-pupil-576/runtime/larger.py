from pathlib import Path
import json,hashlib,sys,subprocess,time,fcntl,os,gzip
from fixed_qualitative import sha,REGISTRY
d=Path(__file__).resolve().parent;r=d.parent;out=Path('docs/results/circular-pupil-576/runtime');ck=json.loads((out.parent/'checkpoint.json').read_bytes());engine=d/'tile1280';ref=d/'official1024';cfg=json.loads(REGISTRY.read_bytes())
while not (out/'indexed-overlap.json').exists():time.sleep(4)
# Building and parity testing does not produce a wall-clock performance result.
with (d/'large-build.log').open('w') as log:
 subprocess.run([sys.executable,'scripts/benchmark_naf_engine.py',str(engine),'--tile','1280','--checkpoint',ck['archive'],'--fp32-first-encoder'],stdout=log,stderr=subprocess.STDOUT,check=True)
def gpu_pids():
 z=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
 return {int(p) for p in z.split() if p.isdigit() and (Path('/proc')/p/'cwd').resolve()==Path.cwd()}
def run(scope,mode,n):
 key=f'large-{scope}-{n}-{mode}';s=cfg['scenes']['cab' if scope=='full' else 'plaque'];src=cfg['sources'][s['input']];assert sha(Path(src['path']))==src['sha256']
 file=d/(key+'.tiff');args=['.venv/bin/demosaic','infer',src['path'],str(file),'--mode','unified' if mode!='quality' else 'quality']
 if mode!='quality':args+=['--checkpoint',ck['archive'],'--unified-engine-dir',str(engine if mode=='1280' else ref)]
 if scope=='plaque':args+=['--roi',*map(str,s['regions']['celebration']['sensor_xywh'])]
 for retry in range(5):
  while gpu_pids():time.sleep(4)
  start=time.monotonic()
  with (d/(key+'.log')).open('w') as log:p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
  seen=set()
  while p.poll() is None:
   seen.update(gpu_pids()-{p.pid});time.sleep(.45)
  elapsed=time.monotonic()-start;assert p.returncode==0
  if not seen:break
 else:raise RuntimeError('GPU occupied during comparison')
 meta=json.loads(file.with_suffix('.json').read_bytes());assert meta['checkpoint_sha256']==(ck['checkpoint_sha256'] if mode!='quality' else '9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09')
 if mode!='quality':assert meta['unified_neural_engine']['tiles']==meta['tiles']
 print(key,meta['end_to_end_seconds'],flush=True)
 return dict(scope=scope,mode=mode,trial=n,observed_wall_s=elapsed,end_to_end=meta['end_to_end_seconds'],raw_source=src['sha256'],tiff=sha(file),file=str(file),receipt=meta,command=args)
# The small conditioning comparison already has the local training slot.
# It checkpoints every 24 updates. Give it uninterrupted time before timing the export.
while not (Path('docs/results/green-evidence-384/three-cameras.json')).exists() and not (r/'local-evidence'/('green-evidence-384-native.log')).exists():time.sleep(10)
with (r/'review-slots/queue.lock').open('a') as mutex:
 fcntl.flock(mutex,fcntl.LOCK_EX)
 results=[run(scope,mode,i) for scope in ['plaque','full'] for i,mode in enumerate(['quality','1024','1280','1280','1024','quality'])]
p=out/'tile1280-trials.json.gz';p.write_bytes(gzip.compress(json.dumps(results).encode(),mtime=0))
(out/'tile1280.json').write_text(json.dumps(dict(trials=sha(p),checkpoint=ck['checkpoint_sha256'],bench=sha(engine/'benchmark.json'),graph=sha(engine/'graph.json'),driver=sha(Path(__file__)),means={scope:{n:[z['end_to_end'] for z in results if z['scope']==scope and z['mode']==n]for n in ['quality','1024','1280']} for scope in ['full','plaque']}),indent=2)+'\n')

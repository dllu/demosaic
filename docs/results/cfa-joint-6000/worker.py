from pathlib import Path
import hashlib,json,subprocess,os,sys,time
r=Path('/content/v10-cfa-joint');base=Path('/content/v10');dest=base/'.cache/unified-v10';name='cfa-joint'
args=json.loads((r/'args.json').read_text())
env=dict(os.environ,PYTHONPATH=f'{r}/src:{r}/scripts:/content/spectral-deps',HF_HOME=str(base/'.cache/huggingface'),HF_HUB_OFFLINE='1',DEMOSAIC_MODEL_DIR=str(base/'.cache/share-cleanup/empty-model-cache'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1')
def run(label,extra):
 with (Path('/content')/(label+'.log')).open('a') as f:subprocess.run([sys.executable,'-u','scripts/train_unified_naf.py',str(dest/label),*args,*extra],cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert (dest/'online-camera/verified-arrays.json').exists()
assert sha(Path('/content/cfa-joint-parent.safetensors'))==args[args.index('--initial-decoder-sha256')+1]
bench=dest/(name+'-bench')/'benchmark.json'
if not bench.is_file():run(name+'-bench',['--benchmark','24'])
b=json.loads(bench.read_bytes());assert b['updates']==24 and b['binding']['crossed_cfa'] and b['binding']['circular_pupil']
print('L4 seconds/update',b['seconds']/24,'peak GB',b['peak_gb'],flush=True)
if not (dest/name/'ema-006000.safetensors').is_file():run(name,[])

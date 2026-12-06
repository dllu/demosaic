from pathlib import Path
import hashlib,json,os,sys,subprocess
d=Path(__file__).parent;m=json.loads((d/'manifest.json').read_bytes())
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
weights=[]
for k,digest in m['weights'].items():
 f=d/(k+'.safetensors');assert sha(f)==digest;weights.append(str(f))
src=Path(m['src']);trained=Path('/content/v10');env=dict(os.environ,PYTHONPATH=f'{src}/src:{src}/scripts:/content/validation-deps:/content/spectral-deps',HF_HOME='/content/v10/.cache/huggingface',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
for name,script,opts in [('crossing','audit_spectral_leakage.py',['--count','96','--seed','912773','--coupled','--junction']),('flat','audit_spectral_nulls.py',['--count','96']),('boundary','audit_spectral_leakage.py',['--count','96','--seed','812019','--coupled'])]:
 result=d/(name+'.json');program=src/'scripts'/script;assert sha(program)==m['programs'][script]
 if not result.is_file():
  with (d/(name+'.log')).open('a') as f:subprocess.run([sys.executable,'-u',str(program),str(result),*weights,*opts],env=env,cwd=trained,stdout=f,stderr=subprocess.STDOUT,check=True)
 assert (d/(name+'.png')).is_file()
bind=dict(manifest=sha(d/'manifest.json'),program=sha(Path(__file__)),device=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip(),files={p.name:sha(p) for x in ('crossing','flat','boundary') for p in (d/(x+'.json'),d/(x+'.png'))})
tmp=d/'done.tmp';tmp.write_text(json.dumps(bind));tmp.replace(d/'done.json')

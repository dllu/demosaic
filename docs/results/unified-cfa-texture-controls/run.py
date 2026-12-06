from pathlib import Path
import hashlib,json,sys,subprocess,time,shutil,importlib.util
d=Path(__file__).resolve().parent;r=d.parent
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
names=sys.argv[1:];weights={n:read(Path('docs/results')/n/'checkpoint.json') for n in names}
session='unified-linear-spectrum';spec=importlib.util.spec_from_file_location('bridge',r/'cloud-send.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.session=session
source=sha(r/'stage-canonical/evaluator.tar.gz');programs={n:sha(Path('scripts')/n) for n in ('audit_spectral_leakage.py','audit_spectral_nulls.py')}
manifest=dict(weights={n:v['checkpoint_sha256'] for n,v in weights.items()},programs=programs,source=source,src='/content/unified-canonical-v49-'+source[:12]+'/src-tree');p=d/'manifest.json';p.write_text(json.dumps(manifest,indent=2)+'\n')
remote='/content/matched-radiance-guards-'+sha(p)[:12];prep=d/'prep.py';prep.write_text(f"from pathlib import Path\nPath({remote!r}).mkdir(exist_ok=True)");m.call('exec','-s',session,'-f',str(prep))
for n,v in weights.items():m.upload(v['archive'],remote+'/'+n+'.safetensors')
for n in ['worker.py','manifest.json']:m.upload(d/n,remote+'/'+n)
start=d/'start.py';start.write_text(f"""from pathlib import Path
import sys,subprocess
p=Path({remote!r});pid=p/'pid'
def live():
 if not pid.is_file():return False
 f=Path('/proc')/pid.read_text()/'stat';return f.exists() and f.read_text().split(') ',1)[1][0]!='Z'
if not live() and not (p/'done.json').is_file():
 with (p/'worker.log').open('a') as log:c=subprocess.Popen([sys.executable,'-u',str(p/'worker.py')],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);pid.write_text(str(c.pid))
print(pid.read_text())
""");print(m.call('exec','-s',session,'-f',str(start)),flush=True)
while True:
 resp=subprocess.run(['colab','download','-s',session,remote+'/done.json',str(d/'done.json')],capture_output=True,timeout=60)
 if not resp.returncode:break
 time.sleep(15)
rec=read(d/'done.json');assert rec['manifest']==sha(p) and rec['program']==sha(d/'worker.py');out=Path('docs/results/unified-cfa-texture-controls');out.mkdir(exist_ok=True)
for n,h in rec['files'].items():
 m.call('download','-s',session,remote+'/'+n,str(d/n));assert sha(d/n)==h;shutil.copyfile(d/n,out/n)
for n in ['manifest.json','worker.py','run.py','done.json']:shutil.copyfile(d/n,out/n)

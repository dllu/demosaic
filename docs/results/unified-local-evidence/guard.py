from pathlib import Path
import hashlib,json,subprocess,sys
d=Path(__file__).resolve().parent;out=Path('docs/results/unified-local-evidence');out.mkdir(exist_ok=True);tags=['circular-pupil-576','exposure-conditioned-384','green-evidence-384'];paths=[];weights={}
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
for tag in tags:
 c=json.loads((Path('docs/results')/tag/'checkpoint.json').read_bytes());dest=Path(c['archive']);assert sha(dest)==c['checkpoint_sha256'];weights[tag]=sha(dest)
 p=d/(tag+'.safetensors')
 if not p.exists():p.symlink_to(dest)
 paths.append(p)
for name,script,args in [('flat','audit_spectral_nulls',['--count','96']),('crossing','audit_spectral_leakage',['--seed','912773','--count','96','--coupled','--junction'])]:
 p=out/(name+'.json')
 if not p.exists():
  with (d/(name+'-guard.log')).open('a') as log:subprocess.run([sys.executable,str(d/'replay.py'),'scripts/'+script+'.py',str(p),*map(str,paths),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
 assert all(v in p.read_text() for v in weights.values())
(out/'artifact-checks.json').write_text(json.dumps(dict(weights=weights,program=sha(Path(__file__)),observations={k:sha(out/(k+'.json'))for k in ('flat','crossing')}),indent=2)+'\n')

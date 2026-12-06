"""Use identical detached observations for the two full model and their parent."""
from pathlib import Path
import json,time,sys,subprocess,os
from fixed_qualitative import sha
d=Path(__file__).resolve().parent;r=d.parent;root=Path('docs/results');tags=['circular-pupil-576','channel-student-512','cfa-joint-6000']
def run(key,args,target):
 if target.exists():return
 with (d/(key+'.log')).open('a') as log:subprocess.run([sys.executable,*map(str,args)],stdout=log,stderr=subprocess.STDOUT,check=True)
 assert target.exists(),target
for tag in tags[1:]:
 out=root/tag
 while not (out/'checkpoint.json').exists():time.sleep(6)
 run(tag+'-calibrated',[r/'shared-plaque/report.py',tag],out/'calibrated-plaque-camera.json')
 run(tag+'-curves',[r/'shared-plaque/plot.py',tag],out/'calibrated-star-row.json')
out=root/'unified-compact-readout-controls';out.mkdir(exist_ok=True);weights=[]
for tag in tags:
 ck=json.loads((root/tag/'checkpoint.json').read_bytes());w=Path(ck['archive']);assert sha(w)==ck['checkpoint_sha256']
 link=d/(tag+'.safetensors')
 if not link.exists():link.symlink_to(w)
 assert sha(link)==ck['checkpoint_sha256'];weights.append(link)
for name,script,args in [('crossing','audit_spectral_leakage',['--seed','912773','--count','96','--coupled','--junction']),('boundary','audit_spectral_leakage',['--seed','812019','--count','96','--coupled']),('flat','audit_spectral_nulls',['--count','96']),('highlight','evaluate_ca_headroom',[])]:
 dest=out/(name+'.json');run(name,['scripts/'+script+'.py',dest,*weights,*args],dest)
 for t,w in zip(tags,weights):assert sha(w) in dest.read_text()
manifest=dict(program=sha(Path(__file__)),models={t:sha(w) for t,w in zip(tags,weights)},receipts={k:sha(out/(k+'.json'))for k in ('flat','boundary','crossing','highlight')});(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

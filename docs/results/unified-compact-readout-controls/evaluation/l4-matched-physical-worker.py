from pathlib import Path
import hashlib,json,os,sys,subprocess,time
d=Path(__file__).resolve().parent; name=sys.argv[1];weight=Path(sys.argv[2]);ck=sys.argv[3];src=Path(sys.argv[4]);evidence=Path('/content/v10/.cache/unified-v10/snr-input');out=d/name;out.mkdir(exist_ok=True);driver=src/'scripts/confirm_spectral_snr.py';root=Path('/content/v10')
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert sha(weight)==ck and sha(driver)==sys.argv[5]
env=dict(os.environ,PYTHONPATH=f'{src}/src:{src}/scripts:/content/validation-deps:/content/spectral-deps',HF_HOME='/content/v10/.cache/huggingface',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
cmd=[sys.executable,'-u',str(driver),'evaluate',str(evidence/'plan.json'),str(evidence/'bank.npz'),str(weight),str(out/'reference-white.json'),'--target-domains',str(out/'target-domains.json')]
while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))<5000:time.sleep(3)
with (out/'rows.log').open('a') as log:subprocess.run(cmd,env=env,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
modelref=json.loads((out/'reference-white.json').read_bytes());assert modelref['device']==subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip();j=json.loads((out/'target-domains.json').read_bytes());assert len(j['rows'])==1536 and j['checkpoint_sha256']==ck and j['canonical_sha256']==sha(out/'reference-white.json')
files=[driver,src/'scripts/repeat_radiance_targets.py',evidence/'plan.json',evidence/'bank.npz',out/'target-domains.json',out/'reference-white.json',Path(__file__)]
tmp=out/'ready.tmp';tmp.write_text(json.dumps(dict(weight=ck,device=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip(),files={p.name:sha(p) for p in files})));tmp.replace(out/'ready.json')

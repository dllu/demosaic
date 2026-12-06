from pathlib import Path
import hashlib,os,subprocess,sys,time,json,tarfile
root=Path(__file__).parent;tag,fname,digest,code,step=sys.argv[1:];d=root/tag;base=Path('/home/dllu/proj/demosaic');src=root/'src-tree'
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert sha(root/'evaluator.tar.gz')==code and sha(root/fname)==digest
if not (src/'ready').exists():
 src.mkdir(exist_ok=True)
 with tarfile.open(root/'evaluator.tar.gz') as tar:tar.extractall(src,filter='data')
 (src/'src/demosaic/weights').symlink_to('/content/v10/src/demosaic/weights',target_is_directory=True);(src/'ready').write_text(code)
while not (Path('/content/validation-transfer')/'arrays-065.ok').exists():time.sleep(3)
while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<3300:time.sleep(4)
env=dict(os.environ,PYTHONPATH=f'{src}/src:{src}/scripts:/content/validation-deps:/content/spectral-deps',HF_HOME='/content/v10/.cache/huggingface',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
driver=src/'scripts/evaluate_direct_ca.py'
cmd=[sys.executable,'-u',str(driver),'primary',str(root/fname),str(d),'--unified','--step',step,'--primary-cache',str(d/'cache')]
with (d/'primary.log').open('a') as f:subprocess.run(cmd,cwd=base,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
j=json.loads((d/'primary.json').read_text());assert j['checkpoint']['sha256']==digest
meta=dict(device=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip(),source=code,panel='primary',checkpoint=digest,worker=sha(Path(__file__)),evaluator=sha(driver),counts=j['counts'],inputs=j['canonical_sha256'],precision=j['precision'])
tmp=d/'l4-primary-device.tmp';tmp.write_text(json.dumps(meta,indent=2)+'\n');tmp.replace(d/'l4-primary-device.json')

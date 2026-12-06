from pathlib import Path
import subprocess,sys,tarfile
r=Path('/content/v10-cfa-joint');r.mkdir(exist_ok=True)
import hashlib
assert hashlib.file_digest(Path('/content/cfa-joint-source.tar.xz').open('rb'),'sha256').hexdigest()=='13becaf3fb68c3cdb3f985ebeedb127a39068ee25b4a589be238e8e6581ca27b'
with tarfile.open('/content/cfa-joint-source.tar.xz') as f:f.extractall(r,filter='data')
for k in ('.cache','configs','src/demosaic/weights'):
 q=r/k
 if not q.exists():q.symlink_to(Path('/content/v10')/k,target_is_directory=True)
for role in ['cfa-joint-pub','cfa-joint-worker']:
 pid=Path('/content/'+role+'.pid')
 if pid.exists() and (stat:=Path('/proc',pid.read_text(),'stat')).is_file() and stat.read_text().split(') ',1)[1][0]!='Z':continue
 with open('/content/'+role+'.log','a') as f:p=subprocess.Popen([sys.executable,'-u','/content/'+role+'.py'],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 pid.write_text(str(p.pid));print(role,p.pid,flush=True)

from pathlib import Path
import tarfile
d=Path(__file__).resolve().parent;orig=d.parent/'texture-transfer/source.tar.xz'
with tarfile.open(d/'source.tar.xz','w:xz') as target,tarfile.open(orig) as old:
 for m in old:
  if m.isfile():
   f=Path(m.name)
   if m.name in ('src/demosaic/spectral_ca.py','src/demosaic/spectral_overlap.py'):target.add(f,arcname=m.name)
   else:target.addfile(m,old.extractfile(m))
 for p in [d/'fit.py',d/'conditioning.py',Path(__file__)]:target.add(p,arcname='local-evidence/'+p.name)
with tarfile.open(d/'source.tar.xz') as arc:
 for m in arc:
  if m.isfile() and m.name.startswith('src/'):arc.extract(m,d/'frozen',filter='data')

from pathlib import Path
import json,sys,subprocess,hashlib,os,time
d=Path(__file__).resolve().parent
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
manifest=json.loads((d/'inputs.json').read_bytes());bank=Path('/content/v10/.cache/unified-v10/snr-input');qr=Path(manifest['quality_reference'])
assert sha(qr)==manifest['quality_reference_sha256']
for name in manifest['order']:
    out=d/name
    if (out/'ready.json').exists():continue
    out.mkdir(exist_ok=True);rec=manifest['models'][name];root=Path(rec['root']);src=root/'tree';pilot=name.endswith('-384')
    program=src/'scripts/confirm_spectral_snr.py';assert sha(program)==manifest['evaluator'];w=root/(name+'.safetensors' if pilot else 'student.safetensors')
    assert sha(w)==rec['sha256']
    args=[sys.executable,'-u']
    if pilot:args.append(str(root/'replay.py'))
    args+=list(map(str,[program,'evaluate',bank/'plan.json',bank/'bank.npz',w,out/'confirm-snr.json','--quality-reference',qr,'--target-domains',out/'target-domains.json']))
    env=dict(os.environ,PYTHONPATH=f'{root}:{src}/src:{src}/scripts:/content/validation-deps:/content/spectral-deps',HF_HOME='/content/v10/.cache/huggingface',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',DEMOSAIC_MODEL_DIR='/content/v10/.cache/share-cleanup/empty-model-cache')
    with (out/'rows.log').open('a')as f:subprocess.run(args,cwd=(root/'work' if pilot else Path('/home/dllu/proj/demosaic')),env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    domain=json.loads((out/'target-domains.json').read_bytes());q=json.loads((out/'confirm-snr.json').read_bytes());assert domain['checkpoint_sha256']==q['checkpoint_sha256']==sha(w) and len(domain['rows'])==1536 and q['sources']==512
    assert domain['canonical_sha256']==sha(out/'confirm-snr.json')
    m={'checkpoint':sha(w),'device':q['device'],'torch':q['torch'],'evaluator':sha(program),'source_tree':sha(root/'source.tar.xz'),'worker':sha(Path(__file__)),'manifest':sha(d/'inputs.json'),'same_device_quality_reference':sha(qr),'confirm':sha(out/'confirm-snr.json'),'target_domains':sha(out/'target-domains.json')}
    temp=out/'ready.tmp';temp.write_text(json.dumps(m,indent=2)+'\n');temp.replace(out/'ready.json')

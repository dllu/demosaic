"""Confirm the retained channel projection and subsequent distillation on independent training-bank splits."""
from pathlib import Path
import json,time,sys
d=Path(__file__).resolve().parent;out=Path('docs/results/channel-student-512')
while not (out/'checkpoint.json').exists():time.sleep(5)
s=(d/'validate.py').read_text();s=s.replace("for row in fit['proposals']:\n p=d/(row['label']+'.safetensors');nets[row['label']]=load_unified(p,row['sha256'])[0].eval()", """ck=json.loads((out/'checkpoint.json').read_bytes());student=json.loads((d/'distill-fit.json').read_bytes())
p=d/(student['binding']['selection']+'.safetensors');nets['initialization']=load_unified(p,student['binding']['initial'])[0].eval();nets['student']=load_unified(ck['archive'],ck['checkpoint_sha256'])[0].eval()""")
s=s.replace("b,k,idx=ns['draw'](1008096+i,False)","b,k,idx=ns['draw'](1512816+i,True)").replace("p=d/'develop-rows.json.gz'","p=out/'heldout-rows.json.gz'").replace("(d/'develop.json')","(out/'heldout.json')").replace("{q['label']:q['sha256']for q in fit['proposals']}","{'parent':student['binding']['teacher'],'initialization':student['binding']['initial'],'student':ck['checkpoint_sha256']}").replace("('sensor_psnr','display_psnr','training_objective')","('sensor_psnr','display_psnr','training_objective','signed_transfer_bias','transfer_variance','repeat_db')")
p=d/'confirmation-run.py';p.write_text(s.replace("d=Path(__file__).resolve().parent","d=Path(__file__).resolve().parent;out=Path('docs/results/channel-student-512')"));exec(compile(p.read_text(),str(p),'exec'),{'__name__':'__main__','__file__':str(p)})

"""Compare BF16 forward-group sizes while preserving the original four-image draws and loss reductions."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from backbone_training_data import DOMAINS, StageOne
from benchmark_sensor_backbones import ROOT, digest
from train_native_backbone import compile_blocks, kernel_policy, objective
from demosaic.unified_inference import load_unified


def packed_forward(model, parts):
    def cat(key):
        return parts[0][key] if len(parts) == 1 else torch.cat([b[key] for b in parts], dim=0)

    cutoff = parts[0]["saturation_cutoff"]
    if isinstance(cutoff, torch.Tensor):
        cutoff = cat("saturation_cutoff")
    model.set_noise(cat("shot"), cat("read"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = model(cat("raw"), None, cat("colors"), cat("wb"), cat("matrix"), saturation_cutoff=cutoff, return_gat=True)
    losses = [objective(section, b) for section, b in zip(y.split(4), parts, strict=True)]
    return y, torch.stack(losses).sum()


def measure(model, batches, group):
    times = []
    for _ in range(4):
        outputs, losses = [], []
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for i in range(0, len(batches), group):
            parts = batches[i:i+group]
            y, loss = packed_forward(model, parts)
            loss = loss/len(batches)
            loss.backward()
            outputs.append(y.detach())
            losses.append(loss.detach())
        torch.cuda.synchronize()
        times.append(perf_counter()-start)
    grads = {n:p.grad.detach().cpu() for n,p in model.named_parameters() if p.grad is not None}
    return torch.cat(outputs).cpu(), grads, dict(warmed_seconds=times[1:], first_seconds=times[0], loss=torch.stack(losses).sum().item(), peak_gb=torch.cuda.max_memory_allocated()/1e9)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('output',type=Path)
    parser.add_argument('--step',type=int,default=150)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    ck=ROOT/args.run/f'{args.run}-{args.step:06d}.safetensors'
    sha=json.loads(ck.with_suffix('.json').read_text())['sha256']
    model=load_unified(ck,sha)[0].train()
    policy=kernel_policy(model.family)
    if policy['compiled']:
        compile_blocks(model,strict_casts=policy['strict_casts'],gated_only=policy['gated_only'],ffn_only=policy['ffn_only'])
    bank=StageOne()
    report=dict(checkpoint_sha256=sha, source_sha256=digest(__file__), trainer_sha256=digest('scripts/train_native_backbone.py'), kernel_policy=policy, device=torch.cuda.get_device_name(), torch=str(torch.__version__), training_sources=bank.sources, precision='BF16 neural forward and FP32 physics, effective batch of 16 for this paired timing; exactly the same four-image data and loss groups in each mode', cases={})
    for domain,side in [('photo',192),('paired',256),('photo',320)]:
        step=next(i for i in range(151,251) if DOMAINS[(i-1)%100]==domain)
        parts=[bank.batch(step,offset,4,side,32) for offset in range(0,16,4)]
        rows=[]
        for g in (1,2):
            y,j,m=measure(model,parts,g)
            m['forward_examples']=4*g
            if g==1:
                y0,j0,m0=y,j,m
            else:
                assert j0.keys()==j.keys()
                energy=sum(v.square().sum().item() for v in j0.values())
                ds=sum((v-j0[k]).square().sum().item() for k,v in j.items())
                m.update(output_rms_signed_gat=(y-y0).square().mean().sqrt().item(),relative_gradient_l2=(ds/energy)**0.5,relative_objective=abs(m['loss']/m0['loss']-1),speedup=median(m0['warmed_seconds'])/median(m['warmed_seconds']))
            rows.append(m)
            print(args.run,domain,side,m,flush=True)
        report['cases'][f'{domain}-{side}']=dict(step=step,rows=rows)
        tmp=args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(args.output)


if __name__=='__main__':
    main()

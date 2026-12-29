"""Engineering load/cache/online gate for exported Phase1 Top16 heads."""
import argparse
import json
import os
from pathlib import Path
import time
import torch
from .phase1_io import load_inference,atomic_json
from .phase1_training import CardLease
from .phase1_selection import Phase1Selector
from .top16_cache import digest


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    for name in ('checkpoint','target','draft','prompts','prompt-sha256','output','weights-audit'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--memory-norm',choices=['torch','native_rms'])
    args=parser.parse_args()
    import torch_npu  # noqa: F401
    from .engines.dspine import DSpineProposer,NATIVE_PROTOCOL
    from .engines.qwen35 import Qwen35Verifier
    from .engines.loop import OnlineLoop
    from .evaluation import prompt_rows,verifier_checks,code_identity
    if os.environ.get('ENGRAM_OCCUPANCY_SUPERVISED')!='1':raise ValueError('External occupancy supervisor is required')
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    rows=prompt_rows(args.prompts,args.prompt_sha256)
    if digest(args.draft)!='ac90f1df842ea66b23e4224f3e86624add547526f689ffe9e9c6b7a5937116b1':
        raise ValueError('Unexpected frozen draft')
    torch.set_num_threads(1);torch.npu.set_device(0)
    leases=[CardLease(i,True) for i in (0,1)]
    try:
        model,artifact=load_inference(args.checkpoint,'npu:0')
        print('HEAD_LOADED',artifact['sha256'],flush=True)
        proposer=DSpineProposer(args.draft,args.target,'npu:0',topk=16)
        print('DRAFT_LOADED',flush=True)
        verifier=Qwen35Verifier(args.target,proposer,'npu:1',recurrent_backend='npu_native')
        print('TARGET_LOADED',flush=True)
        def sync():
            for i in (0,1):torch.npu.synchronize(i)
        for lease in leases:lease.pause()
        loop=OnlineLoop(proposer,verifier,Phase1Selector(model,memory_norm=args.memory_norm),sync)
        records=[];checks=[]
        for index in (21,46):
            checks.append(dict(prompt_index=index,**verifier_checks(loop,rows[index])))
            native=loop.generate(rows[index],'native',64)
            unary=loop.generate(rows[index],'unary',64)
            for scale in (1.,.8):
                loop.selector=Phase1Selector(model,scale,memory_norm=args.memory_norm)
                result=loop.generate(rows[index],'engram',64)
                if result['y']!=native['y'] or unary['y']!=native['y']:
                    raise ValueError('Paired online outputs differ after cache verification')
                result.update(prompt_index=index,lambda_scale=scale)
                records.append(result)
                print('HEAD_ONLINE_PROBE',index,scale,result['mean_acceptance'],flush=True)
            records.extend([dict(native,prompt_index=index),dict(unary,prompt_index=index)])
        atomic_json(output/'certificate.json',dict(passed=True,scope='Two prompts cap64 engineering load/cache/paired output gate; not DEV64 quality',
                    checkpoint_sha256=artifact['sha256'],weights_audit_sha256=digest(args.weights_audit),
                    prompt_sha256=args.prompt_sha256,code=code_identity(),native_protocol=NATIVE_PROTOCOL,
                    memory_normalization=loop.selector.memory_norm,
                    verifier_protocol=verifier.protocol,checks=checks,records=records,completed=time.time()))
        print('PHASE1_ONLINE_ENGINEERING_PASS',flush=True)
    finally:
        for lease in leases:lease.resume()


if __name__=='__main__':main()

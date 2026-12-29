"""Checkpoint-free fresh-online engineering gate for the frozen A5 baseline."""
import argparse
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import torch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', required=True)
    parser.add_argument('--draft', required=True)
    parser.add_argument('--prompts', required=True)
    parser.add_argument('--prompt-sha256', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('engineering', 'formal'), default='engineering')
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--draft-device', type=int, default=0)
    parser.add_argument('--target-device', type=int, default=1)
    parser.add_argument('--certificate')
    parser.add_argument('--weights-audit', required=True)
    parser.add_argument('--keeper-root')
    args = parser.parse_args()
    import torch_npu  # noqa: F401
    from .evaluation import prompt_rows, verifier_checks, code_identity
    from .engines.dspine import DSpineProposer, NATIVE_PROTOCOL
    from .engines.qwen35 import Qwen35Verifier
    from .engines.loop import OnlineLoop

    if not 0 <= args.worker < args.workers <= 64 or args.draft_device == args.target_device:
        raise ValueError('Invalid worker partition or card allocation')
    audit_hash = hashlib.sha256(Path(args.weights_audit).read_bytes()).hexdigest()
    identity = dict(code=code_identity(), prompt_sha256=args.prompt_sha256, weights_audit_sha256=audit_hash)
    if args.mode == 'formal':
        cert = json.loads(Path(args.certificate).read_text()) if args.certificate else {}
        if not cert.get('passed') or any(cert.get(k) != v for k, v in identity.items()):
            raise ValueError('Formal baseline requires a certificate matching code, prompts and weights')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    rows = prompt_rows(args.prompts, args.prompt_sha256)
    torch.set_num_threads(1)
    torch.npu.set_device(args.draft_device)
    draft_hash = hashlib.file_digest(Path(args.draft).open('rb'), 'sha256').hexdigest()
    if draft_hash != 'ac90f1df842ea66b23e4224f3e86624add547526f689ffe9e9c6b7a5937116b1':
        raise ValueError('Unexpected frozen draft weights')
    print('LOADING_DRAFT', flush=True)
    proposer = DSpineProposer(args.draft, args.target, f'npu:{args.draft_device}', topk=16)
    print('LOADING_TARGET', flush=True)
    verifier = Qwen35Verifier(args.target, proposer, f'npu:{args.target_device}', recurrent_backend='npu_native')
    print('MODELS_READY', flush=True)

    def sync():
        torch.npu.synchronize(args.draft_device)
        torch.npu.synchronize(args.target_device)

    loop = OnlineLoop(proposer, verifier, None, sync)
    if args.keeper_root:
        if os.environ.get('ENGRAM_OCCUPANCY_SUPERVISED') != '1':
            raise ValueError('Occupancy handoff requires an external restoration supervisor')
        for device in (args.draft_device, args.target_device):
            record = json.loads((Path(args.keeper_root)/f'keeper-device-{device}.json').read_text())
            proc = Path(f"/proc/{record['pid']}")
            stat = (proc/'stat').read_text()
            if (record['job'] != os.environ.get('MA_JOB_NAME') or record['device'] != device
                    or stat[stat.rfind(')')+2:].split()[19] != record['start_ticks']):
                raise RuntimeError('Occupier ownership changed')
            os.kill(record['pid'], signal.SIGSTOP)
    devices = [torch.npu.get_device_name(i) for i in (args.draft_device, args.target_device)]
    if args.mode == 'formal':
        if cert.get('device_names') != devices or cert.get('verifier_protocol') != verifier.protocol:
            raise ValueError('Hardware or verifier differs from engineering certificate')
        indices = list(range(args.worker, len(rows), args.workers))
        for width in (8, 16):
            proposer.topk = width
            for method in ('native', 'unary'):
                loop.generate(rows[indices[0]], method, 16)
        records = []
        variants = [(8, 'native'), (16, 'native'), (8, 'unary'), (16, 'unary')]
        for index in indices:
            responses = []
            offset = index % 4
            for width, method in variants[offset:]+variants[:offset]:
                proposer.topk = width
                record = loop.generate(rows[index], method, 2048)
                record.update(topk=width, cap=2048, worker=args.worker)
                (output/f'prompt-{index}-k{width}-{method}.json').write_text(json.dumps(record))
                records.append(record)
                responses.append(record['y'])
                print('FORMAL_PROMPT_DONE', index, width, method, record['mean_acceptance'], flush=True)
            if any(response != responses[0] for response in responses):
                raise RuntimeError('Paired formal outputs differ')
        result = dict(complete=True, mode='fresh_online', cap=2048, worker=args.worker, workers=args.workers,
                      **identity, device_names=devices, verifier_protocol=verifier.protocol,
                      native_protocol=NATIVE_PROTOCOL, draft_sha256=draft_hash, stop_ids=sorted(verifier.stop),
                      records=records, completed=time.time())
        (output/'complete.json').write_text(json.dumps(result))
        return
    checks = []
    for index in (21, 46):
        print('CACHE_GATE', index, flush=True)
        cache = verifier_checks(loop, rows[index])
        responses = []
        for width in (8, 16):
            proposer.topk = width
            for method in ('native', 'unary'):
                result = loop.generate(rows[index], method, 64)
                result['topk'] = width
                (output/f'prompt-{index}-k{width}-{method}.json').write_text(json.dumps(result))
                responses.append(result['y'])
                print('ONLINE_PROBE', index, width, method, result['mean_acceptance'], flush=True)
        if any(r != responses[0] for r in responses):
            raise RuntimeError('Frozen-target output differs between native/unary or candidate widths')
        checks.append(dict(prompt_index=index, **cache, four_methods_outputs_equal=True))
    result = dict(passed=True, scope='Engineering cache and width checks; not DEV64 quality ranking',
                  **identity, native_protocol=NATIVE_PROTOCOL, verifier_protocol=verifier.protocol,
                  device_names=devices, draft_sha256=draft_hash, checks=checks, completed=time.time())
    (output/'certificate.json').write_text(json.dumps(result, indent=2))
    print('BASELINE_ENGINEERING_PASS', flush=True)


if __name__ == '__main__':
    main()

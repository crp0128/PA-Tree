"""Configured CPU/Ascend training; torchrun owns process and node launch."""
import json
import math
import os
import platform
import sys
import time
import uuid
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import checkpoints
from .data import Blocks
from .environment import load_environment, preflight
from .model import EngramHead, load_legacy_common
from .objectives import normalized_loss, terms
from .registry import source_identity
from .spec import canonical, load, model_signature, resolved_id, plan


def choose_device(name, local):
    if name == 'npu':
        import torch_npu  # noqa: F401
        torch.npu.set_device(local)
        return torch.device(f'npu:{local}')
    if name == 'cuda':
        torch.cuda.set_device(local)
        return torch.device(f'cuda:{local}')
    if name != 'cpu':
        raise ValueError('Device must be cpu, npu or cuda')
    return torch.device('cpu')


def write_json(path, value):
    # Every stage uses a new file. Existing SFS files may not support atomic replacement.
    with Path(path).open('x', encoding='utf-8') as out:
        out.write(canonical(value) + '\n')


def denominator_data(lengths, device):
    active = torch.arange(7, device=device)[None, :] < lengths[:, None]
    return torch.stack((active.sum(), (lengths > 0).sum(), (lengths - 1).clamp_min(0).sum(),
                        torch.zeros((), device=device, dtype=torch.int64))).float()


def train(config_path, environment_path, output, max_steps=0, log_every=100):
    config = load(config_path)
    if max_steps < 0 or log_every < 1:
        raise ValueError('Invalid step/log limit')
    env = load_environment(environment_path)
    dataset = preflight(config, env)
    source = source_identity(Path(__file__).resolve().parents[2])
    rank, local, world = (int(os.environ.get(k, default)) for k, default in
                           [('RANK', '0'), ('LOCAL_RANK', '0'), ('WORLD_SIZE', '1')])
    if world != config['training']['world_size']:
        raise ValueError('torchrun WORLD_SIZE differs from configured training.world_size')
    kind = env.get('device', 'npu' if config['runtime']['backend'] == 'ascend_npu' else 'cpu')
    if config['runtime']['backend'] == 'ascend_npu' and kind != 'npu':
        raise ValueError('ascend_npu feature backend requires an NPU environment')
    torch.set_num_threads(env.get('cpu_threads', 1))
    device = choose_device(kind, local)
    distributed = world > 1
    if distributed:
        backend = {'npu': 'hccl', 'cuda': 'nccl', 'cpu': 'gloo'}[kind]
        dist.init_process_group(backend, timeout=timedelta(minutes=10))
    output = Path(output)
    try:
        if rank == 0:
            output.mkdir(parents=True, exist_ok=False)
            provenance = {'kind': 'training', 'training_run_id': uuid.uuid4().hex}
            write_json(output / 'manifest.json', {
                'schema_version': 1, 'stage': 'preflight', 'config': config, 'source': source,
                'run_id': output.name, 'plan': plan(config), 'observed_at': time.time(),
                'training_run_id': provenance['training_run_id'],
                'resolved_id': resolved_id(config), 'model_signature': model_signature(config),
                'dataset_blocks': dataset.meta['blocks'], 'response_positions': dataset.meta['response_tokens'],
                'engineering': bool(max_steps), 'started': time.time(),
                'environment': {'device': kind, 'world_size': world, 'python': platform.python_version(),
                                'torch': str(torch.__version__), 'hostname': platform.node()},
            })
        if distributed:
            dist.barrier()
        seed = config['training'].get('seed', 42)
        torch.manual_seed(seed)
        model = EngramHead(config)
        initial = config['training'].get('initialization', {'mode': 'random'})
        if initial['mode'] == 'legacy_common':
            load_legacy_common(model, env['paths']['initial_checkpoint'])
        elif initial['mode'] == 'checkpoint':
            checkpoints.load_weights(model, env['paths']['initial_checkpoint'], config)
        elif initial['mode'] != 'random':
            raise ValueError('Unknown initialization mode')
        model.to(device)
        wrapped = DistributedDataParallel(model, device_ids=None if kind == 'cpu' else [local],
                                           broadcast_buffers=False, gradient_as_bucket_view=True) if distributed else model
        table = [b.table.weight for b in model.branches.values()]
        rest = [p for name, p in model.named_parameters() if 'table.weight' not in name and name != 'mix_logits']
        optimizer = torch.optim.AdamW([
            {'params': table, 'weight_decay': 0.}, {'params': rest, 'weight_decay': .01},
            {'params': [model.mix_logits], 'weight_decay': 0.},
        ], lr=config['training']['mlp_lr'], betas=(.9, .999), foreach=False)
        cfg = config['training']
        total_blocks, global_batch, micro = dataset.meta['blocks'], cfg['global_blocks'], cfg['micro_blocks']
        steps_per_epoch = math.ceil(total_blocks / global_batch)
        warm = round(cfg.get('warmup_fraction', .02) * steps_per_epoch * cfg['epochs'])
        floor = cfg.get('cosine_floor', .1)
        step_count, started = 0, time.time()
        if rank == 0:
            write_json(output / 'running.json', {'stage': 'running', 'started': started, 'world': world})
        move = lambda value: torch.from_numpy(np.array(value, copy=True, order='C')).to(device)
        for epoch in range(cfg['epochs']):
            stream = Blocks(env['paths']['dataset_manifest'], env['paths']['block_cache'],
                            config['data']['manifest_sha256'], epoch)
            epoch_stats = torch.zeros(4, device=device)
            counters = torch.zeros(3, device=device, dtype=torch.int64)
            for step in range(steps_per_epoch):
                tick = time.time()
                count = min(global_batch, total_blocks - step * global_batch)
                local_count = count // world + int(rank < count % world)
                offset = step * global_batch + rank * (count // world) + min(rank, count % world)
                batch = stream.get(offset if local_count else step * global_batch, max(1, local_count))
                seq, cand, lp, lengths = [move(batch[key]) for key in ('seq', 'c', 'lp', 'length')]
                if not local_count:
                    lengths.zero_()
                denom = denominator_data(lengths, device)
                objective = config['objective']
                # D-PACE's detached normalizer depends on model scores. A first pass keeps
                # microbatch memory bounded and preserves one global hard-weight denominator.
                if objective['name'] == 'soft_hard_dpace':
                    with torch.no_grad():
                        for start in range(0, len(batch), micro):
                            sl = slice(start, start + micro)
                            value = terms(model(seq[sl], cand[sl]), cand[sl], lp[sl], seq[sl, 4:], lengths[sl], objective)
                            denom[3] += value['hard_weight']
                if distributed:
                    dist.all_reduce(denom)
                schedule = epoch * steps_per_epoch + step
                factor = ((schedule + 1) / warm if schedule < warm else
                          floor + (1 - floor) * (1 + math.cos(math.pi * (schedule - warm) /
                          max(1, steps_per_epoch * cfg['epochs'] - warm - 1))) / 2)
                for group, base in zip(optimizer.param_groups, (cfg['table_lr'], cfg['mlp_lr'], cfg['mlp_lr'])):
                    group['lr'] = base * factor
                optimizer.zero_grad(set_to_none=True)
                sums = torch.zeros(4, device=device)
                for start in range(0, len(batch), micro):
                    sl = slice(start, start + micro)
                    final_micro = start + micro >= len(batch)
                    context = wrapped.no_sync() if distributed and not final_micro else nullcontext()
                    with context:
                        values = terms(wrapped(seq[sl], cand[sl]), cand[sl], lp[sl],
                                       seq[sl, 4:], lengths[sl], objective)
                        loss = normalized_loss(values, denom, objective, world)
                        loss.backward()
                        sums += torch.stack([values[k].detach() for k in ('soft', 'hard', 'reward', 'suffix')])
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('gradient_clip', 1.), error_if_nonfinite=True)
                optimizer.step()
                epoch_stats += sums
                counters += torch.stack(((lengths > 0).sum(), lengths.sum(), (lengths - 1).clamp_min(0).sum()))
                step_count += 1
                logging = step < 4 or (step + 1) % log_every == 0 or step + 1 == steps_per_epoch
                if logging:
                    if distributed:
                        dist.all_reduce(sums)
                    if rank == 0:
                        record = {
                            'epoch': epoch + 1, 'step': step + 1, 'global_step': step_count,
                            'soft_ce': float(sums[0] / denom[0].clamp_min(1)),
                            'prefix_per_block': float(sums[2] / denom[1].clamp_min(1)),
                            'suffix_per_start': float(sums[3] / denom[2].clamp_min(1)),
                            'gradient_norm': float(grad), 'seconds': time.time() - tick,
                            'global_blocks': count, 'valid_positions': int(denom[0]),
                            'table_lr': optimizer.param_groups[0]['lr'],
                            'mlp_lr': optimizer.param_groups[1]['lr'],
                            'mix_weights': model.weights().detach().cpu().tolist(),
                        }
                        with (output / 'metrics.jsonl').open('a', encoding='utf-8') as log:
                            log.write(canonical(record) + '\n')
                        print('TRAIN', canonical(record), flush=True)
                if max_steps and step_count >= max_steps:
                    if rank == 0:
                        checkpoint = checkpoints.save(output, model, optimizer, config, epoch + 1, step_count, source,
                                                      engineering=True, provenance=provenance)
                        write_json(output / 'engineering-complete.json', {
                            'stage': 'succeeded', 'engineering': True, 'steps': step_count,
                            'checkpoint': checkpoint, 'elapsed': time.time() - started,
                        })
                    if distributed:
                        dist.barrier()
                    return
            if distributed:
                dist.all_reduce(epoch_stats)
                dist.all_reduce(counters)
            counts = counters.cpu().tolist()
            if counts[:2] != [total_blocks, dataset.meta['response_tokens']]:
                raise ValueError('Epoch coverage differs from the sealed dataset')
            if rank == 0:
                checkpoint = checkpoints.save(output, model, optimizer, config, epoch + 1, step_count, source,
                                              provenance=provenance)
                write_json(output / f'epoch-{epoch+1:02d}.json', {
                    'epoch': epoch + 1, 'checkpoint': checkpoint, 'blocks': counts[0],
                    'positions': counts[1], 'suffix_starts': counts[2],
                    'soft_ce': float(epoch_stats[0] / max(1, counts[1])),
                    'prefix_per_block': float(epoch_stats[2] / max(1, counts[0])),
                })
            if distributed:
                dist.barrier()
        if rank == 0:
            write_json(output / 'training-complete.json', {
                'stage': 'succeeded', 'epochs': cfg['epochs'], 'steps': step_count,
                'elapsed': time.time() - started,
            })
    except BaseException as error:
        if output.exists():
            path = output / f'failed-rank-{rank}-{time.time_ns()}.json'
            write_json(path, {'stage': 'failed', 'rank': rank, 'error': str(error), 'type': type(error).__name__})
        raise
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()

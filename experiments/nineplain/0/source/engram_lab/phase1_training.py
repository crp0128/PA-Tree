"""Real-data Phase1 F0 training with global block cursors and FP32 Adam state."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import signal
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from .phase1_io import (CandidateModel,optimizer_for,canonical,identity,atomic_json,
                        rng_state,save_resume,load_resume,export_inference,export_marginal,initialize_teacher_engram)
from .phase1_objectives import f0_terms,f0_loss,prefix7_terms,prefix7_loss,candidate_topk,candidate_view
from .top16_cache import BalancedEpochBlocks, EpochBlocks,digest


class CardLease:
    def __init__(self,local,enabled):
        self.record=None
        if enabled:
            self.record=json.loads(Path(f'/tmp/engram_memory_diag_20261205/keeper-device-{local}.json').read_text())
            if self.record['job']!=os.environ.get('MA_JOB_NAME'):raise ValueError('Occupier belongs to another job')

    def signal(self,value):
        if self.record is not None:
            r=self.record;stat=Path(f'/proc/{r["pid"]}/stat').read_text()
            if stat[stat.rfind(')')+2:].split()[19]!=r['start_ticks']:raise ValueError('Occupier PID was reused')
            os.kill(r['pid'],value)

    def pause(self):
        if self.record is not None:self.signal(signal.SIGSTOP)

    def resume(self):
        if self.record is not None:self.signal(signal.SIGCONT)


def lr_scale(step,total,warm):
    if warm and step<warm:return (step+1)/warm
    progress=(step-warm)/max(1,total-warm-1)
    return .1+.9*.5*(1+math.cos(math.pi*min(1,max(0,progress))))


def local_batch(stream,cursor,count,rank,world):
    size=count//world+int(rank<count%world)
    offset=cursor+rank*(count//world)+min(rank,count%world)
    return stream.read(offset,size)


def conditional_support(batch,topk):
    mass=batch['mass']
    if topk==8:
        lp=batch['lp'].astype(np.float32);p=np.exp(lp-lp.max(-1,keepdims=True))
        mass=mass*(p[...,:8].sum(-1)/p.sum(-1))
    return mass>1e-6


def counts_for(batch,objective,topk=16):
    active=np.arange(7)[None,:]<batch['length'][:,None]
    soft=active if objective in ('f0_calib17','prefix7_suffix') else active & conditional_support(batch,topk)
    hard=active & (batch['c'][...,:topk]==batch['seq'][:,4:,None]).any(-1)
    return np.array([soft.sum(),hard.sum(),active.sum(),(batch['length']>0).sum(),
                     np.maximum(batch['length'].astype(np.int64)-1,0).sum()],dtype=np.float32)


def train(config,index_path,cache,output,device_kind='npu',max_steps=0,resume=False,profile=False):
    rank=int(os.environ.get('RANK','0'));local=int(os.environ.get('LOCAL_RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'))
    global_batch=config['global_blocks'];micro=config['micro_blocks'];epochs=config['epochs']
    topk=candidate_topk(config)
    extra_exports=config.get('extra_first_epoch_exports',True)
    if type(extra_exports) is not bool:raise ValueError('extra_first_epoch_exports must be boolean')
    if min(global_batch,micro,epochs)<1 or global_batch%world or max_steps<0:
        raise ValueError('Invalid global batch, microbatch, epoch count or step limit')
    if profile and (device_kind!='npu' or max_steps<10):raise ValueError('Profiling requires an isolated NPU engineering run of at least 10 steps')
    if device_kind=='npu':
        import torch_npu  # noqa: F401
        torch.npu.set_device(local);device=torch.device(f'npu:{local}')
        if os.environ.get('ENGRAM_OCCUPANCY_SUPERVISED')!='1':raise ValueError('NPU training requires an external occupancy supervisor')
    elif device_kind=='cpu':device=torch.device('cpu')
    else:raise ValueError('Expected cpu/npu')
    torch.set_num_threads(1)
    lease=CardLease(local,device_kind=='npu')
    def sync():
        if device_kind=='npu':torch.npu.synchronize()
    def reduce(t,op=dist.ReduceOp.SUM):
        if world>1:dist.all_reduce(t,op=op)
    def open_stream(epoch):
        primary=EpochBlocks(index,cache,epoch=epoch,**stream_options)
        if mix is None:
            return primary
        secondary=EpochBlocks(alternate,mix['cache'],epoch=epoch,seed=42,split='train',prefix_cache=mix['prefix'])
        return BalancedEpochBlocks(primary,secondary,phase=epoch%2)

    def barrier():
        if world>1:dist.barrier()
    output=Path(output);index=json.loads(Path(index_path).read_text());index_sha=digest(index_path)
    source=config.get('candidate_source','draft')
    universal=config.get('universal_teacher')
    prefix_cache=config.get('prefix_cache')
    prefix_width=config['head'].get('prefix_width',24)
    if (prefix_width==64)!=(prefix_cache is not None):
        raise ValueError('A 64-token head requires an admitted TRAIN prefix cache')
    if prefix_cache is not None:
        if universal is None or config['split']!='train':
            raise ValueError('Extended prefixes require universal TRAIN data')
        ready=Path(prefix_cache['path'])/'READY.json'
        if digest(ready)!=prefix_cache['ready_sha256']:
            raise ValueError('Changed prefix cache admission')
        marker=json.loads(ready.read_text())
        if (marker['index_sha256']!=index_sha or marker['files']!=len(index['files'])
                or marker['blocks']!=index['totals']['train']['blocks']):
            raise ValueError('Extended prefix cache is misaligned with TRAIN')
    mix=config.get('mix_cache')
    if mix is not None:
        alternate=json.loads(Path(mix['index']).read_text())
        alternate_marker=json.loads((Path(mix['cache'])/'READY.json').read_text())
        if (digest(mix['index'])!=mix['index_sha256']
                or alternate_marker['index_sha256']!=mix['index_sha256']
                or alternate['totals']['train']!=index['totals']['train']):
            raise ValueError('Mixed cache does not share TRAIN coverage')
        prefix_marker=Path(mix['prefix'])/'READY.json'
        if digest(prefix_marker)!=mix['prefix_ready_sha256']:
            raise ValueError('Changed alternate prefix admission')
        prefix_doc=json.loads(prefix_marker.read_text())
        if (prefix_doc['index_sha256']!=mix['index_sha256']
                or prefix_doc['blocks']!=alternate['totals']['train']['blocks']
                or prefix_doc['files']!=len(alternate['files'])):
            raise ValueError('Alternate prefix is misaligned')
    draft_reference=universal is not None and source=='draft'
    ready_path=Path(cache)/'READY.json'
    if source not in ('draft','teacher'):raise ValueError('Unknown candidate source')
    if ready_path.exists():
        ready_role=json.loads(ready_path.read_text());role=ready_role.get('candidate_source','draft')
        if role!=source:raise ValueError('Cache candidate source differs from training configuration')
        if source=='teacher' and ready_role.get('candidate_adapter_sha256')!=digest(Path(__file__).with_name('candidate_sources.py')):
            raise ValueError('Teacher candidate adapter identity changed')
    elif source!='draft':raise ValueError('Teacher candidate cache requires a verified role marker')
    if not max_steps:
        ready=json.loads((Path(cache)/'READY.json').read_text())
        if ready['index_sha256']!=index_sha or ready['totals']!={s:index['totals'][s] for s in ('train','screen')}:
            raise ValueError('Full cache admission is missing/mismatched')
    contract=dict(config={k:v for k,v in config.items() if k!='micro_blocks'},world=world,index_sha256=index_sha,
                  code={p.name:digest(p) for p in Path(__file__).parent.glob('phase1*.py')},
                  data_code={n:digest(Path(__file__).with_name(n)) for n in ('top16_data.py','top16_cache.py','candidate_sources.py')},
                  cursor_protocol='shard-row-shuffle-seedsequence-v1',engineering=bool(max_steps))
    if universal is not None:
        for module in ('universal_teacher.py','teacher_bellman.py'):
            contract['data_code'][module]=digest(Path(__file__).with_name(module))
    # JSON round-trip normalizes tuple-valued prime layouts for resume comparisons.
    contract=json.loads(canonical(contract))
    started=time.monotonic();profiler=None
    try:
        if world>1:dist.init_process_group('hccl' if device_kind=='npu' else 'gloo',timeout=timedelta(minutes=10))
        if rank==0:
            if resume:
                manifest=json.loads((output/'manifest.json').read_text())
                if manifest['contract']!=contract:raise ValueError('Run contract changed')
            else:
                output.mkdir(parents=True,exist_ok=False)
                atomic_json(output/'manifest.json',dict(contract=contract,started=time.time(),device=device_kind,profiling=profile))
        barrier();torch.manual_seed(42);np.random.seed(42)
        semantic=None
        if config.get('semantic'):
            spec=config['semantic']
            if digest(spec['path'])!=spec['sha256']:raise ValueError('Semantic artifact identity mismatch')
            from safetensors.torch import load_file
            semantic=load_file(spec['path'])['embedding'].float()
        model=CandidateModel(config,semantic=semantic)
        if not resume and 'engram_init' in config:
            seed=config['engram_init']
            initialize_teacher_engram(model,seed['path'],seed['sha256'])
        model=model.to(device)
        marginal_only=model.marginal_stage=='pretrain'
        rank_weight=universal.get('teacher_rank_weight',0.) if universal is not None else 0.
        tail_weight=universal.get('teacher_tail_weight',0.) if universal is not None else 0.
        export_checkpoint=export_marginal if marginal_only else export_inference
        export_prefix='marginal' if marginal_only else 'infer'
        optimizer=optimizer_for(model,config.get('table_lr',.002),config.get('dense_lr',.0004))
        lease.pause()
        wrapped=DDP(model,device_ids=[local] if device_kind=='npu' else None,broadcast_buffers=False,
                    gradient_as_bucket_view=True,bucket_cap_mb=64) if world>1 else model
        stream_options=dict(split=config['split'],prefix_cache=None if prefix_cache is None else prefix_cache['path'])
        stream=open_stream(0)
        total=stream.total;steps_per_epoch=math.ceil(total/global_batch);total_steps=steps_per_epoch*epochs
        warm=round(.02*total_steps)
        progress=dict(epoch=0,cursor=0,step=0,seen_positions=0,inference_name=None)
        if resume:progress=load_resume(output,model,optimizer,contract,device,rank)
        if rank==0 and progress['inference_name']:
            path=output/(progress['inference_name']+'.safetensors')
            if not path.exists():export_checkpoint(model,path,config,dict(progress=progress,contract_sha256=identity(contract)))
        barrier();sync();init_seconds=time.monotonic()-started
        if profile and rank==0:
            profiler=torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.CPU,torch_npu.profiler.ProfilerActivity.NPU],
                        schedule=torch_npu.profiler.schedule(wait=5,warmup=1,active=3,repeat=1),
                        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(output/'trace')),
                        experimental_config=torch_npu.profiler._ExperimentalConfig(profiler_level=torch_npu.profiler.ProfilerLevel.Level1))
            profiler.start()
        log=(output/f'rank-{rank:03d}.jsonl').open('a' if resume else 'x')
        metrics=[];quota=global_batch//world;chunks=math.ceil(quota/micro)
        try:
            while progress['epoch']<epochs:
                epoch=progress['epoch']
                stream.close();stream=open_stream(epoch)
                while progress['cursor']<total:
                    tick=time.monotonic();cursor=progress['cursor'];count=min(global_batch,total-cursor)
                    batch=local_batch(stream,cursor,count,rank,world)
                    if universal is None:
                        host_counts=counts_for(batch,config['loss'],topk)
                    else:
                        positions=batch['length'].sum()
                        host_counts=np.array([positions,positions,positions,0,0],dtype=np.float32)
                    denominators=torch.from_numpy(host_counts).to(device);reduce(denominators)
                    wait=time.monotonic()-tick
                    # All ranks execute the same number of backwards, including the final partial global batch.
                    padded=np.zeros(quota,dtype=batch.dtype);padded['seq']=-1;padded['context']=-1;padded[:len(batch)]=batch
                    if prefix_cache is not None:padded['prefix40'][len(batch):]=-1
                    soft_support=None
                    if universal is None and topk==8 and config['loss']=='f0':
                        # Use one host mask for both global denominator and NPU loss,
                        # avoiding tiny CPU/NPU exp differences at the mass threshold.
                        soft_support=np.zeros((quota,7),dtype=bool)
                        soft_support[:len(batch)]=conditional_support(batch,topk)
                    scale=lr_scale(progress['step'],total_steps,warm)
                    for group,base in zip(optimizer.param_groups,[config.get('table_lr',.002),config.get('dense_lr',.0004),config.get('dense_lr',.0004)]):group['lr']=base*scale
                    prefix=config['loss']=='prefix7_suffix'
                    keys=('soft','hard','marginal','residual_l2') if universal is not None else (
                        ('soft','reward','suffix') if prefix else ('soft','hard'))
                    bellman=universal is not None and universal.get('bellman',False)
                    if bellman:keys+=('bellman',)
                    if tail_weight:keys+=('tail',)
                    optimizer.zero_grad(set_to_none=True);numerators=torch.zeros(len(keys),device=device)
                    for j in range(chunks):
                        row=padded[j*micro:min(quota,(j+1)*micro)]
                        fields=('seq','c','context','lp','length') if universal is not None else (
                            'seq','c','context','u','lp','mass','length')
                        if draft_reference:fields+=('u','mass')
                        if bellman or rank_weight:fields+=('teacher_argmax',)
                        if bellman:fields+=('greedy_valid',)
                        data={k:torch.from_numpy(np.array(row[k],copy=True,order='C')).to(device) for k in fields}
                        if prefix_cache is not None:
                            block_prefix=np.concatenate((row['prefix40'],row['context']),axis=-1)
                            data['context']=torch.from_numpy(block_prefix).to(device)
                        if universal is None:data=candidate_view(data,topk)
                        context=wrapped.no_sync() if world>1 and j<chunks-1 else nullcontext()
                        with context:
                            if universal is not None:
                                teacher_lp=data['lp']
                                if draft_reference:
                                    teacher_lp=teacher_lp.float().log_softmax(-1)+data['mass'].float().clamp(0,1)[...,None].log()
                                terms=wrapped(data['seq'],data['c'],data['context'],
                                    unary=data.get('u'),teacher_lp=teacher_lp,lengths=data['length'],
                                    teacher_argmax=data.get('teacher_argmax'),greedy_valid=data.get('greedy_valid'))
                                residual=(terms['soft']+1e-4*terms['residual_l2'] if universal.get('pure_soft',False)
                                          else .8*terms['soft']+.2*terms['hard'])
                                if rank_weight:residual=residual+rank_weight*terms['hard']
                                if bellman:residual=residual+.1*terms['bellman']
                                if tail_weight:residual=residual+tail_weight*terms['tail']
                                total_loss=terms['marginal'] if marginal_only else terms['marginal']+residual
                                loss=world*total_loss/denominators[2].clamp_min(1)
                            else:
                                logits,other=wrapped(data['seq'],data['c'],data['context'],data['u'])
                                if prefix:
                                    terms=prefix7_terms(logits,data['c'],data['lp'],data['seq'][:,4:],data['length'])
                                    loss=prefix7_loss(terms,denominators[[2,3,4]],world)
                                else:
                                    valid=None if soft_support is None else torch.from_numpy(soft_support[j*micro:min(quota,(j+1)*micro)]).to(device)
                                    terms=f0_terms(logits,data['c'],data['lp'],data['mass'],data['seq'][:,4:],data['length'],other,soft_valid=valid)
                                    loss=f0_loss(terms,denominators[:2],world)
                            loss.backward()
                        numerators+=torch.stack([terms[k].detach() for k in keys])
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    if not torch.isfinite(norm).item():
                        torch.save(dict(batch=batch,cursor=cursor,epoch=epoch),output/f'nonfinite-rank-{rank}.pt')
                        raise FloatingPointError('Nonfinite gradient; saved the offending batch')
                    optimizer.step();model.refresh_training_tables();reduce(numerators);sync()
                    elapsed=torch.tensor([time.monotonic()-tick,wait],device=device);reduce(elapsed,dist.ReduceOp.MAX)
                    values=denominators.cpu().tolist();sums=numerators.cpu().tolist();timing=elapsed.cpu().tolist()
                    progress.update(cursor=cursor+count,step=progress['step']+1,seen_positions=progress['seen_positions']+int(values[2]))
                    row=dict(step=progress['step'],epoch=epoch+1,cursor=progress['cursor'],global_blocks=count,positions=int(values[2]),
                             soft_ce=sums[0]/max(1,values[0]),
                             step_seconds=timing[0],data_wait_seconds=timing[1],lr_scale=scale)
                    if universal is not None:
                        label='teacher_top1_ce' if rank_weight else 'hard_ce'
                        row.update({label:sums[1]/max(1,values[2]),'marginal_ce':sums[2]/max(1,values[2]),
                                    'residual_l2':sums[3]/max(1,values[2])})
                    elif prefix:row.update(prefix_reward=sums[1]/max(1,values[3]),suffix_reward=sums[2]/max(1,values[4]))
                    else:row['hard_ce']=sums[1]/max(1,values[1])
                    if bellman:row['bellman_margin']=sums[4]/max(1,values[2])
                    if tail_weight:row['teacher_tail_ce']=sums[keys.index('tail')]/max(1,values[2])
                    log.write(canonical(row)+'\n');log.flush();metrics.append(row)
                    if profiler is not None:profiler.step()
                    if rank==0 and (progress['step']<=5 or progress['step']%10==0):print('TRAIN_STEP',canonical(row),flush=True)
                    end=progress['cursor']==total
                    fraction=progress['cursor']/total
                    previous=cursor/total
                    extra=extra_exports and not max_steps and epoch==0 and any(previous<f<=fraction for f in (.25,.5))
                    stop=bool(max_steps and len(metrics)>=max_steps)
                    if end or extra or stop:
                        checkpoint=f'{export_prefix}_ep{epoch+1}'
                        progress['inference_name']=checkpoint if end else f'{checkpoint}_step{progress["step"]}'
                        states=[None]*world
                        if world>1:dist.all_gather_object(states,rng_state(device))
                        else:states=[rng_state(device)]
                        lease.resume()
                        if rank==0:
                            save_resume(output,model,optimizer,progress,states,contract)
                            export_checkpoint(model,output/(progress['inference_name']+'.safetensors'),config,
                                              dict(progress=dict(progress),contract_sha256=identity(contract)))
                        barrier();lease.pause()
                    if stop:break
                if max_steps and len(metrics)>=max_steps:break
                progress.update(epoch=epoch+1,cursor=0)
            stream.close();sync()
            if rank==0:
                steady=metrics[5:] if len(metrics)>5 else metrics
                seconds=sum(r['step_seconds'] for r in steady)
                result=dict(completed_epochs=progress['epoch']+int(progress['cursor']==total),engineering=bool(max_steps),
                            progress=progress,world=world,init_seconds=init_seconds,measured_steps=len(metrics),excluded_warmup_steps=len(metrics)-len(steady),
                            blocks_per_second=sum(r['global_blocks'] for r in steady)/max(seconds,1e-12),
                            positions_per_second=sum(r['positions'] for r in steady)/max(seconds,1e-12),
                            steady_step_seconds=seconds/max(1,len(steady)),
                            peak_allocated_bytes=torch.npu.max_memory_allocated() if device_kind=='npu' else None,
                            profiling=profile,
                            communication_note='DDP overlaps communication; HCCL share requires a separate trace, not inferred from total step time')
                atomic_json(output/'complete.json',result);print('TRAIN_COMPLETE',canonical(result),flush=True)
        finally:log.close();stream.close()
    finally:
        lease.resume()
        if profiler is not None:profiler.stop()
        if dist.is_initialized():dist.destroy_process_group()


def main():
    parser=argparse.ArgumentParser()
    for name in ('config','index','cache','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--device',choices=['cpu','npu'],default='npu');parser.add_argument('--max-steps',type=int,default=0)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--profile',action='store_true');args=parser.parse_args()
    train(json.loads(Path(args.config).read_text()),args.index,args.cache,args.output,args.device,args.max_steps,args.resume,args.profile)


if __name__=='__main__':main()

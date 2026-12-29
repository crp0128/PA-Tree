"""Phase1 model construction and identity-checked training/inference snapshots."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import numpy as np
import torch
from torch import nn
from .phase1 import Phase1Head, OtherLogit
from .phase1_objectives import candidate_topk
from .top16_cache import digest


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'))


def identity(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class CandidateModel(nn.Module):
    def __init__(self, config, semantic=None, inference=False):
        super().__init__()
        self.candidate_topk=candidate_topk(config)
        self.score_base=config.get('score_base','draft_unary')
        self.candidate_source=config.get('candidate_source','draft')
        self.universal=config.get('universal_teacher')
        self.marginal_stage='joint'
        if self.universal is not None:
            from .universal_teacher import InvariantOther, MarginalHead, MonotoneStepMix
            self.reference_temperature=self.universal.get('reference_temperature')
            self.marginal_stage=self.universal.get('marginal_stage','joint')
            history_other=self.universal.get('history_other',False)
            rank_weight=self.universal.get('teacher_rank_weight',0.)
            tail_weight=self.universal.get('teacher_tail_weight',0.)
            reference=self.reference_temperature is not None
            if (self.candidate_source!=('draft' if reference else 'teacher') or self.candidate_topk!=16
                    or semantic is not None and (reference or config['head'].get('semantic_mode') not in ('diagonal','context_rank'))
                    or self.score_base not in (('draft_unary',) if reference else ('head_only','marginal_pmi'))
                    or config['head']['architecture']!='token_context'
                    or config['loss'] not in ('f0','f0_calib17_pmi')):
                raise ValueError('Invalid universal teacher training contract')
            if reference and (not 0<self.reference_temperature<float('inf') or config['loss']!='f0_calib17_pmi'
                              or self.universal.get('synthetic') or self.universal.get('ramp_lambda')):
                raise ValueError('Draft reference requires frozen temperature and authentic draft candidates')
            if config['loss']=='f0_calib17_pmi' and self.score_base not in ('marginal_pmi','draft_unary'):
                raise ValueError('Universal OTHER requires a marginal PMI base')
            if type(history_other) is not bool or history_other and (
                    config['loss']!='f0_calib17_pmi' or reference or not self.universal.get('pure_soft',False)):
                raise ValueError('History-dependent OTHER requires calibrated pure-teacher training')
            if (self.marginal_stage not in ('joint','pretrain','frozen')
                    or self.marginal_stage!='joint' and (self.score_base!='marginal_pmi' or self.universal.get('ramp_lambda'))
                    or self.marginal_stage=='pretrain' and (inference or self.universal.get('mine') or self.universal.get('bellman'))
                    or (self.marginal_stage=='frozen')!=('marginal_init' in self.universal)):
                raise ValueError('Invalid independent marginal stage')
            if (type(rank_weight) not in (int,float) or not 0<=rank_weight<=1 or rank_weight
                    and (reference or self.marginal_stage=='pretrain' or not self.universal.get('pure_soft',False))):
                raise ValueError('Teacher ranking requires a pure-soft teacher Engram objective')
            if (type(tail_weight) not in (int,float) or not 0<=tail_weight<=1 or tail_weight
                    and (reference or self.marginal_stage=='pretrain' or not self.universal.get('pure_soft',False))):
                raise ValueError('Tail distillation requires a pure-soft teacher Engram objective')
            self.head=Phase1Head(**config['head'],semantic=semantic)
            self.other=InvariantOther(history=history_other) if config['loss']=='f0_calib17_pmi' else None
            self.step_mix=MonotoneStepMix() if self.universal.get('ramp_lambda',False) else None
            if self.step_mix is not None and self.other is None:
                raise ValueError('Learned step mixing requires a calibrated marginal base')
            marginal_config=dict(config['head'])
            marginal_config.pop('semantic_mode',None)
            marginal_config.pop('prefix_attention',None)
            marginal_config.pop('prefix_delta',None)
            if 'marginal_primes' in self.universal:
                marginal_config['primes']=self.universal['marginal_primes']
            self.marginal=MarginalHead(marginal_config) if self.score_base=='marginal_pmi' and not inference else None
            if self.marginal_stage=='pretrain':
                self.head.requires_grad_(False)
                if self.other is not None:self.other.requires_grad_(False)
            elif self.marginal_stage=='frozen' and not inference:
                init=self.universal['marginal_init']
                self.marginal.load_state_dict(load_marginal(init['path'],init['sha256']))
                self.marginal.requires_grad_(False)
            return
        if self.score_base not in ('draft_unary','head_only') or self.candidate_source not in ('draft','teacher'):
            raise ValueError('Invalid training score base or candidate source')
        if self.candidate_source=='teacher' and self.score_base!='head_only':
            raise ValueError('Teacher candidates have no saved draft unary labels; require head_only')
        if self.candidate_source=='teacher' and config['loss']=='f0_calib17':
            raise ValueError('Teacher candidates cannot use the draft-unary OTHER features')
        self.head=Phase1Head(**config['head'],semantic=semantic)
        if config['loss'] not in ('f0','f0_calib17','prefix7_suffix'):
            raise ValueError('Expected an explicit Phase1 objective')
        self.other=OtherLogit() if config['loss']=='f0_calib17' else None

    def forward(self, sequence, candidates, context, unary=None, *, teacher_lp=None, lengths=None,
                teacher_argmax=None, greedy_valid=None):
        if candidates.shape[-1]!=self.candidate_topk:raise ValueError('Training candidate width differs from model configuration')
        if self.universal is not None:
            if (unary is None)!=(self.reference_temperature is None) or teacher_lp is None or lengths is None:
                raise ValueError('Universal training accepts only teacher labels and true context')
            return self._teacher_terms(sequence,candidates,context,teacher_lp,lengths,teacher_argmax,greedy_valid,unary)
        logits=self.head(sequence,candidates,context)
        if self.score_base=='draft_unary':logits=unary.float()+logits
        depth=torch.arange(7,device=unary.device).expand(len(unary),-1)
        other=self.other(unary,depth) if self.other is not None else None
        return logits,other

    def _teacher_terms(self, sequence, candidates, context, teacher_lp, lengths, teacher_argmax, greedy_valid, unary=None):
        from .universal_teacher import (
            DROP_TOP1, align_teacher, normalized_base, pmi_base, synthetic_candidates, teacher_objective,
        )
        recipe=self.universal
        marginal_context=context
        if recipe.get('synthetic',False):
            drop=None
            if recipe.get('drop_top1',False):
                rate=torch.tensor(DROP_TOP1,device=lengths.device)
                drop=torch.rand((len(sequence),7),device=lengths.device)<rate
            choices=synthetic_candidates(sequence,context[:, -24:],candidates,lengths,
                positive_width=recipe.get('positive_width',8),drop_top1=drop,
                marginal=self.marginal if recipe.get('mine',False) else None,
                vocab=self.head.context_embedding.num_embeddings-1)
            teacher_lp=align_teacher(choices,candidates,teacher_lp)
        else:
            choices=candidates
        if self.marginal_stage=='pretrain':
            marginal=self.marginal(marginal_context,choices)
            return teacher_objective(torch.zeros_like(marginal),choices,teacher_lp,sequence[:,4:],lengths,
                                     marginal=marginal,pure_soft=True)
        residual=self.head(sequence,choices,context)
        marginal=base=other=None
        if self.marginal is not None:
            marginal=self.marginal(marginal_context,choices)
            precision=torch.rand((len(sequence),1,1),device=lengths.device)*.4+.8
            base=pmi_base(marginal,precision)
        if unary is not None:
            base=normalized_base(unary,self.reference_temperature)
        if self.other is not None:
            step=torch.arange(7,device=lengths.device).expand(len(sequence),-1)
            other=self.other(base,step,residual)
        rank_teacher=bool(recipe.get('teacher_rank_weight',0.))
        hard_target=sequence[:,4:]
        if rank_teacher:
            if teacher_argmax is None or teacher_argmax.shape!=hard_target.shape:
                raise ValueError('Teacher ranking requires aligned cached verifier argmax IDs')
            steps=torch.arange(7,device=lengths.device)
            hard_target=teacher_argmax.masked_fill(steps[None]==0,-1)
        terms=teacher_objective(residual,choices,teacher_lp,hard_target,lengths,
            marginal=marginal,base=base,other=other,pure_soft=recipe.get('pure_soft',False) and not rank_teacher,
            step_mix=self.step_mix() if self.step_mix is not None else None,rank_includes_other=rank_teacher,
            teacher_tail=bool(recipe.get('teacher_tail_weight',0.)))
        if recipe.get('bellman',False):
            from .teacher_bellman import teacher_bellman, teacher_bellman_shared
            if teacher_argmax is None or greedy_valid is None or base is None or other is None:
                raise ValueError('Bellman requires the teacher argmax, valid prefix and calibrated PMI base')
            bellman=teacher_bellman_shared if recipe.get('bellman_search')=='shared' else teacher_bellman
            fields=(sequence,context,choices,lengths,teacher_argmax,greedy_valid,base,other)
            scale=1.0
            sample_blocks=recipe.get('bellman_sample_blocks',len(sequence))
            if type(sample_blocks) is not int or sample_blocks<1:
                raise ValueError('Bellman sample size must be a positive integer')
            if sample_blocks<len(sequence):
                rows=torch.rand(len(sequence),device=sequence.device).topk(sample_blocks).indices
                fields=tuple(t.index_select(0,rows) for t in fields)
                scale=len(sequence)/sample_blocks
            terms['bellman']=scale*bellman(self.head,*fields,recipe['stop_ids'],recipe['bellman_chunk'])
        return terms

    @torch.no_grad()
    def refresh_training_tables(self):
        self.head.refresh()
        if self.universal is not None and self.marginal is not None:
            self.marginal.refresh()


def optimizer_for(model, table_lr=.002, dense_lr=.0004):
    table=[];decay=[];rest=[]
    for name,param in model.named_parameters():
        if name.endswith('.master'):table.append(param)
        elif name.endswith(('.query.weight','.key.weight')):decay.append(param)
        else:rest.append(param)
    return torch.optim.AdamW([dict(params=table,lr=table_lr,weight_decay=0),
                             dict(params=decay,lr=dense_lr,weight_decay=.01),
                             dict(params=rest,lr=dense_lr,weight_decay=0)],
                            betas=(.9,.999),eps=1e-8,foreach=False)


def rng_state(device):
    state=dict(torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
    if device.type=='npu':state['accelerator']=torch.npu.get_rng_state(device)
    return state


def restore_rng(state,device):
    torch.set_rng_state(state['torch']);np.random.set_state(state['numpy']);random.setstate(state['python'])
    if device.type=='npu':torch.npu.set_rng_state(state['accelerator'],device)


def atomic_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.partial')
    with temporary.open('x') as f:
        f.write(canonical(value));f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)


def export_inference(model,path,config,provenance):
    from safetensors.torch import save_file
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    state={n:t.detach().cpu().contiguous() for n,t in model.state_dict().items()
           if not n.endswith('.master') and not n.startswith('marginal.')}
    temporary=path.with_suffix('.safetensors.partial')
    save_file(state,str(temporary),metadata={'schema':'engram-phase1-inference-v1','config':canonical(config),
                                          'provenance':canonical(provenance)})
    os.replace(temporary,path)
    atomic_json(path.with_suffix('.json'),dict(schema='engram-phase1-inference-v1',sha256=digest(path),
                                             config=config,provenance=provenance))


def export_marginal(model,path,config,provenance):
    from safetensors.torch import save_file
    path=Path(path)
    if model.marginal_stage!='pretrain' or path.exists():
        raise ValueError('Expected a newly exported independent marginal checkpoint')
    state={n:t.detach().cpu().contiguous() for n,t in model.marginal.state_dict().items()}
    temporary=path.with_suffix('.safetensors.partial')
    save_file(state,str(temporary))
    os.replace(temporary,path)
    atomic_json(path.with_suffix('.json'),dict(schema='engram-teacher-marginal-v1',sha256=digest(path),
                                             config=config,provenance=provenance))


def load_marginal(path,expected_sha256):
    from safetensors.torch import load_file
    path=Path(path)
    record=json.loads(path.with_suffix('.json').read_text())
    if (record['schema']!='engram-teacher-marginal-v1' or record['sha256']!=expected_sha256
            or digest(path)!=expected_sha256 or record['config']['candidate_source']!='teacher'
            or record['config']['universal_teacher']['marginal_stage']!='pretrain'):
        raise ValueError('Independent marginal checkpoint identity/source mismatch')
    return load_file(str(path))


def load_inference(path,device='cpu'):
    from safetensors.torch import load_file
    path=Path(path);record=json.loads(path.with_suffix('.json').read_text())
    if record['schema']!='engram-phase1-inference-v1' or digest(path)!=record['sha256']:
        raise ValueError('Inference artifact identity mismatch')
    state=load_file(str(path))
    semantic=state.get('head.semantic')
    model=CandidateModel(record['config'],semantic=None if semantic is None else semantic[1:].float(),inference=True)
    missing,unexpected=model.load_state_dict(state,strict=False)
    expected={n for n,_ in model.named_parameters() if n.endswith('.master')}
    if set(missing)!=expected or unexpected:raise ValueError('Incomplete inference state')
    with torch.no_grad():
        for branch in model.head.branches.values():branch.master.copy_(branch.table)
    model.to(device).eval().requires_grad_(False)
    return model,record


@torch.no_grad()
def initialize_teacher_engram(model,path,expected_sha256):
    from safetensors.torch import load_file
    path=Path(path)
    record=json.loads(path.with_suffix('.json').read_text())
    if (model.candidate_source not in ('teacher','draft') or model.marginal_stage=='pretrain'
            or record['schema']!='engram-phase1-inference-v1' or record['config']['candidate_source']!='teacher'
            or record['sha256']!=expected_sha256 or digest(path)!=expected_sha256):
        raise ValueError('Teacher warm-start checkpoint identity/source mismatch')
    state=load_file(str(path))
    missing,unexpected=model.load_state_dict(state,strict=False)
    expected={n for n in model.state_dict() if n.startswith('marginal.') or n.endswith('.master')}
    if model.head.semantic_mode in ('diagonal','context_rank') and 'head.semantic' not in state:
        expected.update(n for n in model.state_dict() if n.startswith('head.semantic'))
    if getattr(model.other,'history',None) is not None and 'other.history.weight' not in state:
        expected.add('other.history.weight')
    if hasattr(model.head,'prefix_delta_projection') and 'head.prefix_delta_projection.weight' not in state:
        expected.add('head.prefix_delta_projection.weight')
    if set(missing)!=expected or unexpected:
        raise ValueError('Teacher warm-start checkpoint geometry differs')
    for branch in model.head.branches.values():
        branch.master.copy_(branch.table)


def save_resume(output,model,optimizer,progress,rng_by_rank,contract):
    output=Path(output);folder=output/f'resume-step-{progress["step"]:08d}'
    folder.mkdir()
    state={n:t for n,t in model.state_dict().items() if not n.endswith('.table')}
    path=folder/'state.pt'
    torch.save(dict(model=state,optimizer=optimizer.state_dict(),progress=progress,rng_by_rank=rng_by_rank,
                    contract=contract),path)
    record=dict(schema='engram-phase1-resume-v1',sha256=digest(path),progress=progress,contract=contract)
    atomic_json(folder/'READY.json',record)
    previous=json.loads((output/'resume_latest.json').read_text()) if (output/'resume_latest.json').exists() else None
    atomic_json(output/'resume_latest.json',dict(folder=folder.name,ready_sha256=digest(folder/'READY.json')))
    if previous and previous['folder']!=folder.name:
        old=(output/previous['folder']).resolve()
        if old.parent!=output.resolve() or not old.name.startswith('resume-step-'):
            raise ValueError('Old resume snapshot escapes run directory')
        shutil.rmtree(old)


def load_resume(output,model,optimizer,contract,device,rank=0):
    output=Path(output);pointer=json.loads((output/'resume_latest.json').read_text())
    folder=(output/pointer['folder']).resolve()
    if folder.parent!=output.resolve() or not folder.name.startswith('resume-step-'):
        raise ValueError('Resume pointer escapes run directory')
    if digest(folder/'READY.json')!=pointer['ready_sha256']:raise ValueError('Resume marker identity mismatch')
    record=json.loads((folder/'READY.json').read_text());path=folder/'state.pt'
    if record['schema']!='engram-phase1-resume-v1' or record['contract']!=contract or digest(path)!=record['sha256']:
        raise ValueError('Resume contract/state identity mismatch')
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved['contract']!=contract or saved['progress']!=record['progress']:raise ValueError('Resume metadata mismatch')
    missing,unexpected=model.load_state_dict(saved['model'],strict=False)
    if set(missing)!={n for n,_ in model.named_buffers() if n.endswith('.table')} or unexpected:
        raise ValueError('Incomplete resume state')
    model.refresh_training_tables();optimizer.load_state_dict(saved['optimizer'])
    restore_rng(saved['rng_by_rank'][rank],device)
    return saved['progress']

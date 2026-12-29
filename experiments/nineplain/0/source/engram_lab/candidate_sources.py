"""Teacher-candidate view of the same sealed trajectories; no model inference."""
import json
import os
from pathlib import Path
import numpy as np
from .top16_data import materialize,keep_conversations,DTYPE
from .top16_cache import cache_paths,digest,SCHEMA


def teacher_view(data):
    ids=data['teacher_top16_ids'];lp=data['teacher_top16_logprobs']
    if ids.shape!=data['draft_top16_ids'].shape or lp.shape!=ids.shape or not np.isfinite(lp).all():
        raise ValueError('Missing aligned teacher Top16 labels')
    if np.any(np.diff(lp.astype(np.float32),axis=-1)>0):
        raise ValueError('Teacher candidates must retain their saved rank')
    return dict(data,draft_top16_ids=ids,teacher_logprobs_on_draft=lp,
                draft_top16_logits=np.zeros_like(data['draft_top16_logits']),
                teacher_mass_on_draft=np.exp(lp.astype(np.float32)).sum(-1).clip(0,1))


def prepare_teacher_file(source_root,cache_root,draft_cache,entry):
    """Hash raw input and prove full geometry against its existing draft cache."""
    from safetensors.numpy import load_file
    source_root=(Path(source_root)/'data').resolve()
    source=(source_root/Path(entry['file']).relative_to('data')).resolve()
    if not source.is_relative_to(source_root) or source.stat().st_size!=entry['bytes'] or digest(source)!=entry['sha256']:
        raise ValueError('Teacher-view source identity mismatch')
    train=cache_paths(cache_root,entry,'train');meta=train.with_suffix('.json')
    if meta.exists():raise FileExistsError('One writer per teacher-view cache source required')
    train.parent.mkdir(parents=True,exist_ok=True)
    lock=train.with_suffix('.lock');fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
    try:
        blocks=materialize(teacher_view(load_file(str(source))))
        prior=np.load(cache_paths(draft_cache,entry,'train'),mmap_mode='r',allow_pickle=False)
        if prior.dtype!=DTYPE or prior.shape!=blocks.shape:raise ValueError('Changed block geometry')
        for key in ('seq','context','length','cid','turn','teacher_argmax','greedy_valid'):
            if not np.array_equal(blocks[key],prior[key]):raise ValueError(f'Trajectory/geometry changed: {key}')
        del prior
        screen=np.zeros(len(blocks),dtype=bool)
        if len(blocks):
            unique,inverse=np.unique(blocks['cid'],return_inverse=True)
            screen=keep_conversations(unique,screening=True)[inverse]
        outputs={}
        for split,values in [('train',blocks),('screen',blocks[screen])]:
            expected=entry['splits'][split]
            if len(values)!=expected['blocks'] or int(values['length'].sum())!=expected['positions']:
                raise ValueError('Teacher-view counts differ from fixed index')
            p=cache_paths(cache_root,entry,split);tmp=p.with_suffix('.npy.partial')
            if p.exists():raise FileExistsError(p)
            with tmp.open('xb') as f:np.save(f,values,allow_pickle=False);f.flush();os.fsync(f.fileno())
            os.replace(tmp,p)
            outputs[split]=dict(blocks=len(values),positions=int(values['length'].sum()),sha256=digest(p),bytes=p.stat().st_size)
        record=dict(schema=SCHEMA,source_sha256=entry['sha256'],dtype=DTYPE.descr,outputs=outputs,
                    materializer_sha256=digest(materialize.__code__.co_filename),candidate_source='teacher',
                    candidate_adapter_sha256=digest(__file__),all_trajectory_geometry_equal_draft=True,
                    unary='zero placeholder; only valid for head_only training')
        tmp=meta.with_suffix('.json.partial')
        with tmp.open('x') as f:json.dump(record,f,separators=(',',':'));f.flush();os.fsync(f.fileno())
        os.replace(tmp,meta);return record
    finally:lock.unlink()

"""CPU-only verified cache preparation; each worker owns disjoint source shards."""
import argparse
import json
from pathlib import Path
import time
from .top16_cache import digest, prepare_file, SCHEMA


def main():
    parser=argparse.ArgumentParser()
    for name in ('index','source-root','cache-root'): parser.add_argument('--'+name,required=True)
    parser.add_argument('--worker',type=int,required=True)
    parser.add_argument('--workers',type=int,required=True)
    args=parser.parse_args()
    if not 0<=args.worker<args.workers: parser.error('Invalid worker partition')
    raw=Path(args.index).read_bytes();index=json.loads(raw)
    if index['schema']!='engram-top16-block-index-v1':raise ValueError('Unexpected index schema')
    root=Path(args.cache_root);root.mkdir(parents=True,exist_ok=True)
    receipt=root/f'worker-{args.worker:03d}-of-{args.workers:03d}.json'
    if receipt.exists(): raise FileExistsError('Worker already completed; validate its receipt before relaunch')
    started=time.monotonic();totals={s:dict(blocks=0,positions=0) for s in ('train','screen')};files=[]
    for i in range(args.worker,len(index['files']),args.workers):
        entry=index['files'][i];record=prepare_file(args.source_root,root,entry)
        for split in totals:
            for key in totals[split]:totals[split][key]+=record['outputs'][split][key]
        files.append(i)
        if len(files)%64==0: print(json.dumps(dict(worker=args.worker,files=len(files),seconds=time.monotonic()-started)),flush=True)
    result=dict(schema=SCHEMA,index_sha256=digest(args.index),worker=args.worker,workers=args.workers,
                files=files,totals=totals,seconds=time.monotonic()-started)
    with receipt.open('x') as f:json.dump(result,f)
    print('CACHE_WORKER_READY',json.dumps({k:v for k,v in result.items() if k!='files'}),flush=True)


if __name__=='__main__':main()

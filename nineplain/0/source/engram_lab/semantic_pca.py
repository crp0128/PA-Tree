"""Frozen token-semantic PCA artifacts, independent of response feature collection."""
import argparse
import json
from pathlib import Path
import time
import torch
from .phase1_io import atomic_json
from .top16_cache import digest


def project_embedding(weight,dimensions=64,oversample=16,iterations=2):
    if weight.ndim!=2 or min(weight.shape)<=dimensions or dimensions<1:
        raise ValueError('PCA dimensions must be smaller than both embedding dimensions')
    x=weight.detach().float();q=min(dimensions+oversample,min(x.shape))
    if not torch.isfinite(x).all():raise ValueError('Nonfinite frozen embedding')
    torch.manual_seed(42)
    _,s,v=torch.pca_lowrank(x,q=q,center=True,niter=iterations)
    center=x.mean(0);projection=v[:,:dimensions].contiguous()
    # Randomized U*S is a range-truncated approximation; project all rows onto V.
    embedding=(x@projection-center@projection).contiguous()
    orthogonal=float((projection.T@projection-torch.eye(dimensions,device=x.device)).abs().max())
    check=(x[:32]-center)@projection
    error=float((check-embedding[:32]).abs().max())
    if orthogonal>1e-4 or error>max(.001,float(check.abs().max())*.001):
        raise ValueError('PCA projection consistency check failed')
    return dict(embedding=embedding.to(torch.bfloat16),projection=projection,center=center),dict(orthogonality_max_abs=orthogonal,
                projection_max_abs=error,singular_values=s[:dimensions].tolist(),q=q,iterations=iterations)


def main():
    parser=argparse.ArgumentParser()
    for name in ('weights','weight-sha256','tensor','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--threads',type=int,default=16);args=parser.parse_args()
    from safetensors import safe_open
    from safetensors.torch import save_file
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(args.threads)
    if digest(args.weights)!=args.weight_sha256:raise ValueError('Frozen embedding shard identity mismatch')
    print('PCA_SOURCE_VERIFIED',flush=True);started=time.monotonic()
    with safe_open(args.weights,framework='pt',device='cpu') as f:weight=f.get_tensor(args.tensor)
    if tuple(weight.shape)!=(248320,5120):raise ValueError('Unexpected teacher vocabulary/hidden shape')
    values,checks=project_embedding(weight)
    temporary=output.with_suffix('.safetensors.partial');save_file(values,str(temporary));temporary.rename(output)
    atomic_json(output.with_suffix('.json'),dict(schema='engram-frozen-semantic-pca64-v1',sha256=digest(output),source_sha256=args.weight_sha256,
                source_tensor=args.tensor,source_shape=list(weight.shape),embedding_shape=list(values['embedding'].shape),
                dtype='BF16',seed=42,centered=True,code_sha256=digest(__file__),checks=checks,seconds=time.monotonic()-started))
    print('PCA_ARTIFACT_READY',str(output),flush=True)


if __name__=='__main__':main()

"""Deploy the teacher CDF interval calibrator in the existing fixed-node selector."""

import math

import numpy as np
import torch

import j5_branch_anchor_audit as branch_audit
import j5_tree_exact_budget as exact
from cdf_dispatch import CdfRouter, feature_rows
from engram_lab.tree_candidates import ranked_prefix_tree
from engram_lab.universal_teacher import normalized_base


VOCAB_ID_SCALE = 250_000


def sigmoid(x):
    return 1. / (1. + np.exp(-x.clip(-60, 60)))


def affine(features, weights):
    hidden = features @ weights['0.weight'].T + weights['0.bias']
    hidden *= sigmoid(hidden)
    return (hidden @ weights['2.weight'].T + weights['2.bias']).squeeze(-1)


def interval_probabilities(features, base_logits, tokens, depth, draws, mix, scale, weights, delta=None):
    order = np.argsort(tokens,axis=1)
    sorted_ids = np.take_along_axis(tokens,order,axis=1)
    ordered = np.take_along_axis(features[:,:16,:],order[:,:,None],axis=1)
    prior = np.exp(base_logits-base_logits.max(axis=1,keepdims=True))
    prior /= prior.sum(axis=1,keepdims=True)
    visible = np.take_along_axis(prior[:,:16],order,axis=1)
    missing = prior[:,16:]
    lower = np.pad(sorted_ids,((0,0),(1,0)))
    upper = np.pad(sorted_ids,((0,0),(0,1)),constant_values=VOCAB_ID_SCALE)
    branches = ordered[:,:,-3:]
    gap_features = np.stack((
        np.log1p(lower)/13, np.log1p(upper)/13, np.log1p(np.maximum(upper-lower-1,0))/13,
        lower/VOCAB_ID_SCALE, upper/VOCAB_ID_SCALE,
        np.broadcast_to(np.linspace(0,1,17),lower.shape),np.broadcast_to(missing,lower.shape),
        np.broadcast_to(depth[:,None]/6,lower.shape),
        np.pad(visible,((0,0),(1,0))),np.pad(visible,((0,0),(0,1))),
    ),axis=-1)
    gap_features = np.concatenate((gap_features,np.pad(branches,((0,0),(1,0),(0,0))),
                                   np.pad(branches,((0,0),(0,1),(0,0)))),axis=-1).astype(np.float32)
    defined = upper>lower+1
    defined[:,0] = upper[:,0]>0
    defined[:,-1] = True
    token_logits = np.log(visible.clip(1.e-8,1)) + 4*np.tanh(affine(ordered,weights['token_net']))
    gap_logits = np.log(missing.clip(1.e-8,1)) - np.log(defined.sum(axis=1,keepdims=True))
    gap_logits = gap_logits.astype(np.float32) + affine(gap_features,weights['gap_net'])
    gap_logits[~defined] = -np.inf
    joint = np.empty((len(depth),33),dtype=np.float32)
    joint[:,::2],joint[:,1::2] = gap_logits,token_logits
    if delta is not None:
        logits,mode,which=delta
        z=np.take_along_axis(logits[:,:16],order,axis=1)
        if mode in ('L4','L5','L5CE'):
            old=joint[:,1::2].copy()
            new=old+z if mode=='L4' else z
            if 'mix' in which:new=.5*(new+old)
            def lse(a):
                m=a.max(axis=1,keepdims=True)
                return m+np.log(np.exp(a-m).sum(1,keepdims=True))
            fixed=new-lse(new)+lse(old)
            joint[:,1::2]=np.where(depth[:,None]==0,old,fixed) if which.endswith('off') else fixed
        else:
            if which.endswith('off'):
                logits[depth==0,:]=0.
                z[depth==0,:]=0.
            joint[:,::2]+=logits[:,16:]
            joint[:,1::2]+=z
    model = np.exp(joint-joint.max(axis=1,keepdims=True))
    model /= model.sum(axis=1,keepdims=True)
    cdf = model.cumsum(axis=1)
    token = model[:,1::2]
    compatibility = sigmoid((cdf[:,1::2]-draws[:,None])/scale) - sigmoid((cdf[:,:-1:2]-draws[:,None])/scale)
    amount = np.where(depth[:,None]<4,mix,0)
    p = np.empty_like(token)
    np.put_along_axis(p,order,token+amount*(compatibility-token),axis=1)
    return p


def array_weights(state):
    return {head:{k.split('.',1)[1]:v.float().numpy() for k,v in state.items() if k.startswith(head+'.')}
            for head in ('token_net','gap_net')}


class IntervalRouter(CdfRouter):
    def __init__(self, checkpoint, report, backbone, temperature, selector):
        state=torch.load(str(checkpoint),map_location='cpu',weights_only=True)
        self.weights={arm:array_weights(weights) for arm,weights in state.items()}
        self.mix,self.scale=map(float,report['arms']['e4'][backbone]['selected'].split('/'))
        self.selector=selector
        self.temperature=temperature

    def install(self,device):
        self.nets={}

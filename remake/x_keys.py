"""Lookup probabilities of a sampled ID given a proposed interval and external token evidence."""
import torch
K=32
def keys(lo,prob,adjust,signed,seen):
    # Width gets finer resolution at small probability. Midpoint is on the absolute ID CDF.
    m=((lo+prob*.5)*K).long().clamp(0,K-1)
    w=(prob.clamp(0.,1.).sqrt()*K).long().clamp(0,K-1)
    edge=w*K+m
    sign=(signed>-.75).long()+(signed>.75).long()
    history=(seen>.5).long()+(seen>1.5).long()+(seen>3.5).long()
    lexical=sign*4+history
    relative=(adjust<-.75).long()+2*(adjust>.35).long()+ (adjust>1.75).long()
    return edge,lexical,relative
def index(slot,edge,lexical,relative):
    if slot=='plain':return edge
    if slot=='lexical':return 12*edge+lexical
    if slot=='change':return 4*edge+relative
    if slot=='joint':return 48*edge+relative*12+lexical
    raise ValueError(slot)
sizes={'plain':1,'lexical':12,'change':4,'joint':48}

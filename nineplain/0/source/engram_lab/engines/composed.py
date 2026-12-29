"""Conditional DSpine export; existing native and Engram paths stay unchanged."""
import torch
from .dspine import DSpineProposer
from ..conditional_selection import ConditionalRows


class ComposedDSpineProposer(DSpineProposer):
    score_mode = 'unary'

    def propose(self,seq,kv,native=False):
        if native or self.score_mode == 'unary':return super().propose(seq,kv,native)
        if self.score_mode != 'conditional':raise ValueError('Unknown correction composition')
        c,u,t = self.block(torch.tensor(seq,device=self.device),
                           torch.tensor([len(seq)-1],device=self.device),kv,return_conditional=True)
        return c[0],ConditionalRows(u[0],t[0])

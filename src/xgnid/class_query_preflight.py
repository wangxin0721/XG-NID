"""Frozen-score correction arms and aligned Packet inputs for the 1A preflight."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .packet_pooling import ordered_softmax


ARMS = ('Q0', 'Q1', 'Q2')
TOKEN_WIDTH = 75  # 64 H2 delta, 4 directions, 3 values, 3 masks, 1 window order


class Transitions(NamedTuple):
    packet_ptr: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    lengths: torch.Tensor
    direction: torch.Tensor   # [edges, 2], values 0/1 or -1 if unavailable
    values: torch.Tensor      # [edges, 3], retained time and payloads, NaN if absent
    known: torch.Tensor       # [edges, 3], false for absent or ambiguous zero
    two_left: torch.Tensor    # left edge of each contiguous pair

    def to(self, device):
        return Transitions(*(v.to(device) for v in self))


def validate_transitions(layout):
    ptr, src, dst, lengths, direction, values, known, two_left = layout
    edges = len(src)
    if not (ptr.shape == (len(lengths)+1,) and ptr[0]==0 and bool((ptr.diff()>=0).all())
            and bool((lengths>=0).all()) and int(lengths.sum())==edges and dst.shape==src.shape
            and direction.shape==(edges,2) and values.shape==known.shape==(edges,3) and known.dtype==torch.bool):
        raise ValueError('Transition layout dimensions differ')
    groups = torch.repeat_interleave(torch.arange(len(lengths),device=lengths.device),lengths)
    if not (bool((src>=ptr[groups]).all()) and bool((dst<ptr[groups+1]).all())
            and torch.equal(dst,src+1) and bool((src.diff()>0).all())):
        raise ValueError('Adjacent transition crosses a sample or has invalid endpoints')
    actual = torch.where((dst[:-1]==src[1:]) & (groups[:-1]==groups[1:]))[0]
    if not torch.equal(actual,two_left):
        raise ValueError('Two-step transition crosses a gap or a sample')
    if not (bool(((direction>=-1)&(direction<=1)).all())
            and bool((torch.isfinite(values[known]) & values[known].gt(0)).all())):
        raise ValueError('Observed edge metadata has invalid values')
    return groups


def window_tokens(nodes, layout, include_two_step=False):
    """Encode real steps, optionally appending only shared-endpoint two-step pairs."""
    groups = validate_transitions(layout)
    if nodes.shape != (int(layout.packet_ptr[-1]),64) or not bool(torch.isfinite(nodes).all()):
        raise ValueError('H2 nodes disagree with the Packet layout')

    def encode(src,dst,direction,values,known,two_step):
        defined = (direction>=0).all(1)
        categories = 2*direction[:,0]+direction[:,1]
        categories = F.one_hot(categories.clamp_min(0),4).to(nodes.dtype) * defined[:,None]
        # Numeric filler is paired with its validity mask and is never an observed zero.
        values = torch.where(known,values,0).log1p().to(nodes.dtype)
        return torch.cat((nodes[dst]-nodes[src],categories,values,known.to(nodes.dtype),
                          nodes.new_full((len(src),1),two_step)),dim=1)

    token = encode(layout.src,layout.dst,layout.direction,layout.values,layout.known,0)
    if not include_two_step or not len(layout.two_left):
        return token,groups,layout.lengths
    left,right = layout.two_left,layout.two_left+1
    a,b = layout.values[left],layout.values[right]
    a_known,b_known = layout.known[left],layout.known[right]
    two = encode(layout.src[left],layout.dst[right],torch.stack((layout.direction[left,0],layout.direction[right,1]),1),
                 torch.stack((a[:,0]+b[:,0],a[:,1],b[:,2]),1),
                 torch.stack((a_known[:,0]&b_known[:,0],a_known[:,1],b_known[:,2]),1),1)
    owners = torch.cat((groups,groups[left]))
    order = owners.argsort(stable=True)
    return torch.cat((token,two))[order],owners[order],torch.bincount(owners,minlength=len(layout.lengths))


class QueryCorrection(nn.Module):
    """Q1/Q2 share trainable tensor shapes; Q2 adds a fixed class code to each query."""
    def __init__(self, arm, seed=42):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Unknown query correction arm')
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if arm!='Q0':
                self.key = nn.Linear(TOKEN_WIDTH,32)
                self.value = nn.Linear(TOKEN_WIDTH,32)
                self.queries = nn.Parameter(torch.randn(2,32)/math.sqrt(32))
            self.correction = nn.Sequential(nn.Linear(16 if arm=='Q0' else 96,32),nn.GELU(),nn.Linear(32,8))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def retrieve(self, candidates, tokens, groups, lengths):
        query = self.queries.expand(len(lengths),-1,-1)
        if self.arm=='Q2':
            query = query + F.one_hot(candidates,32).to(query.dtype)
        score = (self.key(tokens)[:,None,:] * query[groups]).sum(-1)/math.sqrt(32)
        weights = ordered_softmax(score,groups,lengths)
        values = weights.unsqueeze(-1)*self.value(tokens).unsqueeze(1)
        return torch.segment_reduce(values.flatten(1),'sum',lengths=lengths,axis=0),weights

    def forward(self, ordered, flow, candidates, tokens, groups, lengths, has_step):
        if ordered.shape!=flow.shape or ordered.shape!=(len(lengths),8) or has_step.shape!=(len(lengths),):
            raise ValueError('Expected aligned eight-class scores and evidence coverage')
        x = [ordered,flow]
        if self.arm!='Q0':
            read, _ = self.retrieve(candidates,tokens,groups,lengths)
            x.extend((F.one_hot(candidates,8).flatten(1).to(flow.dtype),read))
        delta = self.correction(torch.cat(x,dim=1))
        # Gate only on observed transition availability. Inference accepts no labels.
        return torch.where(has_step[:,None],ordered+delta,ordered)

"""Compare independent length proxies on pinned training graphs. No upstream files opened."""
from collections import Counter
from typing import NamedTuple

import numpy as np
import torch

from conditional_pair_inputs import TrainingGraphs
from dpti_replay import check
from xgnid.model import FLOW_TO_PACKET, PACKET_TO_PACKET

COLUMNS = dict(packet_counts=[1,4], byte_sums=[2,5])


class Trace(NamedTuple):
    nodes: int
    links: int
    direction: str
    payload: str
    size_pattern: bytes
    ip_sums: tuple
    first: tuple


def inspect(graph):
    n = graph['packet'].x.shape[0]
    container = graph[FLOW_TO_PACKET]
    src, dst = container.edge_index.numpy()
    check(n > 0 and (src==0).all() and np.array_equal(np.sort(dst),np.arange(n)),
          'Incomplete packet ownership')
    attrs = container.edge_attr.numpy()[np.argsort(dst)]
    check(attrs.shape==(n,4),'Invalid packet fields')
    direction, ip, _, payload = attrs.T
    a,b = graph[PACKET_TO_PACKET].edge_index.numpy()
    count = int((b==a+1).sum())
    good_dir = (direction==0)|(direction==1)
    good_size = np.isfinite(payload)&(payload>=0)&(payload==np.floor(payload))
    # A single retained node has no transition. Missing values must not look like observed zeros.
    if n>1:
        check(good_dir.all() and good_size.all(), 'Unexpected unavailable multi-packet fields')
    first = ()
    if n>1:
        first = (float(direction[0]), float(np.log1p(float(payload[0]))),
                 float(direction[0]!=direction[1]),
                 abs(float(np.log1p(float(payload[1]))-np.log1p(float(payload[0])))))
    sums = ()
    if good_dir.all() and np.isfinite(ip).all() and (ip>=0).all() and (ip==np.floor(ip)).all():
        sums = tuple(float(ip[direction==j].sum(dtype=np.float64)) for j in range(2))
    d = ''.join('1' if v else '0' for v in direction) if good_dir.all() else '?'
    mask = ''.join('1' if v else '0' for v in payload) if good_size.all() else '?'
    return Trace(n,count,d,mask,payload.tobytes() if good_size.all() else b'',sums,first)


class Graphs(TrainingGraphs):
    def __init__(self,repo,rows):
        super().__init__(repo,rows)
        self.trace = []

    def load(self,row):
        g = super().load(row)
        self.trace.append(inspect(g))
        return g


def first_fields(trace, n, meta, matched):
    idx = torch.where(matched)[0]
    check((n[idx]>=2).all(), 'Short flow in first table')
    raw = torch.tensor([trace[i].first for i in idx.tolist()],dtype=torch.double)
    first_edge = meta[(n.cumsum(0)-n)[idx]]
    code = first_edge[:,:4].argmax(1)
    check(raw.shape==(len(idx),4) and torch.isfinite(raw).all()
          and torch.equal(raw[:,0],(code//2).double())
          and torch.equal(raw[:,2],(code//2!=code%2).double())
          and torch.equal(raw[:,3].float(),first_edge[:,5].abs()), 'First-edge metadata alignment')
    return raw


def concentration(patterns):
    freq = Counter(patterns)
    top = max(freq.values(),default=0)
    return dict(distinct=len(freq),modal_count=top,modal_share=top/len(patterns) if patterns else None)


def length_trace(trace,flow,n,meta,inputs):
    # Keep only aggregate indicators, never serialize packet sizes, deltas or original vectors.
    _,groups,labels,folds,mapping,_,_,_,_ = inputs
    y,w,fold = np.asarray(labels),n.numpy(),folds.numpy()
    nodes = np.array([t.nodes for t in trace])
    links = np.array([t.links for t in trace])
    check(len(nodes)==len(w) and np.array_equal(nodes-1,links) and np.array_equal(links,w),
          'Missing or repeated forward links relative to historical chains')
    f = flow.numpy()
    counts = f[:,COLUMNS['packet_counts']]
    valid = ((counts>=0)&(np.floor(counts)==counts)).all(1)
    total = counts.sum(1)
    direction = [t.direction for t in trace]
    actual = np.array([[d.count('0'),d.count('1')] for d in direction])
    same_dir = (counts==actual).all(1)&valid
    ip = np.array([t.ip_sums or (-1.,-1.) for t in trace])
    ip_ok = (ip>=0).all(1)
    same_ip = ip_ok & (f[:,COLUMNS['byte_sums']]==ip).all(1)
    off = w.cumsum()-w
    gaps = meta[:,4].contiguous().numpy()
    timing = [gaps[i:i+nwin].tobytes() for i,nwin in zip(off,w)]
    shape = [(t.direction,t.size_pattern,timing[i]) if t.direction!='?' and t.size_pattern else None
             for i,t in enumerate(trace)]
    # Same-length B-to-C repeats include cross-class patterns. No selection by C labels.
    b_shapes = {shape[i] for i in np.flatnonzero(fold==3)} - {None}
    b_nine = {shape[i] for i in np.flatnonzero((fold==3)&(y==3)&(w==9))} - {None}
    def describe(mask):
        ids = np.flatnonzero(mask)
        def num(z):
            return int((mask & z).sum())
        dir_counts = Counter(direction[i] for i in ids if direction[i]!='?')
        pay_counts = Counter(trace[i].payload for i in ids if trace[i].payload!='?')
        def top(counter):
            return sorted(counter.items(),key=lambda x:(-x[1],x[0]))[:3]
        return dict(total=len(ids),groups=len({groups[i] for i in ids}),matched=num(mapping.numpy()>=0),
            count_unusable=num(~valid),candidate_less=num(valid&(total<nodes)),
            candidate_equal=num(valid&(total==nodes)),candidate_more=num(valid&(total>nodes)),
            count_direction_agree=num(same_dir),ip_available=num(ip_ok),byte_sum_agree=num(same_ip),
            candidate_ten=num(valid&(total==10)),nodes_ten=num(nodes==10),forward_nine=num(links==9),
            valid_nine=num(w==9),ten_to_nine=num(valid&(total==10)&(w==9)),
            candidate_count_hist_0_20_plus=np.bincount(np.minimum(total[mask&valid],21).astype(int),
                                                       minlength=22).tolist(),
            windows_0_to_19=np.bincount(w[mask],minlength=20).tolist(),
            direction_top=[list(v) for v in top(dir_counts)],
            payload_nonzero_mask_top=[list(v) for v in top(pay_counts)],
            all_one_direction=sum(f for d,f in dir_counts.items() if len(set(d))==1),
            all_zero_payload=sum(f for d,f in pay_counts.items() if '1' not in d),
            missing_direction=len(ids)-sum(dir_counts.values()),missing_payload=len(ids)-sum(pay_counts.values()),
            size_sequence=concentration([trace[i].size_pattern for i in ids if trace[i].size_pattern]),
            interval_sequence=concentration([timing[i] for i in ids if w[i]]),
            full_pattern=concentration([shape[i] for i in ids if shape[i] is not None]),
            seen_in_B=sum(int(shape[i] in b_shapes) for i in ids) if not (fold[mask]!=4).any() else None,
            seen_in_B_recon_nine=sum(int(shape[i] in b_nine) for i in ids)
                                 if not (fold[mask]!=4).any() else None)

    slices = dict(all=w>=0,Recon=y==3,zero=(y==3)&(w==0),one=(y==3)&(w==1),
                  nine=(y==3)&(w==9),other_multi=(y==3)&(w>=2)&(w!=9),
                  non_recon_nine=(y!=3)&(w==9))
    return {key:{tag:describe(take&mask) for tag,mask in slices.items()}
            for key,take in [('train',fold>=0),('A',fold<3),('B',fold==3),('C',fold==4)]}

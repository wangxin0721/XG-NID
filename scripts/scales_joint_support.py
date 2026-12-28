"""Structural support is fixed before fitting. Pairing uses no labels or scores."""
import hashlib
from typing import NamedTuple

import numpy as np
import torch

from directional_joint_data import FP
from dpti_replay import check
from evidence_scale_match import matching, partners

SUPPORT = ("p1", "p2", "p3", "full2", "full3", "mixed2", "mixed3")
COLUMNS = SUPPORT+("layout", "template", "donor", "swap")


class Plan(NamedTuple):
    table: np.ndarray
    donor: np.ndarray
    swap: np.ndarray


def description(table, packets):
    return dict(flows=len(table), packets=int(packets),
                sha256=hashlib.sha256(table.astype("<i4").tobytes()).hexdigest(),
                counts=dict(zip(SUPPORT,table[:,:len(SUPPORT)].sum(0).tolist())))


def structure(graphs, stop, validation=False):
    flags, layouts = [], []
    for start in range(0, graphs.size, 512):
        stop()
        (batch, t, edges), _ = graphs.batch(range(start, min(start+512, graphs.size)), "cpu")
        src, dst, _, lengths = edges
        g, a = t.owner, t.x[:,3].bool()
        check(torch.equal(src, torch.where(g[1:] == g[:-1])[0]) and torch.equal(dst, src+1)
              and torch.equal(batch["packet"].ptr.diff(), lengths+1), "Incomplete chronological chain")
        def any_at(mask):
            return torch.bincount(g[mask], minlength=batch.num_graphs)>0
        full, mixed, exists = [], [], [any_at(a)]
        for j in (1,2):
            valid = (g == g.roll(j)) & (torch.arange(len(g)) >= j)
            count = sum(a.roll(i).long() for i in range(j+1))
            exists.append(any_at(valid & (count > 0)))
            full.append(any_at(valid & (count == j+1)))
            mixed.append(any_at(valid & (count > 0) & (count <= j)))
        flags.append(torch.stack(exists+full+mixed,1).int().numpy())
        if validation:
            r = batch[FP]
            layout = torch.empty_like(r.edge_attr)
            layout[r.edge_index[1]] = r.edge_attr
            check(torch.equal(layout[:,0].long(), t.d) and torch.equal(layout[:,3]>0,a), "Layout drift")
            layouts.append(layout.long().numpy())
    table = np.concatenate(flags)
    v = graphs.v
    if not validation:
        return None, description(table, v["n"].sum())
    inputs = dict(n=v["n"].numpy(), layout=np.concatenate(layouts), hist=v["x"][:,4:].numpy(),
                  protocol=v["flow"][:,77:82].numpy())
    meta = dict(group=graphs.groups.numpy(), fold=np.zeros(len(table),dtype=int))
    info, swap, donor = matching(inputs, meta, stop)
    table = np.column_stack([table]+[info[k] for k in COLUMNS[len(SUPPORT):]]).astype("<i4")
    return Plan(table, donor, swap), description(table, v["n"].sum())


def validate_flags(cfg, rows, table):
    n, h, dual = rows[:,2:5].T
    check(table.shape==(len(rows),len(COLUMNS)) and table.dtype==np.dtype("<i4")
          and table.min()>=0 and table[:,:len(SUPPORT)].max()<=1, "Support schema")
    a, b, c, f2, f3, m2, m3, layout, template, donor, swap = table.T
    check(np.array_equal(a,h>0) and np.array_equal(b,(n>=2)&(h>0))
          and np.array_equal(c,(n>=3)&(h>0)) and np.array_equal(b,f2|m2)
          and np.array_equal(c,f3|m3) and np.array_equal(m2,(h>0)&(h<n))
          and np.array_equal(m3,(h>0)&(h<n)&(n>=3)) and (f3<=f2).all()
          and not f2[h<2].any() and not f3[h<3].any(), "Impossible support")
    check(np.array_equal(donor,partners(np.zeros(len(n),int),rows[:,1],layout,template))
          and swap.max()<=4 and not swap[h<2].any() and not (swap[n<6]>=2).any(),
          "Invalid content matching")
    for key, parent in ((layout, (n*21+h)*2+dual), (template, layout)):
        codes, first = np.unique(key,return_index=True)
        check(np.array_equal(codes, np.arange(len(codes))) and (np.diff(first)>0).all()
              and np.array_equal(parent[first[key]],parent), "Non-nested matching strata")
    check(description(table,n.sum())==cfg["support"]["val"], "Support binding")


def masks(rows, flags):
    n, h, unique = rows[:,2], rows[:,3], rows[:,6]==1
    _, p2, p3, f2, f3, m2, m3, lay, template, donor, swap = flags.T
    matched = donor != np.arange(len(n))
    # This is a reporting stratum only, never a donor-selection rule.
    y = rows[:,0]
    lo = np.full(len(n),8)
    hi = np.full(len(n),-1)
    np.minimum.at(lo,lay,y)
    np.maximum.at(hi,lay,y)
    diverse = matched & (lo[lay]!=hi[lay])
    other = (n!=10)&(n!=20)
    result = dict(ten=n==10, twenty=n==20, other=other, multi=n>=3, two=n==2, one=n==1,
                  partial=(h>0)&(h<n), full=h==n, empty=h==0, dual=rows[:,4]==1,
                  p2=p2==1,p3=p3==1, full2=f2==1,full3=f3==1,mixed2=m2==1,mixed3=m3==1,
                  p2_other=(p2==1)&other,p3_other=(p3==1)&other,unique_template=unique,
                  two_payload=(n==2)&(h>0),two_empty=(n==2)&(h==0),
                  donor=matched,mixed_layout=diverse, matched_other=diverse&other,
                  matched2=diverse&other&(p2==1),matched3=diverse&other&(p3==1),
                  swap=swap>0,interior=swap>=2,fixed_pairs=swap>=3,fixed_margins=swap==4)
    return result

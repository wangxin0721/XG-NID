"""Private matching keys. Only ordinal equivalence classes and support indicators leave the host."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch

from directional_loo_checks import chronological
from dpti_replay import check
from xgnid.directional_loo import local_inputs
from xgnid.model import FLOW_TO_PACKET


def inspect(batch):
    t = local_inputs(batch)
    src, dst, meta, lengths = chronological(batch)
    n = batch["packet"].ptr.diff()
    check(torch.equal(src, torch.where(t.owner[1:] == t.owner[:-1])[0])
          and torch.equal(dst, src+1) and torch.equal(lengths+1, n)
          and torch.isfinite(meta).all(), "Invalid chronological edges")
    return t, n, (src, dst, meta, lengths)


def extract(batch):
    t, n, _ = inspect(batch)
    fp = batch[FLOW_TO_PACKET]
    a = torch.empty_like(fp.edge_attr)
    a[fp.edge_index[1]] = fp.edge_attr
    check(torch.equal(a[:, 0].long(), t.d), "Layout misalignment")
    return dict(n=n.numpy(), layout=a.long().numpy(), hist=t.x[:, 4:].numpy(),
                protocol=t.flow[:, 77:82].contiguous().numpy())


def exchange(layout, tokens):
    """Choose using layout and token equality only, irrespective of activations or labels."""
    n = len(tokens)
    ids = list(range(n))
    loc = defaultdict(list)
    for i, key in enumerate(layout):
        if key[-1]:
            loc[key].append(i)
    def marginal(seq, left, right):
        return sorted(zip(seq[left:n-2+left], seq[right:n-2+right]))
    pairs = sorted(pair for slots in loc.values() for pair in combinations(slots, 2)
                   if tokens[pair[0]] != tokens[pair[1]])
    best, flag = ids, 0
    for i, j in pairs:
        perm = ids.copy()
        perm[i], perm[j] = j, i
        if not flag:
            best, flag = perm, 1
        if i < 2 or j >= n-2:
            continue
        if flag < 2:
            best, flag = perm, 2
        alt = [tokens[k] for k in perm]
        if sorted(zip(tokens, tokens[1:])) == sorted(zip(alt, alt[1:])):
            strict = all(marginal(tokens, u, v) == marginal(alt, u, v)
                         for u, v in combinations(range(3), 2))
            return perm, 4 if strict else 3
    return best, flag


def partners(fold, group, layout, template):
    classes = defaultdict(dict)
    out = np.arange(len(fold), dtype="<i4")
    for i, (f, ell, key) in enumerate(zip(fold, layout, template)):
        classes[f, ell].setdefault(key, []).append(i)
    for table in classes.values():
        if len(table) < 2:
            continue
        choices = list(table.values())
        for j, rows in enumerate(choices):
            for i in rows:
                for step in range(1, len(choices)):
                    pool = choices[(j+step) % len(choices)]
                    match = next((r for r in pool if group[r] != group[i]), None)
                    if match is not None:
                        out[i] = match
                        break
    ok = out != np.arange(len(out))
    check(np.array_equal(fold, fold[out]) and np.array_equal(layout, layout[out])
          and np.all(group[ok] != group[out[ok]]) and np.all(template[ok] != template[out[ok]]),
          "Donor leakage")
    return out


def matching(data, meta, stop):
    sizes = data["n"].astype(int)
    ends = sizes.cumsum()
    starts = ends-sizes
    a = data["layout"]
    hist = data["hist"]
    check(len(a) == len(hist) == ends[-1], "Invalid packet count")
    # Rank local rows once. Integer labels never enter either neural pathway.
    def ranks(matrix):
        x = np.ascontiguousarray(matrix).view("u1")
        return np.unique(x.view("V"+str(x.shape[1])).ravel(), return_inverse=True)[1].ravel()
    lengths, content = ranks(a), ranks(hist)
    slots = [(int(row[0]), bool(row[3])) for row in a]
    order = np.empty(len(a), dtype=np.int64)
    ids = [dict() for _ in range(3)]
    keys = []
    for i, (s, end) in enumerate(zip(starts, ends)):
        if i % 2048 == 0:
            stop()
        local = slots[s:end]
        direction, present = zip(*local)
        layout = list(zip(lengths[s:end].tolist(), present))
        h = content[s:end].tolist()
        perm, strength = exchange(layout, list(zip(lengths[s:end].tolist(), h)))
        order[s:end] = np.asarray(perm)+s
        # Assign ranks in source order. Include the fold to prevent cross-fold lookup.
        context = (int(meta["fold"][i]), data["protocol"][i].tobytes(), tuple(local))
        c = ids[0].setdefault(context, len(ids[0]))
        ell = ids[1].setdefault((c, lengths[s:end].tobytes()), len(ids[1]))
        template = ids[2].setdefault((ell, content[s:end].tobytes()), len(ids[2]))
        keys.append([sum(present), int(len(set(direction)) == 2), c, ell, template, strength])
    names = "filled dual context layout template swap".split()
    info = dict(zip(names, np.array(keys, dtype="<i4").T))
    info.update(meta, n=sizes.astype("u1"))
    partner = partners(meta["fold"], meta["group"], info["layout"], info["template"])
    info["donor"] = partner
    offset = np.arange(len(a))-np.repeat(starts, sizes)
    alternative = np.repeat(starts[partner], sizes)+offset
    for idx in (order, alternative):
        check(np.array_equal(a, a[idx]), "Layout changed during exchange")
    for idx, ok in ((order, info["swap"] > 0), (alternative, partner != np.arange(len(sizes)))):
        changed = np.logical_or.reduceat(content != content[idx], starts)
        check(np.array_equal(changed, ok), "Template exchange mismatch")
    return info, order, alternative

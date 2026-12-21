"""Training-only N0-N6. Label-free reference on A, closed-form probes on B, no C labels."""
import math

import torch
from torch.nn.functional import one_hot

from . import flow_behavior as b

ARMS = tuple('N'+str(i) for i in range(7))
MINIMAL = (1, 2, 4, 5)
REDUCED = (*MINIMAL, *range(6, 18), *range(30, 46))
MODES = {'coarse': (REDUCED, 'coarse'), 'off': (REDUCED, 'off'),
         'exact': (REDUCED, 'exact'), 'full': (tuple(range(82)), 'exact'),
         'minimal': (MINIMAL, 'off')}
RANK_TOL = 1.e-10
TIE = 1.e-12
KEYS = ('structure', 'exact', 'coarse', 'joint_exact', 'joint_coarse')
require = b.require


def buckets(gaps):
    """Edges are log1p(dt) stored as float32. An equality goes into the upper bin."""
    require(torch.isfinite(gaps).all() and (gaps >= 0).all(), 'Invalid edge interval')
    bounds = torch.tensor([math.log(2)*j for j in range(1, 17)], dtype=torch.float32)
    return torch.bucketize(gaps.float().contiguous(), bounds, right=True)


def partners(ids, groups, n, folds):
    require(len(set(ids)) == len(ids) == len(groups) == len(n) == len(folds)
            and (n >= 0).all() and (n < 20).all(), 'Bad training identities or lengths')
    # Key 20 cannot occur in this dataset. It gives singletons their own rotation.
    mapping = b.donors(ids, groups, torch.where(n == 1, 20, n), folds)
    idx = torch.where((n > 0) & (folds >= 3))[0]
    d = mapping[idx]
    require(torch.equal(d.sort().values, idx) and torch.equal(n[idx], n[d])
            and torch.equal(folds[idx], folds[d]) and int((mapping >= 0).sum()) == len(idx)
            and all(groups[i] != groups[j] for i, j in zip(idx.tolist(), d.tolist())),
            'Missing or invalid same-length, cross-group donor')
    return mapping


def strata(meta, n, folds, labels_b):
    """Return opaque C keys, overlap bitmasks (A=1, B=2), and B-only ambiguity flags."""
    require(meta.shape == (int(n.sum()), 7) and len(labels_b) == int((folds == 3).sum())
            and torch.isfinite(meta).all(), 'Bad structure source')
    raw = meta.float()
    require(torch.equal(raw.to(meta.dtype), meta), 'Expected original float32 metadata')
    edge = raw[:, :4].argmax(1).byte().numpy()
    delta = (raw[:, 5]+0.).contiguous().numpy()
    gaps = (raw[:, 4]+0.).contiguous()
    coarse = buckets(gaps).byte().numpy()
    exact = gaps.numpy()
    starts = (n.cumsum(0)-n).tolist()
    lengths = n.tolist()

    def keys(i):
        part = slice(starts[i], starts[i]+lengths[i])
        shape = (lengths[i], edge[part].tobytes(), delta[part].tobytes())
        t, c = exact[part].tobytes(), coarse[part].tobytes()
        return shape, t, c, (shape, t), (shape, c)

    seen = [{} for _ in KEYS]
    mixed = {}
    for bit, mask in ((1, folds < 3), (2, folds == 3)):
        for j, i in enumerate(torch.where(mask)[0].tolist()):
            if not lengths[i]:
                continue
            key = keys(i)
            for table, k in zip(seen, key):
                table[k] = table.get(k, 0) | bit
            if bit == 2:
                mixed[key[0]] = mixed.get(key[0], 0) | (1 << int(labels_b[j]))
    catalog = [{} for _ in KEYS]
    records = []
    for i in torch.where(folds == 4)[0].tolist():
        if not lengths[i]:
            records.append(None)
            continue
        key = keys(i)
        codes = [table.setdefault(k, len(table)) for table, k in zip(catalog, key)]
        records.append(dict(key=codes, seen=[d.get(k, 0) for d, k in zip(seen, key)],
                            mixed_B=(mixed.get(key[0], 0) & 10) == 10))
    return records


def mean_distance(reference, query):
    """Exact marginal E|query-X| by column, using sorted sums instead of an n-by-n matrix."""
    require(reference.ndim == query.ndim == 2 and reference.shape[1] == query.shape[1]
            and len(reference) > 0, 'Bad marginal shape')
    size = len(reference)
    result = torch.empty_like(query)
    for i in range(0, reference.shape[1], 8):
        sl = slice(i, i+8)
        values = reference[:, sl].T.sort(dim=1).values.contiguous()
        prefix = torch.cat((values.new_zeros(len(values), 1), values.cumsum(1)), 1)
        q = query[:, sl].T.contiguous()
        lower = torch.searchsorted(values, q)
        sums = (2*lower-size)*q + prefix[:, -1:] - 2*prefix.gather(1, lower)
        result[:, sl] = sums.T/size
    return result


def decompose(p_a, u_a, p, u, donor):
    """Use A's independent marginals. Only the centered interaction gets a donor."""
    require(p_a.shape == u_a.shape and p.shape == u.shape and donor.shape == (len(p),),
            'Misaligned deviations')
    p_term = mean_distance(u_a, torch.cat((p_a, p)))
    constant = p_term[:len(p_a)].mean(0)
    left = p_term[len(p_a):]-constant
    right = mean_distance(p_a, u)
    additive = left+right
    aligned = (p-u).abs()
    wrong = additive+((p-u[donor]).abs()-(left+right[donor]))
    return additive, aligned, wrong


def predict_behavior(f, packet, ref):
    """Within one length, no label argument. Clamp only the Flow expectation design."""
    require(ref.any() and (~ref).any(), 'Empty reference or receiver stratum')
    design = b.scale(f, ref).clamp(-6., 6.)
    design -= design[ref].mean(0)
    prior = packet[ref].mean(0)
    mu = prior+design @ b.ridge(design[ref], packet[ref]-prior)
    require(torch.isfinite(mu).all(), 'Unstable A expectation')
    return mu, prior


def packet_fields(meta, timing):
    delta = meta[:, 5:6].double()
    parts = [meta[:, :4].double(), delta, delta.abs()]
    if timing == 'coarse':
        parts.append(buckets(meta[:, 4:5]).double())
    elif timing == 'exact':
        parts.append(meta[:, 4:5].double())
    else:
        require(timing == 'off', 'Unknown exposure')
    return torch.cat(parts, 1)


def expectation_errors(p, mu, base, width):
    def mse(x):
        return (p-x).square().view(-1, width).mean(0)
    err, null = mse(mu), mse(base)
    channels = {'direction': slice(0, 4), 'signed_payload': 4, 'abs_payload': 5}
    if width == 7:
        channels['timing'] = 6
    return {k: dict(flow_mse=float(err[v].mean()), length_mse=float(null[v].mean()))
            for k, v in channels.items()}


def blocks(flow, n, meta, folds, mapping, single, mode):
    """Only genuine edges enter the expectation and projection. Pad after computing both."""
    columns, timing = MODES[mode]
    f = flow[:, list(columns)].double()
    f = f.sign()*f.abs().log1p()
    fields = packet_fields(meta, timing)
    width = fields.shape[1]
    support = (n == 1) if single else (n >= 2)
    idx = torch.where(support & (folds >= 3))[0]
    require(len(idx) > 0 and (mapping[idx] >= 0).all(), 'No paired support')
    pos = torch.full_like(n, -1)
    pos[idx] = torch.arange(len(idx))
    start = n.cumsum(0)-n
    max_n = 1 if single else 19
    data = torch.zeros(5, len(idx), max_n*width, dtype=torch.double)
    errors = {}
    for size in sorted(set(n[support].tolist())):
        rows = torch.where(n == size)[0]
        ref = folds[rows] < 3
        recv = rows[~ref]
        held = folds[recv] == 4
        require(held.any() and (~held).any(), 'Length lacks B or C support')
        values = fields[start[rows, None]+torch.arange(size)].flatten(1)
        means, base = predict_behavior(f[rows], values, ref)
        p, u = values[~ref], means[~ref]
        # Rows are sorted by global ID position, not by label or feature.
        donor = torch.searchsorted(recv, mapping[recv])
        require(torch.equal(recv[donor], mapping[recv]) and torch.equal(held[donor], held),
                'Donor crossed partitions')
        extras = decompose(values[ref], means[ref], p, u, donor)
        for target, src in zip(data, (p, u, *extras)):
            target[pos[recv], :size*width] = src
        errors[str(size)] = dict(A=int(ref.sum()), B=int((~held).sum()), C=int(held.sum()),
                                 mse=expectation_errors(p[held], u[held], base, width))
    p, u, add, aligned, wrong = data
    timeless = p.view(len(idx), max_n, width)[:, :, :6].flatten(1)
    require(torch.isfinite(data).all(), 'Non-finite block')
    return idx, f[idx], timeless, p, u, (add, aligned, wrong), errors


def readout(x, fit, target):
    require(len(target) == int(fit.sum()) and fit.any() and (~fit).any(), 'Bad B-only labels')
    design = b.scale(x, fit)
    center = target.mean(0)
    xb = design[fit]
    scores = center + design[~fit] @ b.ridge(xb, target-center)
    singular = torch.linalg.svdvals(xb)
    diag = dict(width=x.shape[1], varying=int((x[fit].std(0, unbiased=False) >= 1e-10).sum()),
                rank=int((singular > RANK_TOL*singular[0]).sum()))
    return scores, diag


def probe(flow, n, meta, folds, mapping, single, mode, labels_b):
    """Predict in C order, accepting only B labels for the requested support."""
    idx, f, timeless, p, u, extra, errors = blocks(flow, n, meta, folds, mapping, single, mode)
    fit = folds[idx] == 3
    lengths = n[idx]
    require(labels_b.shape == (int(fit.sum()),) and labels_b.dtype == torch.long,
            'Wrong B target size')
    target = one_hot(labels_b, 8).double()
    hist = torch.bincount(8*lengths[fit]+labels_b, minlength=160).view(20, 8).double()
    counts = hist[lengths[~fit]]
    require((counts.sum(1) > 0).all(), 'Missing B length')
    votes = counts/counts.sum(1, keepdim=True)
    length = one_hot(lengths, 20).double()
    public = torch.cat((length, f, u, p), 1)
    outputs, designs = [votes], {}
    for arm, parts in zip(ARMS[1:], ((length, timeless), (length, p), (length, f, u),
                                     (public, extra[0]), (public, extra[1]), (public, extra[2]))):
        scores, designs[arm] = readout(torch.cat(parts, 1), fit, target)
        outputs.append(scores)
    result = torch.stack(outputs, 1)
    require(torch.isfinite(result).all() and len({designs[a]['width'] for a in ARMS[4:]}) == 1,
            'Non-finite or mismatched probes')
    if MODES[mode][1] == 'off':
        require(torch.equal(outputs[1], outputs[2]), 'Timeless inputs diverged')
    technical = dict(designs=designs, by_length=errors, B=int(fit.sum()), C=int((~fit).sum()),
                     B_support=hist.sum(0).long().tolist(), B_label_hist=hist.long().tolist())
    return idx[~fit], result, technical

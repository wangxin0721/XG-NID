"""R0-R6 source audit. Only A fits expectations, only B fits the four linear readouts."""
from collections import defaultdict

import numpy as np
import torch
from torch.nn.functional import one_hot

from . import flow_structure as s

PARTS = {'R1': (47, 48, 49, 50, 62, 63), 'R2': tuple(range(51, 61)),
         'R3': (61, 64, 65, 68, 69, 70, 71, 72), 'R4': (66, 67), 'R5': (73, 74)}
ALL = tuple(range(47, 75))
BLOCK = {'R0': s.REDUCED, **PARTS, 'R6': tuple(i for i in ALL if i not in PARTS['R4']), 'P4': ALL}
COLUMNS = {k: (s.REDUCED+v if k != 'R0' else v) for k, v in BLOCK.items()}
GROUPS = tuple(COLUMNS)
ARMS = ('Block', 'Flow', 'N3_exact', 'N3_off')
CONTRASTS = [(g, 'R0') for g in PARTS]+[('R6', 'R0'), ('P4', 'R6')]
TOL = 1.e-9


def rolling_checks(flow):
    """Necessary lower bounds from the public formula. No historical window inferred."""
    s.require(flow.ndim == 2 and flow.shape[1] == 82 and torch.isfinite(flow).all(), 'Bad Flow82')
    checks = {}
    for key, cols in PARTS.items():
        x = flow[:, list(cols)]
        checks[key] = dict(rows=len(x), negative=int((x < 0).any(1).sum()),
                           minimum=x.amin(0).tolist(), maximum=x.amax(0).tolist(),
                           fractional=None if key == 'R4' else int((x != x.floor()).any(1).sum()),
                           over_350=int((x > 350).any(1).sum()) if key in ('R1', 'R3') else None)
    # Protocol indicator, then ACK, FIN, RST, PSH, SYN (forward + reverse).
    contributions = {47: 80, 48: 80, 49: 79, 50: 79, 62: 77, 63: 77}
    terms = {k: (v,) for k, v in contributions.items()}
    for j, start in enumerate((34, 37, 36, 35, 30)):
        for col in (51+2*j, 52+2*j):
            terms[col] = (start, start+8)
    terms.update({73: (1,), 74: (1, 4)})
    bounds = {}
    for col, inputs in terms.items():
        current = flow[:, list(inputs)].sum(1)
        diff = flow[:, col]-current
        bounds[str(col)] = dict(inputs=list(inputs), below=int((diff < 0).sum()),
                                equal=int((diff == 0).sum()), above=int((diff > 0).sum()),
                                current_positive=int((current > 0).sum()),
                                equal_positive=int(((current > 0) & (diff == 0)).sum()))
    return dict(fields=checks, current_term=bounds,
                violations=sum(v['below'] for v in bounds.values()),
                zero_unique_ports=int((flow[:, 61] == 0).sum()))


def overlap(flow, lengths, folds, group):
    """Raw equality, same length. Compare C to A/B only and never export raw keys."""
    matrix = flow[:, list(BLOCK[group])].contiguous().numpy().copy()
    matrix[matrix == 0] = 0  # merge both signs of zero
    index = defaultdict(int)
    out = []
    for part in (0, 1, 2):
        for j in np.flatnonzero(np.where(folds.numpy() < 3, 0, folds.numpy()-2) == part):
            key = (int(lengths[j]), matrix[j].tobytes())
            if part < 2:
                index[key] |= 1 << part
            else:
                out.append(index.get(key, 0))
    return out


def estimate(f, n, folds, fields, idx, single):
    """The A estimate is length-specific. No current receiver edge is added to a readout."""
    span = 1 if single else 19
    width = fields.shape[1]
    result = torch.zeros(len(idx), span*width, dtype=torch.double)
    positions = torch.full_like(n, -1)
    positions[idx] = torch.arange(len(idx))
    start = n.cumsum(0)-n
    counts = {}
    for k in ([1] if single else range(2, 20)):
        rows = torch.where(n == k)[0]
        ref = folds[rows] < 3
        selected = rows[~ref]
        counts[str(k)] = [int(m.sum()) for m in (ref, folds[rows] == 3, folds[rows] == 4)]
        s.require(min(counts[str(k)]) > 0 and (positions[selected] >= 0).all(), 'Missing A/B/C support')
        values = fields[start[rows, None]+torch.arange(k)].flatten(1)
        mu, _ = s.predict_behavior(f[rows], values, ref)
        result[positions[selected], :k*width] = mu[~ref]
    return result, counts


def probe(flow, n, meta, folds, single, group, labels_b):
    mask = n == 1 if single else n >= 2
    idx = torch.where(mask & (folds >= 3))[0]
    fit = folds[idx] == 3
    s.require(labels_b.shape == (int(fit.sum()),) and labels_b.dtype == torch.long, 'B labels only')
    cols = COLUMNS[group]
    x = flow[:, list(cols)].double()
    f = x.sign()*x.abs().log1p()
    size = one_hot(n[idx], 20).double()
    y = one_hot(labels_b, 8).double()
    base = f[idx]
    raw = base[:, [cols.index(i) for i in BLOCK[group]]]
    inputs = [(size, raw), (size, base)]
    for mode in ('exact', 'off'):
        mu, counts = estimate(f, n, folds, s.packet_fields(meta, mode), idx, single)
        inputs.append((size, base, mu))
    scores, designs = [], {}
    for key, features in zip(ARMS, inputs):
        score, designs[key] = s.readout(torch.cat(features, 1), fit, y)
        scores.append(score)
    out = torch.stack(scores, 1)
    s.require(torch.isfinite(out).all(), 'Non-finite linear scores')
    return idx[~fit], out, dict(B=int(fit.sum()), C=int((~fit).sum()), designs=designs, ABC=counts)

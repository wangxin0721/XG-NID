"""Masked, direction-preserving local messages. No classifier or labels in construction."""
from collections import defaultdict
import math

import torch
from torch import nn

from . import flow_behavior as behavior
from . import flow_edge_deviation as edge
from .flow_behavior import require, digest

SOURCES = ('template', 'swap', 'reverse', 'separate', 'aligned')
MODES = ('mean', 'shuffled', 'local')
ARMS = tuple(f'{m}.{k}' for m in MODES for k in SOURCES)
PRIMARY = ('local.template', 'local.swap', 'local.reverse', 'local.separate', 'shuffled.aligned')
MAIN = 'local.aligned'
REPLAY = tuple('fixed.' + k for k in PRIMARY)


def permutation(sid, codes):
    """One permutation for all channels, without crossing a mask or direction state."""
    bins = defaultdict(list)
    for j, code in enumerate(codes):
        bins[code, len(codes) >= 3 and j > 0].append(j)
    order = list(range(len(codes)))
    for positions in bins.values():
        if len(positions) < 2:
            continue
        positions.sort(key=lambda j: (digest(f'42|edge-message|{sid}|{j}'), j))
        for j, k in zip(positions, positions[1:] + positions[:1]):
            order[j] = k
    return order


def conditions(t, delta, swapped):
    """[batch, valid positions, source, signed / magnitude]."""
    signed = torch.stack((t, t-swapped, t-delta.flip(1), t-delta, t-delta), -1)
    mag = signed.abs()
    mag[:, :, 3] = t.abs() + delta.abs()
    return torch.stack((signed, mag), -1)


def geometry(code):
    n = code.shape[1]
    require(n >= 2 and ((code >= 0) & (code < 4)).all(), 'Invalid direction or length')
    p = (2 * torch.arange(n, dtype=torch.double) / (n-1) - 1).expand_as(code)
    src, dst = 2*(code//2)-1, 2*(code % 2)-1
    features = torch.stack((p, p.square(), src, dst, src*dst), 2)
    # Each channel has its own support. Timing starts at the second transition.
    mask = torch.ones((*code.shape, 3), dtype=torch.bool)
    mask[:, 0, 2] = False
    if n == 2:
        mask[:, :, 2] = False
    w = mask.unsqueeze(-1).double()
    centered = features.unsqueeze(2)
    centered = centered - (w*centered).sum(1, keepdim=True)/w.sum(1, keepdim=True).clamp_min(1)
    return torch.cat((w, w*centered), -1)


def encode(values, basis):
    """Return unpooled messages [B,n,36] and the nonredundant pooled coordinates [B,33]."""
    msg = values.unsqueeze(-1)*basis.unsqueeze(-2)    # flow, edge, channel, sign/magnitude, basis
    count = basis[:, :, :, 0].sum(1).clamp_min(1)
    pooled = msg.sum(1)/count[:, :, None, None]
    summary = torch.cat((pooled[:, :, 1, 0], pooled[:, :, :, 1:].flatten(1)), 1)
    return msg.flatten(2), summary


def summarize_block(ids, code, values, errors):
    """One matched length block. Swap assignment moves only residuals, never the geometry."""
    b, n = code.shape
    require(values.shape == (b, n, 5, 3, 2) and len(ids) == b, 'Invalid block layout')
    order = torch.tensor([permutation(s, row) for s, row in zip(ids, code.tolist())])
    index = torch.arange(b)[:, None]
    basis = geometry(code)
    require(torch.equal(order.sort(1).values, torch.arange(n).expand_as(order)) and
            torch.equal(code[index, order], code) and
            torch.equal(basis[index, order, :, 0], basis[:, :, :, 0]), 'Invalid position permutation')
    require(not values.masked_select((basis[:, :, None, :, :1] == 0)).any(), 'Masked edge contributes')
    different = (order != torch.arange(n)).sum(1)
    summaries, movement = [], []
    for j in range(len(SOURCES)):
        actual = values[:, :, j]
        shuffled = actual[index, order]
        messages, local = encode(actual, basis)
        _, control = encode(shuffled, basis)
        gap = (local-control).abs()
        edge.record_max(errors, 'permuted_mean', gap[:, :3])
        edge.record_max(errors, 'permuted_direction', gap[:, 3:].reshape(b, 6, 5)[:, :, 2:])
        moved = (actual-shuffled).abs().flatten(1).max(1).values
        movement.append(torch.stack((moved, gap.max(1).values), 1))
        summaries.append(torch.stack((control, local), 1))
    return torch.stack(summaries, 1), different, torch.stack(movement, 1), messages


def construct(flow, n, meta, complete, inputs, mu, capture=()):
    """Construct B/C matched features only. Exclude A and unmatched rows from ridge inputs."""
    ids, _, _, folds, mapping, _, actual, null, valid = inputs
    match = mapping >= 0
    size = int(match.sum())
    rank = match.long().cumsum(0)-1
    features = flow.new_zeros(size, len(SOURCES), 2, 33)
    differences = flow.new_zeros(size, len(SOURCES), 2)
    counts = torch.full((size,), -1, dtype=torch.long)
    rand = torch.randn(82, 128, dtype=torch.double,
                       generator=torch.Generator().manual_seed(42))/math.sqrt(82)
    captured, errors = {}, {}
    watch = set(capture)
    fits = 0
    for length, idx, block in edge.blocks(meta, n, complete):
        selected = match[idx]
        recv = idx[selected]
        if not len(recv):
            continue
        donor = torch.searchsorted(recv, mapping[recv])
        require(torch.equal(donor.sort().values, torch.arange(len(recv))) and
                torch.equal(recv[donor], mapping[recv]) and
                torch.equal(folds[recv], folds[recv[donor]]), 'Unmatched donor or fold drift')
        values = flow.new_zeros(len(recv), length, len(SOURCES), 3, 2)
        for k, offset, obs, ref in edge.channels(block):
            x = obs-ref
            template, increment = edge.fit_positions(flow[idx], edge.centered(x), folds[idx]<3, rand)
            delta = increment[selected]
            t = x[selected] - mu[recv, k, None] - template
            v = conditions(t, delta, delta[donor])
            edge.record_max(errors, 'signed_mean', v[:, :, :, 0].mean(1)
                            - (actual-null-mu)[recv, k, None])
            edge.record_max(errors, 'separate_signed', v[:, :, 3, 0] - v[:, :, 4, 0])
            edge.record_max(errors, 'triangle', (v[:, :, 4, 1]-v[:, :, 3, 1]).clamp_min(0))
            values[:, offset:, :, k] = v
            fits += 1
        codes = block[selected, :, :4].argmax(2)
        for start in range(0, len(recv), 256):
            sl = slice(start, start+256)
            numbers = recv[sl].tolist()
            at = rank[recv[sl]]
            data, changed, moves, messages = summarize_block(
                [ids[i] for i in numbers], codes[sl], values[sl], errors)
            require((counts[at] == -1).all(), 'Duplicate matched row')
            features[at], counts[at], differences[at] = data, changed, moves
            for row, i in enumerate(numbers):
                if ids[i] in watch:
                    captured[ids[i]] = messages[row].clone()
    require((counts >= 0).all() and torch.isfinite(features).all() and
            torch.isfinite(differences).all(), 'Incomplete or nonfinite message table')
    require(not features[~valid[match, 2], :, :, 2].any(), 'Timing on a short chain')
    return features, counts, differences, captured, dict(position_fits=fits, max_abs_error=errors)


def probes(common, features, fit, evaluate, fit_labels):
    """Fit B only. The aligned readout can also be held fixed under C interventions."""
    require(common.shape == (len(fit), 114) and features.shape == (len(fit), 5, 2, 33) and
            torch.equal(~fit, evaluate) and evaluate.any() and len(fit_labels) == int(fit.sum())
            and len(fit_labels.unique()) == 8, 'Invalid probe inputs')
    y = torch.nn.functional.one_hot(fit_labels, 8).double()
    center = y.mean(0)
    available, predictions = {}, {}
    for name in ARMS:
        mode, arm = name.split('.')
        extra = features[:, SOURCES.index(arm), int(mode != 'shuffled')]
        available[name] = extra[:, :3] if mode == 'mean' else extra
    for name in ARMS:
        design = torch.cat((common, available[name]), 1)
        std, mean = torch.std_mean(design[fit], dim=0, unbiased=False)
        divisor = torch.where(std < 1e-10, torch.ones_like(std), std)
        beta = behavior.ridge((design[fit]-mean)/divisor, y-center)

        def predict(x):
            scores = center + ((x-mean)/divisor) @ beta
            require(torch.isfinite(scores).all(), 'Nonfinite probe scores')
            return scores.argmax(1)
        predictions[name] = predict(design[evaluate])
        if name == MAIN:
            for arm, control in zip(REPLAY, PRIMARY):
                predictions[arm] = predict(torch.cat((common[evaluate], available[control][evaluate]), 1))
    return torch.stack([predictions[name] for name in ARMS+REPLAY], 1)


class PacketInjection(nn.Module):
    """Disposable value path between the two existing Packet graph convolutions."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(36, 64, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, encoder, batch, src, dst, messages):
        owner = batch['packet'].batch
        require(not any(mod.training for mod in encoder.modules()), 'Encoder must be in eval mode')
        require(src.shape == dst.shape == (len(messages),) and messages.shape == (len(src), 36)
                and torch.isfinite(messages).all() and len(dst.unique()) == len(dst)
                and (src >= 0).all() and (dst < len(owner)).all() and torch.equal(dst, src+1)
                and torch.equal(owner[src], owner[dst]), 'Invalid message receivers')
        hits = []

        def inject(module, args, value):
            hits.append(1)
            return value.index_add(0, dst, self.projection(messages.to(value)))
        hook = encoder.relus1['packet'].register_forward_hook(inject)
        try:
            result = encoder(batch)['packet']
        finally:
            hook.remove()
        require(len(hits) == 1, 'Packet first layer was not called exactly once')
        return result

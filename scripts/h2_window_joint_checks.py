"""Executable pre-training checks using the same heads and window packing as the screen."""
from copy import deepcopy

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

import h2_window_joint_inputs as inp
from test_packet_transition_readout import fixture
from xgnid.class_query_preflight import window_tokens
from xgnid.h2_window_joint import local_input
from xgnid.model import PACKET_TO_PACKET

require = inp.require


def topology():
    _, graphs = fixture()
    batch = Batch.from_data_list(graphs[:3])
    links = batch[PACKET_TO_PACKET]
    ptr = batch['packet'].ptr
    src, dst = links.edge_index
    # Remove one valid edge and insert a chronological-looking edge across a graph boundary.
    removed = (int(ptr[1]), int(ptr[1])+1)
    keep = ~((src == removed[0]) & (dst == removed[1]))
    require(int((~keep).sum()) == 1, 'Gap fixture is missing its original edge')
    cross = (int(ptr[2])-1, int(ptr[2]))
    links.edge_index = torch.cat((links.edge_index[:, keep], src.new_tensor(cross)[:, None]), 1)
    links.edge_attr = torch.cat((links.edge_attr[keep], links.edge_attr[:1]), 0)
    layout, _ = inp.preflight.raw_layout(batch)
    actual = list(zip(layout.src.tolist(), layout.dst.tolist()))
    require(actual == [(3, 4), (5, 6)] and removed not in actual and cross not in actual, 'Gap or cross-flow edge admitted')
    layout = inp.preflight.archived_layout(([3],))
    nodes = torch.zeros(3, 64)
    nodes[:, 0] = nodes.new_tensor([1, 5, 1])
    token, _, _ = window_tokens(nodes, layout)
    channels = local_input(token[:, :64])
    require(channels[:, [0, 64]].tolist() == [[4., 4.], [-4., 4.]]
            and not bool(layout.known.any()) and not bool(token[:, 68:74].any()), 'Amplitude or unknown mask differs')
    # Select one absolute coordinate through both trainable window layers in a test copy.
    from xgnid.h2_window_joint import WindowCorrection
    probe = WindowCorrection('A1')
    with torch.no_grad():
        for p in probe.parameters():
            p.zero_()
        probe.local.weight[0, 64] = 1
        probe.packet.weight[0, 0] = 1
        probe.readout.weight[0, 0] = 1
        delta = token[:, :64]
        data = (torch.zeros(1, 32), torch.zeros(2, dtype=torch.long), layout.lengths)
        amplitude = float(probe.residual(data[0], delta, *data[1:])[0, 0])
        flat = float(probe.residual(data[0], torch.zeros_like(delta), *data[1:])[0, 0])
        require(amplitude > 0 and flat == 0, 'Encoded window pooling discarded the excursion')
    return {'encoded_excursion': amplitude, 'encoded_flat': flat, 'retained_edges': actual, 'excluded_cross_flow': cross, 'excluded_gap': removed,
            'signed_and_absolute': channels[:, [0, 64]].tolist(), 'all_unknown_masks_false': True}


@torch.no_grad()
def mixed_check(head):
    # Test a copy with an active output, using identical parameters and fixed-length windows.
    probe = deepcopy(head).cpu().double()
    probe.readout.weight.copy_(torch.eye(8, dtype=torch.double))
    generator = torch.Generator().manual_seed(42)
    flow = torch.randn(2, 32, dtype=torch.double, generator=generator)
    windows = torch.randn(2, 3, 64, dtype=torch.double, generator=generator)
    owners = torch.zeros(3, dtype=torch.long)
    lengths = torch.tensor([3])
    def score(i, j):
        return probe.residual(flow[i:i+1], windows[j], owners, lengths)
    diff = (score(1, 1)-score(1, 0)) - (score(0, 1)-score(0, 0))
    size = float(diff.abs().max())
    require(size < 1e-12 if head.arm == 'A1' else size > 1e-6, 'Mixed difference: '+head.arm)
    return size


def gradients(head, batch, settings):
    probe = deepcopy(head)
    opt = inp.screen.optimizer(probe, settings)
    features, labels = batch
    log = []
    for _ in range(2):
        before = {n: p.detach().clone() for n, p in probe.named_parameters()}
        opt.zero_grad(set_to_none=True)
        loss = F.nll_loss(probe(*features).log_softmax(1), labels)
        loss.backward()
        grad = {n: float(p.grad.norm()) for n, p in probe.named_parameters()}
        opt.step()
        update = {n: float((p.detach()-before[n]).norm()) for n, p in probe.named_parameters()}
        log.append({'gradient_norm': grad, 'update_norm': update, 'nll': float(loss.detach())})
    require(all(v > 0 and torch.isfinite(torch.tensor(v)) for key in ('gradient_norm', 'update_norm')
                for v in log[-1][key].values()), 'New path failed to update: '+head.arm)
    return log


def preflight(heads, data, train, val, settings, evaluate, device):
    basis = {n: inp.raw.state_digest(m.state_dict()) for n, m in heads.items()}
    require(len(set(basis.values())) == 1, 'Unequal initial weights')
    params = {n: sum(p.numel() for p in m.parameters() if p.requires_grad) for n, m in heads.items()}
    require(set(params.values()) == {4728}, 'Incorrect parameter budget')
    rows = evaluate(heads, val, device, zero=True)
    require(len(rows) == 13446 and len(train.ids) == 107621 and set(train.ids).isdisjoint(val.ids),
            'Train/val cohort differs')
    locked = [r['ordered'] for r in data.aligned['val']]
    mismatches = {n: sum(r['predictions'][n] != y for r, y in zip(rows, locked)) for n in ('A0', *heads)}
    require(not any(mismatches.values()), 'Epoch-zero validation mismatch')
    empty = torch.where(val.lengths == 0)[0].tolist()
    require(len(empty) > 0, 'No real no-window examples')
    for head in heads.values():
        active = deepcopy(head)
        with torch.no_grad():
            active.readout.bias.fill_(1.)
            for start in range(0, len(empty), 512):
                x, _ = val.batch(empty[start:start+512], device)
                require(torch.equal(active(*x), x[0]), 'Active head changed a no-window score')
    batch = train.batch(range(512), device)
    result = {'parameter_counts': params, 'epoch_zero_validation_prediction_mismatches': mismatches,
              'exact_scores_checked': len(rows)*8, 'active_head_no_window_samples': len(empty),
              'topology': topology(), 'mixed_difference_max_abs': {n: mixed_check(m) for n, m in heads.items()},
              'gradient_probe_batch_identity_sha256': inp.preflight.archive.canonical_sha(train.ids[:512]),
              'gradient_probe': {n: gradients(m, batch, settings) for n, m in heads.items()}}
    require(basis == {n: inp.raw.state_digest(m.state_dict()) for n, m in heads.items()}, 'Probe mutated formal models')
    return {**result, 'freeze_and_access': data.audit(), 'formal_updates': 0, 'passed': True}


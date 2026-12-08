"""Counterfactuals on copies of the actual v2 heads, without optimizer updates."""
from copy import deepcopy
from unittest.mock import patch

import torch
from torch.nn import functional as F

from h2_window_joint_checks import mixed_check
from xgnid.h2_window_joint import WindowCorrection


def maximum(tensor):
    return tensor.detach().abs().max().item()


def close(expected, actual, tolerance, name):
    gap = maximum(expected - actual)
    if gap > tolerance or not torch.isfinite(torch.tensor(gap)):
        raise ValueError(f"{name}: {gap} exceeds {tolerance}")
    return gap


def distinct(gap, floor, name):
    if not gap > floor or not torch.isfinite(torch.tensor(gap)):
        raise ValueError(f"{name}: {gap} must exceed {floor}")


def structure_checks(heads):
    tolerance, floor = 1e-12, 1e-6
    a1, a2 = (deepcopy(heads[name]).cpu().double().eval().requires_grad_(False)
              for name in ("A1", "A2"))
    if not all(torch.equal(v, a2.state_dict()[k]) for k, v in a1.state_dict().items()):
        raise ValueError("Unequal initial weights")
    a1.readout.weight.copy_(torch.eye(8, dtype=torch.float64))
    a1.readout.bias.copy_(torch.linspace(-0.1, 0.1, 8, dtype=torch.float64))
    a2.load_state_dict(a1.state_dict())
    legacy = WindowCorrection("A1").double().eval().requires_grad_(False)
    legacy.load_state_dict(a1.state_dict())

    rng = torch.Generator().manual_seed(42)
    def random(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    # Open readout, nonzero Ordered scores, and mixed graph sizes including zero.
    lengths = torch.tensor([0, 1, 2, 5])
    owners = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
    batch = random(4, 8), random(4, 32), random(8, 64), owners, lengths
    def off(context, packet):
        return torch.zeros_like(packet)

    a1_scores = a1(*batch)
    with patch.object(a2, "window_interaction", side_effect=off):
        disabled_gap = close(a1_scores, a2(*batch), 0.0, "A2 off vs A1")
    legacy_gap = close(a1_scores, legacy(*batch), 0.0, "A1 vs legacy")
    mixed = {arm: mixed_check(head) for arm, head in heads.items()}

    # Two heterogeneous windows vs a repeated window with the same rank-8 mean.
    # Only the synthetic input y changes. Network parameters remain frozen.
    center = torch.ones(64, dtype=torch.float64)
    spread = 0.4 * torch.linspace(-1, 1, 64, dtype=torch.float64)
    first = torch.stack((center - spread, center + spread))
    target = a2.packet_vectors(first).mean(0)
    y = center.clone()
    for _ in range(10):
        err = target - a2.packet_vectors(y)
        if maximum(err) <= 1e-14:
            break
        jacobian = torch.autograd.functional.jacobian(a2.packet_vectors, y)
        y = y + torch.linalg.pinv(jacobian) @ err
    second = y.repeat(2, 1)
    p, q = (a2.packet_vectors(bag) for bag in (first, second))
    mean_gap = close(p.mean(0), q.mean(0), tolerance, "encoded means")
    within = maximum(p[0] - p[1])
    distinct(within, floor, "different encoded windows")

    # Both graphs receive the identical Flow vector. Run the real batched head.
    flow = batch[1][0].expand(2, -1)
    pairs = torch.tensor([2, 2])
    owner = torch.tensor([0, 0, 1, 1])
    inputs = flow, torch.cat((first, second)), owner, pairs
    u = F.gelu(a2.flow(flow[0]))
    expected = torch.stack([F.gelu(u * v).mean(0) for v in (p, q)])
    pooled_expected = torch.stack([F.gelu(u * v.mean(0)) for v in (p, q)])
    additive = a1.residual(*inputs)
    window_scores = a2.residual(*inputs)
    direct_gap = close(window_scores - additive, expected, tolerance, "isolated window term")
    window_term_gap = maximum(expected[0] - expected[1])
    distinct(window_term_gap, floor, "window term for matched means")
    window_score_gap = maximum(window_scores[0] - window_scores[1])
    distinct(window_score_gap, floor, "actual v2 residual for matched means")

    # Swap only the interaction operation in the same A2 instance.
    def pooled_first(context, packet):
        means = torch.segment_reduce(packet, "mean", lengths=pairs)
        return F.gelu(context * means[owner])

    with patch.object(a2, "window_interaction", side_effect=pooled_first):
        pooled_scores = a2.residual(*inputs)
    pooled_direct_gap = close(pooled_scores - additive, pooled_expected, tolerance, "pooled term")
    pooled_score_gap = close(pooled_scores[0], pooled_scores[1], tolerance, "pooled matched means")
    location_gap = maximum(window_scores[0] - pooled_scores[0])
    distinct(location_gap, floor, "window vs pooled on heterogeneous bag")
    repeated_gap = close(window_scores[1], pooled_scores[1], tolerance, "identical repeated window")
    return {
        "dtype": "float64", "seed": 42, "formal_updates": 0, "dataset_reads": 0,
        "tolerances": {"off_and_legacy_atol": 0.0, "equal_atol": tolerance, "distinct_floor": floor},
        "active_readout": "identity weight plus shared nonzero bias",
        "off_vs_A1_max_abs": disabled_gap, "A1_vs_v1_max_abs": legacy_gap,
        "off_score_count": a1_scores.numel(), "off_batch_windows": lengths.tolist(),
        "mixed_max_abs": mixed, "encoded_within_first_bag": within, "encoded_mean_gap": mean_gap,
        "window_term_by_bag": expected.tolist(), "pooled_first_term_by_bag": pooled_expected.tolist(),
        "isolated_window_term_formula_error": direct_gap, "window_term_between_bags": window_term_gap,
        "actual_window_score_between_bags": window_score_gap,
        "isolated_pooled_term_formula_error": pooled_direct_gap, "pooled_score_between_bags": pooled_score_gap,
        "window_vs_pooled_first_bag": location_gap, "window_vs_pooled_repeated_bag": repeated_gap,
        "passed": True,
    }

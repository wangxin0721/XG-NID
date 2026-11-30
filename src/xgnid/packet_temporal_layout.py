"""Deterministic causal neighbor layouts inside true continuous Packet segments."""
import hashlib
import json

import numpy as np

BUCKETS = ('1', '2', '3-4', '5-6', '7+')


def bucket(length):
    return '1' if length == 1 else '2' if length == 2 else '3-4' if length <= 4 else '5-6' if length <= 6 else '7+'


def layout_from_segments(sample_id, segment_lengths, seed=42):
    """Keep targets/center slots fixed; shuffle distinct, strictly past neighbors.

    P3 retains the ordered stencil's padding mask and number of valid neighbors
    per target/layer. It reassigns only off-center sources, without replacement,
    inside that target's past prefix of the same segment. Degenerate identities
    are deterministically rotated when another assignment exists. This changes
    lag distances, not valid-neighbor counts; it is not a lag-matched control.
    """
    if not segment_lengths or any(type(n) is not int or n < 1 for n in segment_lengths):
        raise ValueError('Expected positive continuous-segment lengths')
    ordered, shuffled, masks = [], [], []
    changed_by_layer, changed_nodes_by_layer = [], []
    eligible = np.concatenate([np.arange(length) > 0 for length in segment_lengths])
    for dilation in (1, 2):
        true_parts, random_parts, mask_parts = [], [], []
        offset = 0
        for length in segment_lengths:
            positions = np.arange(length, dtype=np.int64)
            raw = positions[:, None] - np.array([2*dilation, dilation, 0], dtype=np.int64)
            mask = raw >= 0
            true = np.maximum(raw, 0)
            random = true.copy()
            digest = hashlib.sha256(f'{seed}:{sample_id}:{offset}:{dilation}'.encode()).digest()
            rng = np.random.RandomState(int.from_bytes(digest[:4], 'big'))
            for target in range(2, length):
                slots = np.flatnonzero(mask[target, :2])
                if not len(slots):
                    continue
                replacements = rng.choice(target, size=len(slots), replace=False)
                if np.array_equal(replacements, true[target, slots]):
                    replacements = (replacements+1) % target
                random[target, slots] = replacements
            true_parts.append(true+offset)
            random_parts.append(random+offset)
            mask_parts.append(mask)
            offset += length
        ordered.append(np.concatenate(true_parts))
        shuffled.append(np.concatenate(random_parts))
        masks.append(np.concatenate(mask_parts))
        different = (ordered[-1] != shuffled[-1]) & masks[-1]
        changed_by_layer.append(int(different.sum()))
        changed_nodes_by_layer.append(different.any(axis=1))
    changed_nodes = changed_nodes_by_layer[0] | changed_nodes_by_layer[1]
    canonical = {'ordered': [x.tolist() for x in ordered], 'shuffled': [x.tolist() for x in shuffled],
                 'masks': [x.astype(int).tolist() for x in masks]}
    coverage = {'sample_id': sample_id, 'segment_lengths': list(segment_lengths),
                'max_segment_group': bucket(max(segment_lengths)), 'nodes': sum(segment_lengths),
                'segments': len(segment_lengths), 'valid_links': sum(n-1 for n in segment_lengths),
                'true_two_step_contexts': sum(max(n-2, 0) for n in segment_lengths),
                'context_nodes': int(eligible.sum()), 'shuffled_nodes': int(changed_nodes.sum()),
                'unshufflable_context_nodes': int((eligible & ~changed_nodes).sum()),
                'singleton_segments': segment_lengths.count(1), 'length2_unshufflable_segments': segment_lengths.count(2),
                'changed_neighbor_slots_by_layer': changed_by_layer,
                'valid_neighbor_slots_by_layer': [int(mask[:, :2].sum()) for mask in masks],
                'mapping_sha256': hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(',', ':')).encode()).hexdigest()}
    return {'ordered': tuple(ordered), 'shuffled': tuple(shuffled), 'masks': tuple(masks),
            'eligible': eligible, 'coverage': coverage}

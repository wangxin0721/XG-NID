"""Matched independent and cross-branch residuals on the Ordered model."""
import math

import torch
from torch import nn
from torch_geometric.nn import global_mean_pool

from .flow_packet_node_modulation import FlowPacketNodeClassifier
from .model import _align_feature_dim
from .ordered_transition_readout import attach_continuity
from .packet_pooling import ordered_lengths, ordered_mean_pool, ordered_softmax


ARMS = ('C0', 'C1', 'C2', 'C3')
COMMON = ('flow_encoder.convs2.convs.<packet___rev_contain___flow>.',
          'packet_encoder.convs2.convs.<flow___contain___packet>.',
          'packet_encoder.convs2.convs.<packet___link___packet>.', 'cross_layer.',
          'packet_pool.', 'readout.', 'fusion.')


class Exchange(nn.Module):
    def __init__(self, width=16, seed=42):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.query = nn.Linear(64, width)
            self.key = nn.Linear(64, width)
            self.value = nn.Linear(64, width)
            self.condition = nn.Linear(width, width)
            self.flow_output = nn.Linear(width, 64)
            self.packet_output = nn.Linear(width, 64)
        for projection in (self.flow_output, self.packet_output):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(self, flow, packet, owner, cross):
        lengths = ordered_lengths(owner, len(flow))
        query = self.query(flow)
        key, value = self.key(packet), self.value(packet)
        attention = None
        if cross:
            score = (query[owner] * key).sum(-1, keepdim=True) / math.sqrt(query.size(-1))
            attention = ordered_softmax(score, owner, lengths)
            pooled = torch.segment_reduce(attention * value, 'sum', lengths=lengths, axis=0)
            context = query + pooled
            condition = self.condition(context[owner])
        else:
            # Each transform has the candidate's exact parameter shape, uses its
            # own branch only, and receives gradients once projections open.
            context = query
            condition = self.condition(value)
        flow_delta = self.flow_output(context.tanh()) * lengths.gt(0).unsqueeze(-1)
        packet_delta = self.packet_output((key + condition).sigmoid() * value)
        return flow + flow_delta, packet + packet_delta, attention


def first_layer(encoder, batch):
    # Mirror the locked encoder, including its explicit raw-feature fallback.
    original = {'flow': _align_feature_dim(batch['flow'].x.float(), encoder.flow_input_dim),
                'packet': _align_feature_dim(batch['packet'].x.float(), encoder.packet_input_dim)}
    edges = encoder._edge_index_dict(batch)
    attrs = encoder._edge_attr_dict(batch)
    kwargs = {'edge_attr_dict': attrs} if encoder.edge_aware and attrs else {}
    first = encoder.convs1(original, edges, **kwargs)
    first = encoder._ensure_all_node_types(first, original)
    first = encoder._apply_nodewise_ops(first, encoder.bns1, encoder.relus1)
    return first, (original, edges, kwargs)


def second_layer(encoder, nodes, inputs):
    original, edges, kwargs = inputs
    second = encoder.convs2(nodes, edges, **kwargs)
    second = encoder._ensure_all_node_types(second, original)
    return encoder._apply_nodewise_ops(second, encoder.bns2, encoder.relus2)


class InterlayerClassifier(FlowPacketNodeClassifier):
    def __init__(self, source, ordered, arm):
        if arm not in ARMS:
            raise ValueError('Unknown interlayer arm')
        super().__init__(source, ordered, 'S0')
        self.arm = arm
        self.exchange = None if arm == 'C0' else Exchange()
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith((*COMMON, 'exchange.')))
        self.train(False)

    def forward(self, batch, topology):
        if self.flow_encoder.training or self.packet_encoder.training:
            raise ValueError('Encoder BatchNorm and dropout must remain in eval')
        owner, size = batch['packet'].batch, batch.num_graphs
        flow_owner = batch['flow'].batch
        if not torch.equal(flow_owner, torch.arange(size, device=flow_owner.device)):
            raise ValueError('Expected exactly one Flow node in each graph')

        flow_first, flow_inputs = first_layer(self.flow_encoder, batch)
        packet_first, packet_inputs = first_layer(self.packet_encoder, batch)
        first_packet = packet_first['packet']
        if self.arm in ('C1', 'C3'):
            flow_first['flow'], packet_first['packet'], _ = self.exchange(
                flow_first['flow'], first_packet, owner, cross=self.arm == 'C3')

        flow_nodes = second_layer(self.flow_encoder, flow_first, flow_inputs)['flow']
        packet_nodes = second_layer(self.packet_encoder, packet_first, packet_inputs)['packet']
        if self.arm == 'C2':
            flow_nodes, packet_nodes, _ = self.exchange(flow_nodes, packet_nodes, owner, cross=True)

        flow = global_mean_pool(flow_nodes, flow_owner, size=size)
        first_mean = ordered_mean_pool(first_packet, owner, size)
        packet_mean = ordered_mean_pool(packet_nodes, owner, size)
        packet_query, _ = self.packet_pool(flow, packet_nodes, owner, size)
        packet = self.cross_layer(torch.cat((first_mean, packet_query), dim=-1))
        src, dst, metadata, lengths = topology
        transitions = torch.cat((packet_nodes[dst] - packet_nodes[src], metadata), dim=-1)
        transitions = attach_continuity(transitions, src, dst, lengths)
        ordered, _ = self.readout(packet_mean, transitions, lengths)
        return self.fusion(flow, packet + ordered)[0]

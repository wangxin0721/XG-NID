"""Frozen Ordered plus matched pointwise/ordered/shuffled node residuals."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import global_mean_pool

from .flow_packet_node_modulation import FlowPacketNodeClassifier
from .ordered_transition_readout import attach_continuity
from .packet_pooling import ordered_mean_pool

ARMS = ('P1', 'P2', 'P3')


class PacketTemporalBlock(nn.Module):
    """64 -> 16 -> 16 -> 64, k=3, dilations 1/2, receptive field 7.

    The P1 pointwise control unfolds the same two kernel tensors as a
    64->48->16->64 MLP, with the first 16 biases repeated over three groups.
    All 4,960 parameters are used; all arms have identical initial tensors.
    """
    def __init__(self, mode, seed=42):
        super().__init__()
        if mode not in ARMS:
            raise ValueError('Expected P1, P2 or P3')
        self.mode = mode
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.first = nn.Conv1d(64, 16, kernel_size=3, dilation=1)
            self.second = nn.Conv1d(16, 16, kernel_size=3, dilation=2)
            self.output = nn.Linear(16, 64)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def causal_layer(nodes, convolution, sources, mask):
        gathered = nodes[sources] * mask[..., None].to(nodes.dtype)
        weight = convolution.weight.permute(0, 2, 1).reshape(convolution.out_channels, -1)
        return F.linear(gathered.flatten(1), weight, convolution.bias)

    def forward(self, nodes, topology):
        if self.mode == 'P1':
            # Each row is an independent node; no neighbor tensor is read.
            weight = self.first.weight.permute(2, 0, 1).reshape(48, 64)
            first = F.relu(F.linear(nodes, weight, self.first.bias.repeat(3)))
            weight = self.second.weight.permute(0, 2, 1).reshape(16, 48)
            second = F.relu(F.linear(first, weight, self.second.bias))
        else:
            sources = topology.ordered if self.mode == 'P2' else topology.shuffled
            first = F.relu(self.causal_layer(nodes, self.first, sources[0], topology.masks[0]))
            second = F.relu(self.causal_layer(first, self.second, sources[1], topology.masks[1]))
        delta = self.output(second)
        return nodes + delta * topology.eligible[:, None].to(nodes.dtype)


class PacketTemporalClassifier(FlowPacketNodeClassifier):
    def __init__(self, source, ordered, arm, seed=42):
        if arm not in ('P0', *ARMS):
            raise ValueError('Unregistered Packet temporal arm')
        super().__init__(source, ordered, 'S0', seed)
        self.arm = arm
        self.adjustment = None if arm == 'P0' else PacketTemporalBlock(arm, seed)
        self.zero_grad(set_to_none=True)
        self.train(False)

    def forward(self, batch, topology):
        if any(m.training for e in (self.flow_encoder, self.packet_encoder) for m in e.modules()):
            raise ValueError('Frozen encoders and BN must stay eval')
        src, dst, metadata, lengths = topology.base
        index, size = batch['packet'].batch, batch.num_graphs
        with torch.no_grad():
            flow = global_mean_pool(self.flow_encoder(batch)['flow'], batch['flow'].batch, size=size)
        first = []
        def adjust(module, args, nodes):
            first.append(nodes)
            return nodes if self.adjustment is None else self.adjustment(nodes, topology)
        handle = self.packet_encoder.relus1['packet'].register_forward_hook(adjust)
        try:
            # No no_grad/detach: the frozen second layer must backpropagate to the residual.
            nodes = self.packet_encoder(batch)['packet']
        finally:
            handle.remove()
        if len(first) != 1 or first[0].shape != nodes.shape:
            raise ValueError('Packet node layouts differ')
        first_mean = ordered_mean_pool(first[0], index, size)
        mean = ordered_mean_pool(nodes, index, size)
        query, _ = self.packet_pool(flow, nodes, index, size)
        packet = self.cross_layer(torch.cat((first_mean, query), dim=-1))
        transitions = attach_continuity(torch.cat((nodes[dst]-nodes[src], metadata), dim=-1), src, dst, lengths)
        residual, _ = self.readout(mean, transitions, lengths)
        return self.fusion(flow, packet+residual)[0]

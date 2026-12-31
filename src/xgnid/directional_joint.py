"""From-scratch trainable Ordered encoder. No frozen wrappers or detached hooks."""
import torch
from torch import nn
from torch_geometric.nn import global_mean_pool

from .attention_operator_pair import OperatorClassifier
from .directional_loo import DirectionalLOO
from .flow_query_pooling import QueryPacketPool
from .ordered_transition_readout import OrderedTransitionReadout, attach_continuity
from .packet_pooling import ordered_mean_pool

ARMS = dict(M0=None, M1="Z1", M2="Z2", M3="Z4", M4="direction_full",
            M5="Z5", M6="adjacent", M7="local")


class JointOrdered(nn.Module):
    def __init__(self, arm, seed=42):
        super().__init__()
        backbone = OperatorClassifier("GAT", seed=seed)
        self.flow_encoder = backbone.flow_encoder
        self.packet_encoder = backbone.packet_encoder
        self.fusion = backbone.fusion
        self.packet_pool = QueryPacketPool("flow", seed)
        with torch.random.fork_rng(devices=[]):
            self.cross_layer = nn.Linear(128, 64)
        with torch.no_grad():
            self.cross_layer.weight.zero_()
            self.cross_layer.weight[:, 64:].copy_(torch.eye(64))
            self.cross_layer.bias.zero_()
        self.readout = OrderedTransitionReadout("ordered", seed)
        self.random_groups = arm == "R"
        self.mode = ARMS["M4" if self.random_groups else arm]
        self.message = DirectionalLOO(zero=True, seed=seed) if self.mode else None
        self.train()

    @staticmethod
    def depths(enc, batch):
        # Same PyG layers/BN as _PaperStyleHeteroEncoder, expose both live depths.
        nodes = {k: batch[k].x.float() for k in ("flow", "packet")}
        index, attr = enc._edge_index_dict(batch), enc._edge_attr_dict(batch)
        one = enc.convs1(nodes, index, edge_attr_dict=attr)
        one = enc._apply_nodewise_ops(one, enc.bns1, enc.relus1)
        two = enc.convs2(one, index, edge_attr_dict=attr)
        two = enc._apply_nodewise_ops(two, enc.bns2, enc.relus2)
        return one["packet"], two["packet"]

    def packet_message(self, batch, local, edges):
        groups = None
        if self.random_groups:
            groups = (batch["packet"].random_group, batch["flow"].random_totals)
        return self.message(local, self.mode, grouping=groups)

    def forward(self, batch, local, edges):
        size = batch.num_graphs
        flow = global_mean_pool(self.flow_encoder(batch)["flow"], batch["flow"].batch, size=size)
        h1, h2 = self.depths(self.packet_encoder, batch)
        if self.message is not None:
            h2 = h2 + self.packet_message(batch, local, edges)
        first = ordered_mean_pool(h1, local.owner, size)
        second, _ = self.packet_pool(flow, h2, local.owner, size)
        packet = self.cross_layer(torch.cat((first, second), dim=1))
        if getattr(self, "skip_ordered", False):
            return self.fusion(flow, packet)[0]
        src, dst, meta, lengths = edges
        steps = attach_continuity(torch.cat((h2[dst]-h2[src], meta), 1), src, dst, lengths)
        delta, _ = self.readout(ordered_mean_pool(h2, local.owner, size), steps, lengths)
        return self.fusion(flow, packet + delta)[0]

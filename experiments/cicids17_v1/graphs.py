"""F82-C17-v1. JSON serializable, no raw identifiers or capture clocks in model inputs."""
import base64
import json
import math
import struct

from capture import CLASSES, digest


def four(xs):
    if not xs:
        return [0] * 4
    mean = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mean)**2 for x in xs) / (len(xs)-1)) if len(xs) > 1 else 0
    return [min(xs), mean, sd, max(xs)]


def intervals(ps):
    return [b.us // 1000 - a.us // 1000 for a, b in zip(ps, ps[1:])]


def model_inputs(flow):
    ps = flow.prefix
    groups = [ps] + [[p for p in ps if p.side == side] for side in (ps[0].side, 1-ps[0].side)]
    f = []
    for g in groups[1:]:
        f.extend([sum(intervals(g)), len(g), sum(p.ip for p in g)])
    for g in groups:
        f.extend(four([p.ip for p in g]))
    for g in groups:
        f.extend(four(intervals(g)))
    for mask in (2, 128, 64, 32, 16, 8, 4, 1):
        for g in groups[1:]:
            f.append(sum(bool(p.flags & mask) for p in g))
    # Mask the legacy variation, inter-flow rolling statistics and expiration codes.
    f.extend([0] * 31)
    f.extend(int(flow.key[0] == proto) for proto in (1, 2, 6, 17, 58))
    f = struct.unpack("<82f", struct.pack("<82f", *f))
    return dict(flow=f, contain=[[ps[0].side ^ p.side, p.ip, p.transport, p.payload] for p in ps],
                payload=[base64.b64encode(p.data).decode("ascii") for p in ps], dt=intervals(ps))


def fingerprint(x):
    # Each row also fixes its padding, node indices, edge ordering and reverse edges.
    return digest(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def graph(x, y):
    import torch
    from torch_geometric.data import HeteroData
    from xgnid.model import FLOW_TO_PACKET, PACKET_TO_FLOW, PACKET_TO_PACKET
    data = HeteroData()
    n = len(x["contain"])
    payloads = [base64.b64decode(s, validate=True) for s in x["payload"]]
    if not (1 <= n <= 20 and len(payloads) == n and len(x["dt"]) == n-1
            and len(x["flow"]) == 82 and 0 <= y < len(CLASSES)
            and all(len(b) == min(1500, a[3]) for b, a in zip(payloads, x["contain"]))):
        raise ValueError("Graph layout mismatch")
    data["flow"].x = torch.tensor([x["flow"]], dtype=torch.float32)
    data["packet"].x = torch.tensor([list(b.ljust(1500, b"\0")) for b in payloads], dtype=torch.float32)
    nodes = torch.arange(n)
    idx = torch.stack([torch.zeros_like(nodes), nodes])
    attr = torch.tensor(x["contain"], dtype=torch.float32)
    data[FLOW_TO_PACKET].edge_index = idx
    data[FLOW_TO_PACKET].edge_attr = attr
    data[PACKET_TO_FLOW].edge_index = idx.flip(0)
    data[PACKET_TO_FLOW].edge_attr = attr.clone()
    links = torch.stack([nodes[:-1], nodes[1:]])
    data[PACKET_TO_PACKET].edge_index = torch.cat([links, links.flip(0)], dim=1)
    data[PACKET_TO_PACKET].edge_attr = torch.tensor(x["dt"]*2, dtype=torch.float32).reshape(-1, 1)
    data.y = torch.tensor([y], dtype=torch.long)
    return data


def ordered(arm, seed):
    """Fresh dataset head. Never load IoT parameters, label aliases or data."""
    import torch
    from xgnid.directional_joint import JointOrdered
    from xgnid.paired_fusion import PairedOrdered
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = PairedOrdered(arm, seed) if arm in ("Pair", "Add", "Row") else JointOrdered(arm, seed)
        torch.manual_seed(seed + 17000)
        model.fusion.shared_head[-1] = torch.nn.Linear(32, len(CLASSES))
    return model


def xgnid_edge(batch, seed):
    """Vendored GNN4ID classifier. Materialize PyG lazy weights within the seeded scope."""
    import torch
    from third_party.GNN4ID.Utility.Model import HeteroGNN_Edge
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = HeteroGNN_Edge(batch, {"hidden_size": 64, "eps": 1e-5})
        model.graph_prediction_2 = torch.nn.Linear(16, len(CLASSES))
        with torch.no_grad():
            model.eval()(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict, batch)
    return model.train()

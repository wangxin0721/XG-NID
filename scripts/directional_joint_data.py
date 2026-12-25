"""Verified train/val-only graph selection and lossless minibatch packing."""
from collections import Counter, defaultdict
import hashlib
import json
import re

import torch
from torch_geometric.data import Batch, HeteroData

from conditional_pair_inputs import COHORT, COUNT, MANIFEST, SPLIT, sha
from dpti_replay import check
from fixed_transition_archive import canonical_sha
from grouped_graphs import FrozenGraphs
from run_packet_transition_readout import chronological_edges
from xgnid.attention_operator_pair import RELATIONS
from xgnid.directional_loo import Local, local_inputs

FP, PF, PP = RELATIONS
SIZES = dict(train=107621, val=13446)


class Inputs(FrozenGraphs):
    """Use the original loader/fingerprints, skip all unrequested manifest rows."""
    def __init__(self, repo):
        folder = repo/"data/processed/ciciot2023_grouped_input_v1"
        self.root = (repo/"data/processed/CICIoT2023_processed/processed").resolve()
        meta = json.loads((folder/"split.json").read_bytes())
        body = (folder/"samples.jsonl").read_bytes()
        check(meta["split_id"] == SPLIT and meta["sample_manifest"] == "samples.jsonl"
              and meta["sample_manifest_sha256"] == sha(body) == MANIFEST, "Fixed split binding")
        self.by_part = {p: [] for p in SIZES}
        ids, groups = set(), {}
        for line in body.splitlines():
            if not any(b'"partition": "' + part.encode() + b'"' in line for part in SIZES):
                continue
            row = json.loads(line)
            part, y, sid, gid = (row[k] for k in ("partition", "label", "sample_id", "group_id"))
            check(part in SIZES and 0 <= y < 8 and row["container_offset"] == 0
                  and re.fullmatch(r"data_(?:test_)?[0-9]+\.pt", row["path"])
                  and sid == "edge_sha256:"+row["edge_hash"] and sid not in ids
                  and gid == "node_sha256:"+row["node_hash"]
                  and groups.setdefault(gid, (part, y)) == (part, y), "Graph split leakage or identity")
            ids.add(sid)
            self.by_part[part].append(row)
        self.binding = {}
        for p, rows in self.by_part.items():
            y = Counter(r["label"] for r in rows)
            check(len(rows) == SIZES[p] and len(y) == 8, "Split size")
            self.binding[p] = dict(size=len(rows), counts=[y[i] for i in range(8)],
                                   groups=len({r["group_id"] for r in rows}),
                                   cohort=canonical_sha([(r["sample_id"], r["label"]) for r in rows]),
                                   order=canonical_sha([(r["sample_id"], r["group_id"], r["label"])
                                                        for r in rows]))
        t = self.binding["train"]
        check(t["cohort"] == COHORT and t["groups"] == 107575 and t["counts"] == COUNT, "Train ID drift")

    def load(self, row):
        check(row["partition"] in SIZES, "Forbidden partition")
        return super().load(row)

    def chunks(self, part, stop):
        rows = self.by_part[part]
        for start in range(0, len(rows), 256):
            stop()
            if start % 8192 == 0:
                print("Reading", part, start, "/", len(rows), flush=True)
            subset = rows[start:start+256]
            batch = Batch.from_data_list([self.load(r) for r in subset])
            check(batch.sample_id == [r["sample_id"] for r in subset] and
                  batch.y.view(-1).tolist() == [r["label"] for r in subset], "Batch order drift")
            yield batch


def signatures(batch):
    # Diagnostics only. No packet content or signatures in the public export.
    x = batch["packet"].x.byte().numpy()
    layout = torch.empty_like(batch[FP].edge_attr)
    layout[batch[FP].edge_index[1]] = batch[FP].edge_attr
    layout = layout.long().numpy()
    for a, b in zip(batch["packet"].ptr[:-1].tolist(), batch["packet"].ptr[1:].tolist()):
        key = hashlib.sha256(layout[a:b].tobytes())
        head = hashlib.sha256()
        for i in range(a, b):
            v = x[i, :int(layout[i, 3])]
            key.update(v.tobytes())
            head.update(bytes([min(16, len(v))]))
            head.update((v[:16] >> 4).tobytes())
        yield key.digest(), head.digest()


def ranges(starts, lengths):
    offsets = lengths.cumsum(0)-lengths
    return torch.arange(int(lengths.sum())) + torch.repeat_interleave(starts-offsets, lengths)


class Packed:
    """Keep bytes on CPU. Retain original edge order and features in each graph."""
    def __init__(self, chunks):
        pieces = defaultdict(list)
        self.keys = []
        for batch in chunks:
            loc = local_inputs(batch)
            count = batch.num_graphs
            ptr = batch["packet"].ptr
            n = ptr.diff()
            check(torch.equal(loc.owner, torch.arange(count).repeat_interleave(n)), "Packet order")
            src, dst, metadata, lengths, _ = chronological_edges(batch)
            lengths = torch.from_numpy(lengths).long()
            src, dst = torch.from_numpy(src).long(), torch.from_numpy(dst).long()
            check(torch.equal(dst, src+1) and torch.isfinite(torch.from_numpy(metadata)).all(),
                  "Invalid chronological transition")
            origin = ptr[:-1].repeat_interleave(lengths)
            values = dict(flow=loc.flow.float(), payload=batch["packet"].x.byte(),
                          x=loc.x, direction=loc.d, ip=loc.ip, raw=loc.raw, n=n,
                          y=batch.y.view(-1).long(), lengths=lengths,
                          src=src-origin, dst=dst-origin, meta=torch.from_numpy(metadata))
            for rel in RELATIONS:
                r = batch[rel]
                i, j = r.edge_index
                a = loc.owner[i] if rel[0] == "packet" else i
                b = loc.owner[j] if rel[2] == "packet" else j
                sizes = n if rel != PP else 2*(n-1)
                check(torch.equal(a, b) and torch.equal(a, torch.arange(count).repeat_interleave(sizes))
                      and torch.isfinite(r.edge_attr).all(), "Inconsistent edge order")
                values[rel, "idx"] = torch.stack([i-ptr[a] if rel[0] == "packet" else i-a,
                                                  j-ptr[b] if rel[2] == "packet" else j-b], 1)
                values[rel, "val"] = r.edge_attr.float()
            self.keys.extend(signatures(batch))
            for name, data in values.items():
                pieces[name].append(data.contiguous())
        self.v = {k: torch.cat(items) for k, items in pieces.items()}
        self.size = len(self.v["y"])
        self.starts = {k: v.cumsum(0)-v for k, v in self.v.items() if k in ("n", "lengths")}
        check(len(self.keys) == self.size, "Packet keys")
        self.groups = torch.arange(self.size)

    def batch(self, indices, device):
        row = torch.as_tensor(indices, dtype=torch.long, device="cpu")
        v = self.v
        n, lengths = v["n"][row], v["lengths"][row]
        starts = self.starts["n"][row]
        off = n.cumsum(0)-n
        packets = ranges(starts, n)
        steps = ranges(self.starts["lengths"][row], lengths)
        links = ranges(2*(starts-row), 2*(n-1))
        g = HeteroData()
        g.num_graphs = len(row)
        g["flow"].batch = torch.arange(len(row))
        g["flow"].x = v["flow"][row]
        g["packet"].batch = torch.arange(len(row)).repeat_interleave(n)
        g["packet"].ptr = torch.cat((torch.zeros(1, dtype=torch.long), n.cumsum(0)))
        g["packet"].x = v["payload"].index_select(0, packets)
        for rel in RELATIONS:
            select = packets if rel != PP else links
            owner = g["packet"].batch if rel != PP else torch.arange(len(row)).repeat_interleave(2*(n-1))
            base = torch.stack([off[owner] if k == "packet" else owner for k in (rel[0], rel[2])])
            g[rel].edge_index = v[rel, "idx"][select].T + base
            g[rel].edge_attr = v[rel, "val"][select]
        if "random_group" in v:
            g["packet"].random_group = v["random_group"][packets]
            g["flow"].random_totals = v["random_totals"][row]
        g = g.to(device)
        local = Local(v["x"][packets].to(device), g["packet"].batch, v["direction"][packets].to(device),
                      v["ip"][packets].to(device), v["raw"][row].to(device), g["flow"].x, g[PP].edge_index)
        start = off.repeat_interleave(lengths)
        edges = tuple(x.to(device) for x in (v["src"][steps]+start, v["dst"][steps]+start,
                                             v["meta"][steps], lengths))
        return (g, local, edges), v["y"][row].to(device)

    def conditions(self, train):
        known = [Counter(x) for x in zip(*train.keys)]
        within = [Counter(x) for x in zip(*self.keys)]
        filled = torch.zeros(self.size, dtype=torch.long)
        filled.index_add_(0, torch.arange(self.size).repeat_interleave(self.v["n"]), self.v["x"][:, 3].long())
        dual = self.v["raw"][:, :, 0].gt(0).all(1)
        rows = []
        for i, keys in enumerate(self.keys):
            clean = [int(k not in a and b[k] == 1) for k, a, b in zip(keys, known, within)]
            rows.append([int(self.v["y"][i]), int(self.groups[i]), int(self.v["n"][i]),
                         int(filled[i]), int(dual[i]), clean[0], int(filled[i] > 0 and all(clean))])
        return rows


def load_packed(inputs, part, stop):
    graphs = Packed(inputs.chunks(part, stop))
    ranks = {}
    rows = inputs.by_part[part]
    graphs.groups = torch.tensor([ranks.setdefault(r["group_id"], len(ranks)) for r in rows])
    check(graphs.size == SIZES[part] and graphs.v["y"].tolist() == [r["label"] for r in rows],
          "Decoded graph cohort")
    if part == "train":
        check(int(graphs.v["n"].sum()) == 1170720 and int(graphs.v["lengths"].sum()) == 1063099
              and torch.equal(graphs.v["lengths"], graphs.v["n"]-1), "Train coverage")
    return graphs

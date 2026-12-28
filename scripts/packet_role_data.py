"""Private train graph extraction, fixed extreme-bag anchors and anonymous sufficient statistics."""
from collections import Counter, defaultdict
import numpy as np
import torch

from directional_loo_checks import chronological
from dpti_replay import check
from xgnid.directional_loo import local_inputs
from xgnid.model import FLOW_TO_PACKET
from xgnid.packet_roles import FLAGS, USE, probe, TOL

# 0 unknown, 1 other, 2 accepted TCP, 3 quarantined TCP, 4 malformed protocol.
META = "label group fold n filled dual status non_tcp_nonzero".split()
EVENTS = ("mixed interior overlap_open repeated collision contradiction unique forced "
          "layout_varied varied nonlinear moved").split()
READOUT = "edge pair ordered beyond_edge beyond_pair beyond_ordered".split()
TABLE = ("fold d role n k coarse_pos coarse_neg coarse_conflict fine_pos fine_neg "
         "fine_conflict repeated collision frequency").split()


def private_features(batch):
    """The return value stays in the local recovery directory."""
    t = local_inputs(batch)
    src, dst, _, lengths = chronological(batch)
    n = batch["packet"].ptr.diff()
    check(torch.equal(src, torch.where(t.owner[1:] == t.owner[:-1])[0]) and torch.equal(dst, src+1)
          and torch.equal(lengths+1, n), "Incomplete chronological transitions")
    prot = t.flow[:, 77:82]
    known = ((prot == 0) | (prot == 1)).all(1) & (prot.sum(1) == 1)
    tcp = known & (prot[:, 2] == 1)
    counts = t.flow[:, 30:46].reshape(len(n), 2, 8)
    bad = ((counts < 0) | (counts != counts.floor()) | (counts > t.raw[:, :, :1])).any(1)
    status = torch.full_like(n, 4)
    status[(prot == 0).all(1)] = 0
    status[known & ~tcp] = 1
    status[tcp] = 2
    status[tcp & bad.any(1)] = 3
    accepted = status == 2
    k = torch.where(accepted[:, None, None], counts, 0).long()
    anomaly = (known & ~tcp) & (counts != 0).any(2).any(1)
    filled = torch.bincount(t.owner[t.x[:, 3].bool()], minlength=len(n))
    dual = (t.raw[:, :, 0] > 0).all(1)
    fp = batch[FLOW_TO_PACKET]
    raw = torch.empty_like(fp.edge_attr)
    raw[fp.edge_index[1]] = fp.edge_attr
    check(torch.equal(raw[:, 0].long(), t.d), "Packet alignment")
    return dict(layout=raw.long().numpy(), hist=t.x[:, 4:].contiguous().numpy(),
                n=n.numpy(), filled=filled.numpy(), dual=dual.numpy(), status=status.numpy(),
                bad=bad.byte().numpy(), non_tcp_nonzero=anomaly.numpy(),
                present=(k > 0).any(1).byte().numpy(), counts=k[:, :, list(USE)].byte().numpy())


def key_codes(x):
    # Exact row bytes, no rounding or lossy hashing. Codes are private and have no ordinal meaning.
    layout = np.ascontiguousarray(x["layout"], dtype="<i8").view("u1")
    hist = np.ascontiguousarray(x["hist"], dtype="<f4").view("u1")
    def rank(a):
        return np.unique(a.view("V"+str(a.shape[1])).ravel(), return_inverse=True)[1].reshape(-1)
    return rank(layout), rank(np.column_stack((layout, hist)))


def bags(x):
    start = 0
    for i, size in enumerate(x["n"]):
        end = start+int(size)
        if x["status"][i] == 2:
            direction = x["layout"][start:end, 0]
            for d in (0,1):
                idx = np.flatnonzero(direction == d)+start
                if len(idx):
                    yield i, d, idx, tuple(map(int, x["counts"][i, d]))
        start = end
    check(start == len(x["layout"]), "Packet ranges")


def references(x, keys, stop):
    """Only A contributes to the tables. Multiple occurrences in one group count once."""
    refs = []
    for codes in keys:
        size = int(codes.max())+1
        lo = np.full((size,5), len(x["n"]), dtype=np.int32)
        hi = np.full_like(lo, -1)
        bits = np.zeros((size,5), dtype="u1")
        for j,(i, _, ids, counts) in enumerate(bags(x)):
            if j % 4096 == 0:
                stop()
            if x["fold"][i] != 0:
                continue
            k = np.asarray(counts)
            sign = (k == 0).astype("u1")+2*(k == len(ids)).astype("u1")
            r, g = codes[ids], int(x["group"][i])
            # For mixed flags on this bag, do not add its group to either extreme.
            lo[r] = np.where(sign, np.minimum(g, lo[r]), lo[r])
            hi[r] = np.where(sign, np.maximum(g, hi[r]), hi[r])
            bits[r] |= sign
        refs.append(np.where(bits == 3, 3, np.where(hi > lo, bits, 0)).astype("u1"))
    return refs


def repeated_bags(x, fine, stop):
    classes = defaultdict(list)
    for j,(i, d, ids, counts) in enumerate(bags(x)):
        if j % 4096 == 0:
            stop()
        key = (int(x["fold"][i]), d, tuple(sorted(fine[ids].tolist())))
        classes[key].append((i, d, int(x["group"][i]), counts))
    repeated = np.zeros((len(x["n"]),2), dtype=bool)
    conflict = np.zeros((len(x["n"]),2,5), dtype=bool)
    for rows in classes.values():
        if len(rows) < 2:
            continue
        by_group = {}
        for _, _, group, counts in rows:
            check(by_group.setdefault(group, counts) == counts, "One group with different Flow counts")
        if len(by_group) > 1:
            differing = np.ptp(np.array(list(by_group.values())), axis=0) > 0
            for i,d,_,_ in rows:
                repeated[i,d] = True
                conflict[i,d] = differing
    return repeated, conflict


def construct(x, stop):
    keys = key_codes(x)
    refs = references(x, keys, stop)
    repeat, collide = repeated_bags(x, keys[1], stop)
    total = len(x["n"])
    events = {k: np.zeros(total, dtype="u1") for k in EVENTS}
    table = Counter()
    delta = np.zeros((len(keys[0]), 2, len(FLAGS)), dtype=np.float64)
    for j, (i, d, ids, ks) in enumerate(bags(x)):
        if j % 2048 == 0:
            stop()
        fold, n = int(x["fold"][i]), len(ids)
        hits = []
        for ref, key in zip(refs, keys):
            value = ref[key[ids]] if fold else np.zeros((n,5), dtype="u1")
            hits.append(value)
        counts = np.stack([np.sum(v == bit, axis=0) for v in hits for bit in (2,1,3)], 1)
        events["overlap_open"][i] += int(max(0,ks[0]+ks[1]-n) < min(ks[:2]))
        for f,k in enumerate(ks):
            row = tuple(map(int, counts[f]))
            repeated, collision = int(repeat[i,d]), int(collide[i,d,f])
            table[(fold,d,f,n,k,*row,repeated,collision)] += 1
            events["repeated"][i] += repeated
            events["collision"][i] += collision
            if k in (0,n):
                continue
            events["mixed"][i] += 1
            events["interior"][i] += int(2 <= k <= n-2)
            if not fold:
                continue
            coarse = probe(n, k, row[0], row[1])
            fine = probe(n, k, row[3], row[4])
            for name, yes in (("layout_varied",coarse.varies),("varied",fine.varies),
                              ("contradiction",not fine.compatible),("unique",fine.unique),
                              ("forced",fine.forced),("nonlinear",fine.nonlinear),("moved",fine.moved)):
                events[name][i] += int(yes)
            if fine.varies:
                # bits 0/3 are unresolved, 1 is negative and 2 positive.
                code = np.array([1,0,2,1])[hits[1][:,f]]
                delta[ids,0,f] = np.take(fine.centered, code)
                delta[ids,1,f] = np.take(fine.affine, code)
        check(np.abs(delta[ids].sum(0)).max() <= TOL, "Nonconserving write")
    hist = np.asarray([(*k, v) for k,v in sorted(table.items())], dtype="<i4").reshape(-1,len(TABLE))
    return events, hist, delta

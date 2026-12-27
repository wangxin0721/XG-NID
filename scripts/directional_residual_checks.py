"""Finite enumeration, explicit per-recipient oracle and frozen synthetic witnesses."""
import itertools
import math

import numpy as np
import torch
from torch_geometric.data import Batch

import directional_loo_checks as toy
from dpti_replay import check
from xgnid.directional_joint import JointOrdered
from xgnid.directional_loo import (DirectionalLOO, encode_original, local_inputs, rebuilt,
                                   through_ordered)
from xgnid.directional_residual import coefficients, inject, residuals

TOL = 1e-10
EPS = 1e-7


def peak(x):
    return float(x.detach().abs().max()) if x.numel() else 0.


def assignments(n, k):
    result = []
    for choice in itertools.combinations(range(n), k):
        row = np.zeros(n)
        row[list(choice)] = 1.
        result.append(row)
    return result


def enumeration():
    """Compare closed form with orthogonal projection onto the actual null design."""
    largest = dict(mean=0., orthogonal=0., projection=0., centered=0., identity=0.)
    cases = rows = active = 0
    confounded = 0.
    specs = [(n, k, 0, 0) for n in range(2, 9) for k in range(n+1)]
    specs += [(n, k, r, l) for n in range(1, 5) for k in range(n+1)
              for r in range(1, 5) for l in range(r+1)]
    for n, k, r, l in specs:
        z = np.stack([np.r_[a, b] for a in assignments(n, k) for b in assignments(r, l)])
        X = np.column_stack((np.ones(len(z)), z))
        xx, yy = z[:, 0], z[:, n if r else 1]
        target = xx*yy
        fit = X @ np.linalg.lstsq(X, target, rcond=1e-12)[0]
        def scalar(v):
            return torch.tensor(v, dtype=torch.double)
        q, c, _ = coefficients((scalar(n), scalar(r or n)), (scalar(k), scalar(l if r else k)),
                               torch.tensor(not r), torch.from_numpy(xx), torch.from_numpy(yy))
        w, simple = q.numpy(), c.numpy()
        u = np.arange(1, n+1, dtype=float)**2
        same = z[:, :n] @ u
        a = same-same.mean()
        diff = k*(n-k)/n*(same/max(k, 1)-(u.sum()-same)/max(n-k, 1))
        for name, v in dict(mean=w.mean(), orthogonal=X.T @ w/len(z), projection=w-(target-fit),
                            centered=simple-target+target.mean(), identity=a-diff).items():
            largest[name] = max(largest[name], float(np.abs(v).max()))
        confounded = max(confounded, float(np.abs(X.T @ simple/len(z)).max()))
        active += int(np.any(np.abs(w) > TOL))
        cases += 1
        rows += len(z)
    check(max(largest.values()) <= TOL and active > 0 and confounded > 1e-3, "Projection failed")
    return dict(designs=cases, assignments=rows, nonzero_designs=active,
                errors=largest, unprojected_max_first_moment=confounded)


def oracle(d, a, u):
    """Slow direct deletion. Use the three-value kernel from pair multiplicities."""
    n = len(d)
    A, B = np.zeros_like(u), np.zeros_like(u)
    for i in range(n):
        keep = np.arange(n) != i
        x = (d == d[i]).astype(int)
        counts = []
        for h in (0, 1):
            rows = np.flatnonzero(keep & (a == h))
            m, k = len(rows), int(x[rows].sum())
            counts.append((m, k))
            if 0 < k < m:
                A[i] += (u[rows[x[rows] == 1]].mean(0)-u[rows[x[rows] == 0]].mean(0))*k*(m-k)/m
        groups = {}
        total = 0
        for j in range(n-1):
            if j == i or j+1 == i:
                continue
            total += 1
            b, c = int(a[j]), int(a[j+1])
            r, s = int(x[j]), int(x[j+1])
            m, k = counts[b]
            h, l = counts[c]
            if b != c:
                weight = (r*m-k)*(s*h-l)/(m*h)
            elif min(k, m-k) < 2:
                weight = 0.
            else:
                values = [k*(k-1), -(k-1)*(m-k-1), (m-k)*(m-k-1)]
                weight = values[r+s]/((m-1)*(m-2))
            feature = u[j]*np.roll(u[j+1], 1)
            groups.setdefault((b, c), []).append((weight, feature))
        for pairs in groups.values():
            mean = np.mean([v for _, v in pairs], 0)
            for w, v in pairs:
                B[i] += w*(v-mean)
        B[i] /= math.sqrt(max(total, 1))
    return A/math.sqrt(max(n-1, 1)), B


def direct_error(t, u, result, row):
    idx = t.owner == row
    a, b = oracle(t.d[idx].numpy(), t.x[idx, 3].numpy(), u[idx].detach().double().numpy())
    return max(peak(result.linear[idx]-torch.from_numpy(a)), peak(result.pair[idx]-torch.from_numpy(b)))


def witness():
    graph = toy.toy(12)
    d = torch.tensor([0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1])
    for name in (toy.FP, toy.PF):
        graph[name].edge_attr[:, 0] = d
    ip = graph[toy.FP].edge_attr[:, 1]
    graph["flow"].x[0, [1, 2, 4, 5]] = rebuilt(torch.zeros_like(d), d, ip, 1).view(-1).float()
    return Batch.from_data_list([graph])


def synthetic_model():
    net = JointOrdered("M2", 42)
    net.message = DirectionalLOO(False, seed=42)
    gen = torch.Generator().manual_seed(222)
    with torch.no_grad():
        net.readout.output.weight.normal_(0., .1, generator=gen)
    return net.requires_grad_(False).eval()


def gradients(t, edges):
    out = {}
    for zero in (True, False):
        layer = DirectionalLOO(zero=zero).eval()
        u = layer.sender(t.x).tanh()
        contrast = residuals(t, *edges[:2], u).pair
        delta = inject(layer, t, t.x.new_zeros(len(u), 64), contrast)
        loss = (delta*torch.arange(1, 65, dtype=delta.dtype)).sum()
        gs = torch.autograd.grad(loss, (layer.sender.weight, layer.query.weight, layer.output.weight))
        maxima = dict(zip(("sender", "query", "write"), map(peak, gs)))
        check(all(math.isfinite(v) for v in maxima.values()) and maxima["write"] > 0, "Writer gradient")
        if zero:
            check(peak(delta) == maxima["sender"] == maxima["query"] == 0, "Zero init bypass")
        else:
            check(min(maxima.values()) > 0, "Sender or query unreachable")
        out["zero" if zero else "open"] = maxima
    return out


@torch.no_grad()
def counterexample(net, batch):
    t = local_inputs(batch)
    edges = toy.chronological(batch)
    src, dst = edges[:2]
    layer = net.message
    u = layer.sender(t.x).tanh()
    c = residuals(t, src, dst, u)
    base = layer(t, "Z2")
    m = inject(layer, t, base, c.pair)
    check(torch.equal(inject(layer, t, base, c.pair, 0.), base), "Zero scale")
    order = torch.arange(len(u))
    order[6], order[9] = 9, 6
    require_equal = (t.d[order] == t.d) & (t.x[order, 3] == t.x[:, 3])
    check(require_equal.all(), "Invalid controlled reorder")
    other = t._replace(x=t.x[order], ip=t.ip[order])
    check(torch.equal(rebuilt(t.owner, t.d, other.ip, 1), t.raw), "Per-direction totals")
    r = residuals(other, src, dst, u[order])
    moved = inject(layer, t, base, r.pair)
    trunk = encode_original(net, batch)
    before, after = [through_ordered(net, net, trunk, t, edges, v) for v in (m, moved)]
    # Positions 1,2,3 and neighbors 0,4 stay fixed. One shared trunk and baseline.
    fixed = slice(1, 4)
    check(torch.equal(t.x[:5], other.x[:5]), "Local inputs changed")
    nulls = dict(A=peak((c.linear-r.linear)[fixed]), direct=direct_error(t, u, c, 0))
    for mode in ("Z2", "direction_full"):
        nulls[mode] = peak((layer(t, mode)-layer(other, mode))[fixed])
    opposite = t._replace(d=1-t.d, raw=t.raw.flip(1))
    flipped = residuals(opposite, src, dst, u)
    nulls["flip"] = max(peak(flipped.linear-c.linear), peak(flipped.pair-c.pair))
    replaced = u.clone()
    replaced[2] = -replaced[2]
    removed = residuals(t, src, dst, replaced)
    nulls["receiver"] = max(peak(c.pair[2]-removed.pair[2]), peak(c.linear[2]-removed.linear[2]))
    template = t.x[:, 3:4].expand_as(u)+1
    constant = residuals(t, src, dst, template)
    nulls["template"] = peak(constant.pair)
    signals = dict(B=peak((c.pair-r.pair)[fixed]), message=peak((m-moved)[fixed]),
                   step=peak((before.edges-after.edges)[1:3, :64]),
                   pair=peak((before.context-after.context)[1]))
    check(max(nulls.values()) <= TOL and min(signals.values()) > EPS, "Remote collision witness")
    return dict(nulls=nulls, signals=signals, raw_template=peak(constant.uncentered))


def mechanics():
    graph = witness()
    net = synthetic_model()
    start = toy.fingerprint(net)
    result = dict(enumeration=enumeration(), example=counterexample(net, graph),
                  gradients=gradients(local_inputs(graph), toy.chronological(graph)))
    check(toy.fingerprint(net) == start, "Diagnostic model changed")
    return result

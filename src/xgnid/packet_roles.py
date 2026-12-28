"""Direction/flag conditional marginals. No flow class or packet-header labels."""
from functools import lru_cache
import math
from typing import NamedTuple

import torch

FLAGS = ("SYN", "ACK", "PSH", "RST", "FIN")
ALL = ("SYN", "CWR", "ECE", "URG", "ACK", "PSH", "RST", "FIN")
USE = tuple(ALL.index(k) for k in FLAGS)
EPS, TOL = 1e-7, 1e-10


def conditional(logits, k):
    """One flag in one direction. Stable O(n*k) log DP with differentiable marginals."""
    if (logits.ndim != 1 or not 1 <= logits.numel() <= 20 or not isinstance(k, int)
            or not 0 <= k <= len(logits) or not bool(torch.isfinite(logits).all())):
        raise ValueError("Invalid directional bag")
    x = logits.double()
    n = len(x)
    def table(seq):
        rows = [[x.new_zeros(())]]
        for i, a in enumerate(seq):
            prev = rows[-1]
            row = [prev[0]]
            for j in range(1, min(i+1, k)+1):
                take = prev[j-1]+a
                row.append(take if j == i+1 else torch.logaddexp(prev[j], take))
            rows.append(row)
        return rows

    prefix, suffix = table(x), table(x.flip(0))
    logz = prefix[-1][k]
    loss = torch.logaddexp(x, torch.zeros_like(x)).sum()-logz
    if k in (0, n):
        return loss, x*0+int(k == n)
    q = []
    for i in range(n):
        terms = [prefix[i][j]+suffix[n-i-1][k-1-j]
                 for j in range(max(0, k-n+i), min(i, k-1)+1)]
        q.append((x[i]+torch.logsumexp(torch.stack(terms), 0)-logz).exp())
    return loss, torch.stack(q)


@lru_cache(None)
def polynomial(counts):
    """Integer numerator of product of Bernoulli generating functions, denominator 4^n."""
    c = [1]
    for w, count in enumerate(counts, 1):
        for _ in range(count):
            c = [(4-w)*a+w*b for a, b in zip(c+[0], [0]+c)]
    return tuple(c)


@lru_cache(None)
def posterior(counts, k):
    den = polynomial(counts)[k]
    out = []
    for j, multiplicity in enumerate(counts):
        if not multiplicity or k == 0:
            out.append(0.)
        else:
            rest = list(counts)
            rest[j] -= 1
            out.append((j+1)*polynomial(tuple(rest))[k-1]/den)
    return tuple(out)


class Probe(NamedTuple):
    nll: float
    flat_nll: float
    centered: tuple
    affine: tuple
    varies: bool
    nonlinear: bool
    moved: bool
    gap: float
    compatible: bool
    unique: bool
    forced: bool


def binomial_loss(n, k, prob):
    return -math.log(math.comb(n, k))-k*math.log(prob)-(n-k)*math.log1p(-prob)


@lru_cache(None)
def probe(n, k, pos, neg):
    """Anonymous sufficient statistics for the three-level diagnostic, no learned scores."""
    n, k, pos, neg = map(int, (n, k, pos, neg))
    u = n-pos-neg
    if not (1 <= n <= 20 and 0 <= k <= n and min(pos, neg, u) >= 0):
        raise ValueError("Impossible role count")
    counts = neg, u, pos
    q = posterior(counts, k)
    levels = [j for j in range(3) if counts[j]]
    if abs(sum(q[j]*counts[j] for j in levels)-k) > TOL:
        raise ValueError("Count conservation failed")
    mean = (pos-neg)/n
    x = [j-1-mean for j in range(3)]
    r = tuple(q[j]-k/n if counts[j] else 0. for j in range(3))
    square = sum(counts[j]*x[j]**2 for j in levels)
    slope = sum(counts[j]*x[j]*r[j] for j in levels)/square if square else 0.
    affine = tuple(slope*x[j] if counts[j] else 0. for j in range(3))
    gap = max(abs(r[j]-affine[j]) for j in levels)
    if len(levels) <= 2 and gap > TOL:
        raise ValueError("Two levels must be affine")
    if gap < TOL:
        affine = r
    moved = False
    if n > 2 and 0 < k < n:
        alt = k+1 if k+1 < n else k-1
        z = posterior(counts, alt)
        moved = max(abs(r[j]-(z[j]-alt/n)) for j in levels) > EPS
    ok = 0 <= k-pos <= u
    sole = ok and (k-pos == 0 or k-pos == u)
    return Probe(n*math.log(4)-math.log(polynomial(counts)[k]), binomial_loss(n,k,.5+mean/4),
                 r, affine, max(map(abs, r)) > EPS, gap > EPS, moved, gap, ok, sole, sole and u > 0)

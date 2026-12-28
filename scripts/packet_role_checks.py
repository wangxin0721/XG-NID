"""Independent finite enumeration and gradient counterexamples. No optimizer."""
import itertools
import math

import torch

from dpti_replay import check
from xgnid.packet_roles import conditional, polynomial, posterior, probe, TOL


def mechanics():
    cases = 0
    for n in range(1, 9):
        for levels in itertools.combinations_with_replacement((0, 1, 2), n):
            counts = tuple(levels.count(j) for j in range(3))
            mass = [0]*(n+1)
            numerator = [[0]*n for _ in mass]
            for z in itertools.product((0,1), repeat=n):
                w = math.prod(1+j if bit else 3-j for bit, j in zip(z, levels))
                k = sum(z)
                mass[k] += w
                for i, bit in enumerate(z):
                    numerator[k][i] += w*bit
            check(tuple(mass) == polynomial(counts) and sum(mass) == 4**n, "Generating polynomial")
            for k, weight in enumerate(mass):
                q = posterior(counts, k)
                c = probe(n, k, counts[2], counts[0])
                for i,j in enumerate(levels):
                    check(q[j] == numerator[k][i]/weight and abs(c.centered[j]+k/n-q[j]) <= TOL,
                          "Enumerated marginal")
                check(c.varies == (0 < k < n and len(set(levels)) > 1), "Rank degeneracy")
                cases += 1
    errors = []
    tests = 0
    for n in (1, 2, 3, 4, 7, 20):
        s = torch.linspace(-1.8, 2.3, n, dtype=torch.double, requires_grad=True)
        for k in range(n+1):
            loss, q = conditional(s, k)
            grad, = torch.autograd.grad(loss, s, retain_graph=True)
            wrong, = torch.autograd.grad((q.sum()-k)**2, s)
            alt, r = conditional(s.detach().flip(0), k)
            _, shift = conditional(s.detach()+3, k)
            checks = [grad-(s.detach().sigmoid()-q.detach()), wrong, loss-alt,
                      r.flip(0)-q, shift-q, q.sum()-k]
            if k == 1:
                checks.append(q-s.softmax(0))
            if k == n-1:
                checks.append(q-(1-(-s).softmax(0)))
            if 0 < k < n:
                check(bool((q[1:]>q[:-1]).all()), "Changed score rank")
            if n <= 7:
                z = torch.tensor([z for z in itertools.product((0., 1.), repeat=n) if sum(z)==k],
                                 dtype=torch.double)
                pr = torch.where(z.bool(), s.sigmoid(), (-s).sigmoid()).prod(1)
                checks.extend([q-(z.T@pr)/pr.sum(), loss+pr.sum().log()])
            errors.extend(float(v.detach().abs().max()) for v in checks)
            tests += 1
    # Same n,k, opposite assignments. Count loss cannot choose which packet is positive.
    s = torch.tensor([-1., 1.], dtype=torch.double)
    loss, q = conditional(s, 1)
    other, v = conditional(-s, 1)
    shifted, _ = conditional(s+3, 1)
    check(abs(float(other-loss)) < TOL and abs(float(q[0]-v[0])) > .7
          and abs(float(shifted-loss)) > .1, "Degenerate witness failed")
    a = probe(4, 2, 2, 1)
    check(cases == 1154 and max(errors) <= TOL and a.nonlinear and a.moved
          and not probe(4, 2, 2, 2).nonlinear and not probe(2, 1, 1, 1).moved
          and not probe(4, 2, 3, 0).compatible and probe(4, 2, 2, 0).forced
          and not probe(4, 2, 0, 0).unique, "Mathematical invariants")
    both = {(sum(x), sum(y), sum(a*b for a,b in zip(x,y)))
            for x in ((1,0),(0,1)) for y in ((1,0),(0,1))}
    check(both == {(1,1,0),(1,1,1)}, "Co-occurrence counterexample")
    return dict(passed=True, exact_cases=cases, gradient_cases=tests, max_error=max(errors),
                permuted_gap=abs(float(q[0]-v[0])), nonaffine_example=a.gap,
                cooccurrence=[0,1], updates=0)

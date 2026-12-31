"""Fixed-receiver interventions for the final AddPair run. No changes to training."""
import torch

from dpti_replay import check
from row_replication_replay import BASE, TAGS, compare as original
from xgnid.add_pair import ARMS, CANDIDATE

VIEWS = dict(M2=("ii",), Add=BASE, Pair=BASE,
             AddPair=BASE + ("no_pair", "no_add", "pair_ij", "pair_ji", "pair_jj", "norm_add"))
PARTS = {(tag, k): [f"frozen/{tag}_{k}_{i}.npz" for i in range({"M2": 1, CANDIDATE: 8}.get(k, 4))]
         for tag in TAGS for k in ARMS}


@torch.no_grad()
def compare(head, inputs, donor, *, view_names=VIEWS):
    if head.arm != CANDIDATE:
        return original(head, inputs, donor, view_names=view_names)
    check(tuple(view_names[head.arm]) == VIEWS[CANDIDATE], "Unexpected AddPair intervention order")
    f, p, gate, z = inputs
    fd, pd = donor
    # All four corners use the recipient's gate, base fusion and classifier.
    a, c = head.components(f, p, gate)
    aij, cij = head.components(f, pd, gate)
    aji, cji = head.components(fd, p, gate)
    ajj, cjj = head.components(fd, pd, gate)
    ii, ij, ji, jj = a + c, aij + cij, aji + cji, ajj + cjj
    additive = ij + (ji - jj)
    # The Add contribution cancels in a four-corner difference. Keep Add
    # explicitly fixed as a second check, independent of the paired term.
    scale = 1 + sum(x.norm(dim=1) for x in (a, aij, aji, ajj, c, cij, cji, cjj))
    check(torch.all((a - (aij + (aji - ajj))).norm(dim=1) <= 1e-5 * scale)
          and torch.all((additive - (a + (cij + (cji - cjj)))).norm(dim=1) <= 1e-5 * scale),
          "Additive and conditional Pair references disagree")
    matched = a * (ii.norm(dim=1, keepdim=True) / a.norm(dim=1, keepdim=True).clamp_min(1e-8))
    writes = (ii, torch.zeros_like(ii), ij, ji, jj, additive, a, c,
              a + cij, a + cji, a + cjj, matched)
    norms = torch.stack((ii.norm(dim=1), (ii - additive).norm(dim=1),
                         sum(x.norm(dim=1) for x in (ii, ij, ji, jj))), 1)
    return torch.stack([head.classify(z + r) for r in writes], 1), norms

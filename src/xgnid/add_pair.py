"""One D32 residual parameter set, used by both the Add and Pair operators."""
from .directional_joint import JointOrdered
from .paired_fusion import ARMS as ORIGINAL, PairedHead, PairedOrdered

CANDIDATE = "AddPair"
PAIR_WEIGHT = 0.5
ARMS = {k: ORIGINAL[k] for k in ("M2", "Add", "Pair")}
ARMS[CANDIDATE] = "shared_add_plus_half_pair"


class AddPairHead(PairedHead):
    def __init__(self, original):
        super().__init__(original, "Add")
        self.arm = CANDIDATE

    def components(self, f, p, alpha):
        # Reuse every affine and both halves of the same write matrix. Scaling
        # before PairResidual.project would largely cancel in its normalization.
        a = self.residual(f, p, alpha, "Add")
        c = PAIR_WEIGHT * self.residual(f, p, alpha, "Pair")
        return a, c

    def forward(self, flow, packet):
        f, p, alpha, z = self.inputs(flow, packet)
        a, c = self.components(f, p, alpha)
        return self.classify(z + (a + c)), alpha


class AddPairOrdered(JointOrdered):
    def __init__(self, seed):
        super().__init__("M2", seed)
        self.fusion = AddPairHead(self.fusion)


def build_model(arm, seed):
    if arm not in ARMS:
        raise ValueError("Unregistered AddPair comparison")
    if arm == CANDIDATE:
        return AddPairOrdered(seed)
    return PairedOrdered(arm, seed)

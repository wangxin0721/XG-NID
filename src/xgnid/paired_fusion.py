"""D32 marginal-constrained Flow/Packet fusion. No batch-dependent pairing."""
import torch
from torch import nn
from torch.nn import functional as F

from .directional_joint import JointOrdered
from .fusion_dimension import FusionHead

ARMS = dict(M2="baseline", Add="separable", Row="conditional",
            Uniform="uniform", Pair="coupled")
WIDTH = 32
EXTRA = 8*WIDTH + 2*WIDTH**2


def marginals(alpha, uniform=False):
    if uniform:
        mass = torch.full_like(alpha, 1. / WIDTH)
        return mass, mass

    def distribution(x):
        x = x + 1.e-6
        return x / x.sum(-1, keepdim=True)
    return distribution(alpha), distribution(1. - alpha)


def contrasts(kernel, a, b, conditional=False):
    """Row control has two different plans. Pair uses a single joint plan."""
    row = (kernel*b[:, None, :]).sum(2, keepdim=True)
    col = (kernel*a[:, :, None]).sum(1, keepdim=True)
    if conditional:
        return kernel-row, kernel-col
    mean = (row*a[:, :, None]).sum(1, keepdim=True)
    h = kernel-row-col+mean
    return h, h


def normalize(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1.e-4)


class PairResidual(nn.Module):
    def __init__(self):
        super().__init__()
        # Channel-local affine maps q, u, k, v preserve D32 coordinate indices.
        self.scale = nn.Parameter(torch.ones(4, WIDTH))
        self.offset = nn.Parameter(torch.zeros(4, WIDTH))
        self.write = nn.Parameter(torch.zeros(WIDTH, 2*WIDTH))

    def messages(self, f, p, alpha, arm):
        if arm not in ARMS or arm == "M2":
            raise ValueError("An active residual arm is required")
        flow, packet = F.layer_norm(f, (WIDTH,)), F.layer_norm(p, (WIDTH,))
        q, u, k, v = (x*self.scale[i] + self.offset[i]
                      for i, x in enumerate((flow, flow, packet, packet)))
        if arm == "Add":
            return q.tanh()*u.sigmoid(), k.tanh()*v.sigmoid()
        a, b = marginals(alpha, arm == "Uniform")
        kernel = torch.exp(-.5 * (q[:, :, None]-k[:, None, :]).square())
        value = torch.tanh(u[:, :, None]+v[:, None, :])
        left, right = contrasts(kernel, a, b, arm == "Row")
        # Conditional expectations under the joint minus the independent plan.
        return (.5*(left*value*b[:, None, :]).sum(2),
                .5*(right*value*a[:, :, None]).sum(1))

    def project(self, left, right):
        return F.linear(torch.cat((normalize(left), normalize(right)), 1), self.write)

    def forward(self, f, p, alpha, arm):
        return self.project(*self.messages(f, p, alpha, arm))


class PairedHead(FusionHead):
    def __init__(self, original, arm):
        nn.Module.__init__(self)
        if original.width != WIDTH or arm not in ARMS:
            raise ValueError("Expected a registered D32 arm")
        self.width, self.arm = WIDTH, arm
        for name, child in original.named_children():
            self.add_module(name, child)
        self.residual = PairResidual()

    def inputs(self, flow, packet):
        f, p = self.flow_projection(flow), self.packet_projection(packet)
        stats = torch.cat((f, p, self.concentration(f)[:, None], self.concentration(p)[:, None],
                           self.margin(f)[:, None], self.margin(p)[:, None],
                           F.cosine_similarity(f, p, dim=-1)[:, None]), dim=-1)
        alpha = self.gate(stats).sigmoid()
        return f, p, alpha, alpha*f+(1-alpha)*p

    def classify(self, fused):
        return F.log_softmax(self.shared_head(fused), dim=-1)

    def forward(self, flow, packet):
        if self.arm == "M2":
            # Inactive storage has no computation, optimizer state or gradients.
            return super().forward(flow, packet)
        f, p, alpha, z = self.inputs(flow, packet)
        return self.classify(z+self.residual(f, p, alpha, self.arm)), alpha


class PairedOrdered(JointOrdered):
    def __init__(self, arm, seed=42):
        super().__init__("M2", seed)
        self.fusion = PairedHead(self.fusion, arm)

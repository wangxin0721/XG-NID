"""Paired residual heads over audited single-step H2 differences."""
import torch
from torch import nn
from torch.nn import functional as F


def local_input(delta):
    return torch.cat((delta, delta.abs()), dim=-1)


class WindowCorrection(nn.Module):
    def __init__(self, arm, seed=42):
        super().__init__()
        if arm not in ('A1', 'A2'):
            raise ValueError(arm)
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.local = nn.Linear(128, 32)
            self.packet = nn.Linear(32, 8)
            self.flow = nn.Linear(32, 8)
            self.readout = nn.Linear(8, 8)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def residual(self, flow, delta, owners, lengths):
        packet = F.gelu(self.packet(F.gelu(self.local(local_input(delta)))))
        context = F.gelu(self.flow(flow))
        windows = context[owners] * packet if self.arm == 'A2' else context[owners] + packet
        if len(windows):
            pooled = torch.segment_reduce(windows, 'sum', lengths=lengths) / lengths.clamp_min(1)[:, None]
        else:
            pooled = flow.new_zeros((len(flow), 8))
        return self.readout(pooled)

    def forward(self, ordered, flow, delta, owners, lengths):
        corrected = ordered + self.residual(flow, delta, owners, lengths)
        return torch.where(lengths[:, None] > 0, corrected, ordered)


class WindowCache:
    def __init__(self, ids, labels, ordered, flow, delta, lengths):
        self.ids, self.labels = ids, torch.as_tensor(labels, dtype=torch.long)
        self.ordered, self.flow, self.delta, self.lengths = ordered, flow, delta, lengths
        n = len(ids)
        if not (len(set(ids)) == n and self.labels.shape == lengths.shape == (n,)
                and ordered.shape == (n, 8) and flow.shape == (n, 32)
                and lengths.dtype == torch.long and bool((lengths >= 0).all())
                and delta.shape == (int(lengths.sum()), 64)
                and all(x.dtype == torch.float32 and bool(x.isfinite().all()) for x in (ordered, flow, delta))):
            raise ValueError('Invalid frozen cache')
        self.offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))

    def batch(self, indices, device):
        rows = torch.as_tensor(list(indices), dtype=torch.long)
        count = self.lengths[rows]
        starts = count.cumsum(0) - count
        local = torch.repeat_interleave(self.offsets[rows] - starts, count) + torch.arange(int(count.sum()))
        owners = torch.repeat_interleave(torch.arange(len(rows)), count)
        x = self.ordered[rows], self.flow[rows], self.delta[local], owners, count
        return tuple(value.to(device) for value in x), self.labels[rows].to(device)

